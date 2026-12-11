#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_waymo_trajectory_repair import RepairGRU, WINDOW, linear_fill

ROOT = Path(os.environ.get('WAYMO_SOURCE_ROOT', '/data2/sh224764/waymo_perception_v2/derived/front_near'))
OUT = Path(os.environ.get('WAYMO_TRAJECTORY_OUT', str(ROOT / 'research/trajectory_repair_camera')))
AXIS = np.array([[0.0, -1.0, 0.0, 0.0],
                 [0.0, 0.0, -1.0, 0.0],
                 [1.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 1.0]])
CLASS_IDS = {1}
SEED = 73
MEASUREMENT_NOISE = np.array([0.15, 0.15, 0.5, 0.06, 0.06, 0.06, 0.08, 0.08], dtype=np.float32)


def extract_tracks(split: str | None = None, only_segment: str | None = None,
                   selected_segments: set[str] | None = None,
                   class_ids: set[int] | None = None) -> list[dict]:
    manifest_path = ROOT / 'segments.csv'
    if not manifest_path.exists():
        manifest_path = ROOT / 'final/manifest.csv'
    manifest = pd.read_csv(manifest_path)
    split_by_segment = dict(zip(manifest.segment, manifest.split))
    if selected_segments is None:
        segments = manifest.loc[manifest['split'] == split, 'segment']
    else:
        unknown = selected_segments - set(split_by_segment)
        if unknown:
            raise ValueError(f'Unknown segments: {len(unknown)}')
        segments = manifest.loc[manifest.segment.isin(selected_segments), 'segment']
    if only_segment is not None:
        segments = segments[segments == only_segment]
    tracks = []
    for segment in segments:
        segment_split = split_by_segment[segment]
        current_layout = (ROOT / 'lidar_box' / segment_split / f'{segment}.parquet').exists()
        boxes_path = (ROOT / 'lidar_box' / segment_split / f'{segment}.parquet' if current_layout else
                      ROOT / f'final/perception/lidar_box/{segment}.parquet')
        calibration_path = (ROOT / 'camera_calibration' / segment_split / f'{segment}.parquet'
                             if current_layout else
                             ROOT / f'final/perception/camera_calibration/{segment}.parquet')
        boxes = pd.read_parquet(boxes_path)
        boxes = boxes[boxes['[LiDARBoxComponent].type'].isin(class_ids or CLASS_IDS)]
        calibration = pd.read_parquet(
            calibration_path,
            columns=['key.camera_name', '[CameraCalibrationComponent].extrinsic.transform'])
        camera_to_vehicle = np.asarray(calibration.loc[
            calibration['key.camera_name'] == 1,
            '[CameraCalibrationComponent].extrinsic.transform'].iloc[0], dtype=np.float64).reshape(4, 4)
        camera_from_vehicle = AXIS @ np.linalg.inv(camera_to_vehicle)
        for object_id, observations in boxes.groupby('key.laser_object_id', sort=False):
            observations = observations.sort_values('key.frame_timestamp_micros')
            if not np.any((observations['[LiDARBoxComponent].box.center.x'] > 0) &
                          (observations['[LiDARBoxComponent].box.center.x'] <= 20) &
                          (observations['[LiDARBoxComponent].box.center.y'].abs() <= 15)):
                continue
            chunks, current, last_timestamp = [], [], None
            for record in observations.to_dict('records'):
                timestamp = int(record['key.frame_timestamp_micros'])
                if last_timestamp is not None and timestamp - last_timestamp > 150_000:
                    if len(current) >= WINDOW:
                        chunks.append(current)
                    current = []
                component = '[LiDARBoxComponent].box.'
                length = float(record[component + 'size.x'])
                width = float(record[component + 'size.y'])
                height = float(record[component + 'size.z'])
                center = np.array([record[component + 'center.x'], record[component + 'center.y'],
                                   record[component + 'center.z'], 1.0], dtype=float)
                center[2] -= height / 2
                location = (camera_from_vehicle @ center)[:3]
                heading = float(record[component + 'heading'])
                forward_camera = camera_from_vehicle[:3, :3] @ np.array([
                    np.cos(heading), np.sin(heading), 0.0])
                yaw_camera = np.arctan2(-forward_camera[2], forward_camera[0])
                state = [*location, *np.log(np.maximum([height, width, length], 1e-3)),
                         np.sin(yaw_camera), np.cos(yaw_camera)]
                current.append((timestamp, state))
                last_timestamp = timestamp
            if len(current) >= WINDOW:
                chunks.append(current)
            for chunk in chunks:
                values = np.asarray([row[1] for row in chunk], dtype=np.float32)
                tracks.append({'segment': segment, 'object_id': str(object_id),
                               'object_type': int(observations.iloc[0]['[LiDARBoxComponent].type']),
                               'state': values})
    return tracks


def train_fold_model(tracks: list[dict], output: Path, seed: int = SEED,
                     epochs: int = 12, steps_per_epoch: int = 500) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    windows = make_windows(tracks)
    if not windows:
        raise RuntimeError('No trajectory windows in fold training segments')
    mean = np.concatenate(windows).mean(axis=0)
    std = np.concatenate(windows).std(axis=0).clip(1e-3)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = RepairGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    losses_by_epoch = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for _ in range(steps_per_epoch):
            observed, mask, baseline, target = make_batch(windows, mean, std, rng, 64, 12)
            observed, mask, baseline, target = [value.to(device) for value in
                                                (observed, mask, baseline, target)]
            output_value = model(observed, mask, baseline)
            missing = (1.0 - mask).unsqueeze(-1)
            loss = (((output_value - target) ** 2) * missing).sum() / missing.sum().clamp_min(1.0) / target.shape[-1]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        losses_by_epoch.append(float(np.mean(losses)))
        print(json.dumps({'epoch': epoch + 1, 'train_masked_mse': losses_by_epoch[-1]}), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'mean': mean, 'std': std,
                'window': WINDOW, 'max_gap': 12, 'seed': seed,
                'training_tasks': '50% interior interpolation gaps, 50% causal suffix forecasts',
                'coordinates': 'KITTI camera frame; fit only on supplied training segments',
                'training_segment_ids': sorted({track['segment'] for track in tracks}),
                'training_segments': len({track['segment'] for track in tracks}),
                'training_tracks': len(tracks), 'training_windows': len(windows)}, output)
    return {'training_segment_ids': sorted({track['segment'] for track in tracks}),
            'segments': len({track['segment'] for track in tracks}), 'tracks': len(tracks),
            'windows': len(windows), 'masked_train_mse_by_epoch': losses_by_epoch,
            'training_tasks': '50% interior interpolation gaps, 50% causal suffix forecasts',
            'checkpoint': str(output)}


def make_windows(tracks: list[dict]) -> list[np.ndarray]:
    windows = []
    for track in tracks:
        states = track['state']
        for start in range(0, len(states) - WINDOW + 1, 5):
            window = states[start:start + WINDOW].copy()
            window[:, :3] -= window[0, :3]
            windows.append(window)
    return windows


def noisy_inputs(target: np.ndarray, mean: np.ndarray, std: np.ndarray,
                 rng: np.random.Generator, noise_scale: float) -> np.ndarray:
    noisy = target.copy()
    noise = rng.normal(size=noisy.shape).astype(np.float32)
    noisy += noise * (MEASUREMENT_NOISE * noise_scale / std)
    return noisy


def make_batch(windows: list[np.ndarray], mean: np.ndarray, std: np.ndarray,
               rng: np.random.Generator, batch_size: int, max_gap: int):
    target = np.stack([windows[index] for index in rng.integers(0, len(windows), batch_size)])
    target = (target - mean) / std
    observed = np.empty_like(target)
    baseline = np.empty_like(target)
    mask = np.ones((batch_size, WINDOW), dtype=np.float32)
    for index in range(batch_size):
        gap_len = int(rng.integers(1, max_gap + 1))
        noise_scale = float(rng.uniform(0.5, 2.0))
        noisy = noisy_inputs(target[index], mean, std, rng, noise_scale)
        forecast_tail = bool(rng.integers(0, 2))
        if forecast_tail:
            gap_start = WINDOW - gap_len
            last, previous = noisy[gap_start - 1], noisy[gap_start - 2]
            velocity = last - previous
            baseline[index] = noisy
            for offset in range(1, gap_len + 1):
                baseline[index, gap_start + offset - 1] = last + velocity * offset
        else:
            gap_start = int(rng.integers(3, WINDOW - gap_len - 2))
            baseline[index] = linear_fill(noisy, gap_start, gap_len)
        observed[index] = noisy
        observed[index, gap_start:gap_start + gap_len] = 0.0
        mask[index, gap_start:gap_start + gap_len] = 0.0
    return tuple(torch.from_numpy(value) for value in (observed, mask, baseline, target))


def evaluate(model: RepairGRU, windows: list[np.ndarray], mean: np.ndarray, std: np.ndarray,
             device: torch.device, max_gap: int, seed: int = 2027) -> dict:
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(windows), min(3000, len(windows)), replace=False)
    errors = {'gru_center_m': [], 'linear_center_m': [], 'gru_dimension_log_mae': [],
              'linear_dimension_log_mae': [], 'gru_heading_deg': [], 'linear_heading_deg': []}
    model.eval()
    with torch.inference_mode():
        for index in selected:
            clean = windows[index].copy()
            clean[:, :3] -= clean[0, :3]
            target = (clean - mean) / std
            gap_len = int(rng.integers(1, max_gap + 1))
            gap_start = int(rng.integers(3, WINDOW - gap_len - 2))
            noisy = noisy_inputs(target, mean, std, rng, 1.0)
            baseline = linear_fill(noisy, gap_start, gap_len)
            observed = noisy.copy()
            observed[gap_start:gap_start + gap_len] = 0.0
            mask = np.ones(WINDOW, dtype=np.float32)
            mask[gap_start:gap_start + gap_len] = 0.0
            generated = model(torch.from_numpy(observed[None]).to(device),
                              torch.from_numpy(mask[None]).to(device),
                              torch.from_numpy(baseline[None]).to(device))[0].cpu().numpy()
            generated = generated * std + mean
            linear = baseline * std + mean
            for frame in range(gap_start, gap_start + gap_len):
                gt = clean[frame]
                errors['gru_center_m'].append(float(np.linalg.norm(generated[frame, :3] - gt[:3])))
                errors['linear_center_m'].append(float(np.linalg.norm(linear[frame, :3] - gt[:3])))
                errors['gru_dimension_log_mae'].append(float(np.mean(np.abs(generated[frame, 3:6] - gt[3:6]))))
                errors['linear_dimension_log_mae'].append(float(np.mean(np.abs(linear[frame, 3:6] - gt[3:6]))))
                yaw_gt = np.arctan2(gt[6], gt[7])
                for key, value in (('gru_heading_deg', generated[frame]), ('linear_heading_deg', linear[frame])):
                    yaw = np.arctan2(value[6], value[7])
                    difference = np.arctan2(np.sin(yaw - yaw_gt), np.cos(yaw - yaw_gt))
                    errors[key].append(float(abs(np.degrees(difference))))
    return {key + '_mean': float(np.mean(values)) for key, values in errors.items()}


def main(smoke: bool = False) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    if smoke:
        manifest_path = ROOT / 'segments.csv'
        if not manifest_path.exists():
            manifest_path = ROOT / 'final/manifest.csv'
        manifest = pd.read_csv(manifest_path)
        train_segment = manifest.loc[manifest['split'] == 'training', 'segment'].iloc[0]
        val_segment = manifest.loc[manifest['split'] == 'validation', 'segment'].iloc[0]
        train_tracks = extract_tracks('training', train_segment)
        val_tracks = extract_tracks('validation', val_segment)
        train_windows, val_windows = make_windows(train_tracks), make_windows(val_tracks)
        assert train_windows and val_windows
        assert all(window.shape == (WINDOW, 8) and np.isfinite(window).all()
                   for window in train_windows + val_windows)
        print(json.dumps({'smoke': 'passed', 'train_tracks': len(train_tracks),
                          'validation_tracks': len(val_tracks),
                          'train_windows': len(train_windows), 'validation_windows': len(val_windows)}))
        return
    manifest_path = ROOT / 'segments.csv'
    if not manifest_path.exists():
        manifest_path = ROOT / 'final/manifest.csv'
    manifest = pd.read_csv(manifest_path)
    train_segments = set(manifest.loc[manifest['split'] == 'training', 'segment'])
    val_segments = set(manifest.loc[manifest['split'] == 'validation', 'segment'])
    overlap = train_segments & val_segments
    if overlap:
        raise RuntimeError(f'train/validation segment leakage: {len(overlap)} segments')
    train_path, val_path = OUT / 'train_tracks.pkl', OUT / 'validation_tracks.pkl'
    if train_path.exists() and val_path.exists():
        train_tracks, val_tracks = pickle.loads(train_path.read_bytes()), pickle.loads(val_path.read_bytes())
    else:
        train_tracks, val_tracks = extract_tracks('training'), extract_tracks('validation')
        train_path.write_bytes(pickle.dumps(train_tracks, protocol=pickle.HIGHEST_PROTOCOL))
        val_path.write_bytes(pickle.dumps(val_tracks, protocol=pickle.HIGHEST_PROTOCOL))
    train_windows, val_windows = make_windows(train_tracks), make_windows(val_tracks)
    if not train_windows or not val_windows:
        raise RuntimeError(f'insufficient camera-space tracks: train={len(train_windows)}, val={len(val_windows)}')
    mean = np.concatenate(train_windows).mean(axis=0)
    std = np.concatenate(train_windows).std(axis=0).clip(1e-3)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = RepairGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    epochs, steps_per_epoch, batch_size, max_gap = 12, 500, 64, 12
    log_path = OUT / 'training.log'
    with log_path.open('w') as log:
        for epoch in range(epochs):
            model.train()
            losses = []
            for step in range(steps_per_epoch):
                observed, mask, baseline, target = make_batch(
                    train_windows, mean, std, rng, batch_size, max_gap)
                observed, mask, baseline, target = [value.to(device) for value in
                                                     (observed, mask, baseline, target)]
                output = model(observed, mask, baseline)
                missing = (1.0 - mask).unsqueeze(-1)
                loss = (((output - target) ** 2) * missing).sum() / missing.sum().clamp_min(1.0) / target.shape[-1]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                if (step + 1) % 100 == 0:
                    print(json.dumps({'epoch': epoch + 1, 'step': step + 1,
                                      'masked_train_mse': float(np.mean(losses[-100:]))}), flush=True)
            line = {'epoch': epoch + 1, 'masked_train_mse': float(np.mean(losses)),
                    'train_windows': len(train_windows), 'val_windows': len(val_windows)}
            log.write(json.dumps(line) + '\n')
            log.flush()
            print(json.dumps(line), flush=True)
    metrics = evaluate(model, val_windows, mean, std, device, max_gap)
    checkpoint = {'model': model.state_dict(), 'mean': mean, 'std': std,
                  'window': WINDOW, 'max_gap': max_gap, 'seed': SEED,
                  'coordinates': 'KITTI camera frame per image; no Waymo vehicle poses',
                  'measurement_noise_std': MEASUREMENT_NOISE.tolist()}
    torch.save(checkpoint, OUT / 'camera_repair_gru.pt')
    report = {'train_tracks': len(train_tracks), 'validation_tracks': len(val_tracks),
              'train_windows': len(train_windows), 'validation_windows': len(val_windows),
              'coordinates': checkpoint['coordinates'], 'max_gap_frames': max_gap,
              'metrics': metrics,
              'caveat': 'synthetic missed detections and modeled measurement noise; not end-to-end detector repair'}
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    main(parser.parse_args().smoke)
