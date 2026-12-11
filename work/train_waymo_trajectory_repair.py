#!/usr/bin/env python3
from __future__ import annotations

import json
import argparse
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path('/data2/sh224764/waymo_front_500')
OUT = ROOT / 'research/trajectory_repair'
WINDOW = 20
CLASS_IDS = {1: 0, 2: 1, 4: 2}
SEED = 41


def extract_tracks(split: str, segments: list[str] | None = None) -> list[dict]:
    manifest = pd.read_csv(ROOT / 'final/manifest.csv')
    tracks = []
    selected = manifest.loc[manifest['split'] == split, 'segment']
    if segments is not None:
        selected = selected[selected.isin(segments)]
    for segment in selected:
        box_path = ROOT / f'final/perception/lidar_box/{segment}.parquet'
        pose_path = ROOT / f'final/perception/vehicle_pose/{segment}.parquet'
        boxes = pd.read_parquet(box_path)
        boxes = boxes[boxes['[LiDARBoxComponent].type'].isin(CLASS_IDS)]
        poses = pd.read_parquet(pose_path, columns=[
            'key.frame_timestamp_micros', '[VehiclePoseComponent].world_from_vehicle.transform'])
        pose_map = {int(row['key.frame_timestamp_micros']): np.asarray(
            row['[VehiclePoseComponent].world_from_vehicle.transform'], dtype=np.float64).reshape(4, 4)
            for _, row in poses.iterrows()}
        timestamp0 = int(poses['key.frame_timestamp_micros'].min())
        for object_id, rows in boxes.groupby('key.laser_object_id', sort=False):
            rows = rows.sort_values('key.frame_timestamp_micros')
            x_vehicle = rows['[LiDARBoxComponent].box.center.x'].to_numpy()
            y_vehicle = rows['[LiDARBoxComponent].box.center.y'].to_numpy()
            if not np.any((x_vehicle >= 2.0) & (x_vehicle <= 20.0) & (np.abs(y_vehicle) <= 15.0)):
                continue
            if len(rows) < 10:
                continue
            chunks = []
            current = []
            previous_timestamp = None
            for row in rows.to_dict('records'):
                timestamp = int(row['key.frame_timestamp_micros'])
                if previous_timestamp is not None and timestamp - previous_timestamp > 150_000:
                    if len(current) >= WINDOW:
                        chunks.append(current)
                    current = []
                pose = pose_map.get(timestamp)
                if pose is None:
                    previous_timestamp = timestamp
                    continue
                comp = '[LiDARBoxComponent].box.'
                center = np.array([row[comp + 'center.x'], row[comp + 'center.y'],
                                   row[comp + 'center.z'], 1.0], dtype=np.float64)
                center_world = (pose @ center)[:3]
                heading = float(row[comp + 'heading'])
                forward_world = pose[:3, :3] @ np.array([np.cos(heading), np.sin(heading), 0.0])
                yaw_world = np.arctan2(forward_world[1], forward_world[0])
                size = [float(row[comp + 'size.x']), float(row[comp + 'size.y']),
                        float(row[comp + 'size.z'])]
                current.append([timestamp, *center_world, *np.log(np.maximum(size, 1e-3)),
                                np.sin(yaw_world), np.cos(yaw_world)])
                previous_timestamp = timestamp
            if len(current) >= WINDOW:
                chunks.append(current)
            for chunk in chunks:
                values = np.asarray(chunk, dtype=np.float32)
                values[:, 1:4] -= values[0, 1:4]
                tracks.append({'segment': segment, 'object_id': str(object_id),
                               'class_id': CLASS_IDS[int(rows['[LiDARBoxComponent].type'].iloc[0])],
                               'state': values[:, 1:]})
    return tracks


def make_windows(tracks: list[dict]) -> list[np.ndarray]:
    windows = []
    for track in tracks:
        states = track['state']
        for start in range(0, len(states) - WINDOW + 1, 5):
            window = states[start:start + WINDOW].copy()
            window[:, :3] -= window[0, :3]
            windows.append(window)
    return windows


class RepairGRU(nn.Module):
    def __init__(self, state_dim: int = 8, hidden: int = 128):
        super().__init__()
        self.encoder = nn.GRU(state_dim * 2 + 1, hidden, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=0.1)
        self.decoder = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(),
                                     nn.Linear(hidden, state_dim))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, observed: torch.Tensor, mask: torch.Tensor,
                baseline: torch.Tensor) -> torch.Tensor:
        features = torch.cat([observed, mask.unsqueeze(-1), baseline], dim=-1)
        encoded, _ = self.encoder(features)
        return baseline + self.decoder(encoded)


def linear_fill(values: np.ndarray, start: int, length: int) -> np.ndarray:
    baseline = values.copy()
    left, right = values[start - 1], values[start + length]
    for offset, index in enumerate(range(start, start + length), start=1):
        baseline[index] = left + (offset / (length + 1)) * (right - left)
    return baseline


def make_batch(windows: list[np.ndarray], mean: np.ndarray, std: np.ndarray,
               rng: np.random.Generator, batch_size: int,
               max_gap: int) -> tuple[torch.Tensor, ...]:
    targets = np.stack([windows[i] for i in rng.integers(0, len(windows), batch_size)])
    targets = (targets - mean) / std
    observed = targets.copy()
    mask = np.ones((batch_size, WINDOW), dtype=np.float32)
    baseline = targets.copy()
    gap_starts, gap_lens = [], []
    for i in range(batch_size):
        gap_len = int(rng.integers(1, max_gap + 1))
        gap_start = int(rng.integers(3, WINDOW - gap_len - 2))
        observed[i, gap_start:gap_start + gap_len] = 0.0
        mask[i, gap_start:gap_start + gap_len] = 0.0
        baseline[i] = linear_fill(targets[i], gap_start, gap_len)
        gap_starts.append(gap_start)
        gap_lens.append(gap_len)
    return (torch.from_numpy(observed), torch.from_numpy(mask), torch.from_numpy(baseline), torch.from_numpy(targets),
            torch.tensor(gap_starts), torch.tensor(gap_lens))


def evaluate(model: RepairGRU, windows: list[np.ndarray], mean: np.ndarray, std: np.ndarray,
             device: torch.device, max_gap: int, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    count = min(2000, len(windows))
    indices = rng.choice(len(windows), count, replace=False)
    totals = {'gru_center': [], 'linear_center': [], 'hold_center': [],
              'gru_dimension': [], 'linear_dimension': [], 'gru_yaw_deg': [], 'linear_yaw_deg': []}
    model.eval()
    with torch.inference_mode():
        for index in indices:
            target = windows[index].copy()
            target[:, :3] -= target[0, :3]
            gap_len = int(rng.integers(1, max_gap + 1))
            gap_start = int(rng.integers(3, WINDOW - gap_len - 2))
            gap = slice(gap_start, gap_start + gap_len)
            observed = target.copy()
            observed[gap] = 0.0
            mask = np.ones(WINDOW, dtype=np.float32)
            mask[gap] = 0.0
            baseline = linear_fill(target, gap_start, gap_len)
            norm_input = (observed - mean) / std
            norm_input[gap] = 0.0
            norm_baseline = (baseline - mean) / std
            tensor_input = torch.from_numpy(norm_input[None]).to(device)
            tensor_mask = torch.from_numpy(mask[None]).to(device)
            tensor_baseline = torch.from_numpy(norm_baseline[None]).to(device)
            generated = model(tensor_input, tensor_mask, tensor_baseline)[0].cpu().numpy() * std + mean
            for frame_index in range(gap_start, gap_start + gap_len):
                linear = baseline[frame_index]
                hold = target[gap_start - 1]
                gt = target[frame_index]
                totals['gru_center'].append(np.linalg.norm(generated[frame_index, :3] - gt[:3]))
                totals['linear_center'].append(np.linalg.norm(linear[:3] - gt[:3]))
                totals['hold_center'].append(np.linalg.norm(hold[:3] - gt[:3]))
                totals['gru_dimension'].append(np.mean(np.abs(generated[frame_index, 3:6] - gt[3:6])))
                totals['linear_dimension'].append(np.mean(np.abs(linear[3:6] - gt[3:6])))
                yaw_gt = np.arctan2(gt[6], gt[7])
                yaw_gru = np.arctan2(generated[frame_index, 6], generated[frame_index, 7])
                yaw_linear = np.arctan2(linear[6], linear[7])
                totals['gru_yaw_deg'].append(abs(np.arctan2(np.sin(yaw_gru - yaw_gt),
                                                            np.cos(yaw_gru - yaw_gt))) * 180 / np.pi)
                totals['linear_yaw_deg'].append(abs(np.arctan2(np.sin(yaw_linear - yaw_gt),
                                                               np.cos(yaw_linear - yaw_gt))) * 180 / np.pi)
    return {key + '_mean': float(np.mean(values)) for key, values in totals.items()}


def main(smoke: bool = False, max_gap: int = 5) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    if smoke:
        manifest = pd.read_csv(ROOT / 'final/manifest.csv')
        train_segment = manifest.loc[manifest['split'] == 'training', 'segment'].iloc[0]
        val_segment = manifest.loc[manifest['split'] == 'validation', 'segment'].iloc[0]
        train_tracks = extract_tracks('training', [train_segment])
        val_tracks = extract_tracks('validation', [val_segment])
        assert train_tracks and val_tracks
        assert all(track['state'].shape[1] == 8 and np.isfinite(track['state']).all()
                   for track in train_tracks + val_tracks)
        print(json.dumps({'train_tracks': len(train_tracks), 'val_tracks': len(val_tracks),
                          'train_windows': len(make_windows(train_tracks)),
                          'val_windows': len(make_windows(val_tracks))}))
        return
    train_path, val_path = OUT / 'train_tracks.pkl', OUT / 'validation_tracks.pkl'
    if train_path.exists() and val_path.exists():
        train_tracks = pickle.loads(train_path.read_bytes())
        val_tracks = pickle.loads(val_path.read_bytes())
    else:
        train_tracks = extract_tracks('training')
        val_tracks = extract_tracks('validation')
        train_path.write_bytes(pickle.dumps(train_tracks, protocol=pickle.HIGHEST_PROTOCOL))
        val_path.write_bytes(pickle.dumps(val_tracks, protocol=pickle.HIGHEST_PROTOCOL))
    train_windows, val_windows = make_windows(train_tracks), make_windows(val_tracks)
    if not train_windows or not val_windows:
        raise RuntimeError(f'not enough trajectories: train={len(train_windows)}, val={len(val_windows)}')
    all_train = np.concatenate(train_windows, axis=0)
    mean = all_train.mean(axis=0)
    std = all_train.std(axis=0).clip(1e-3)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = RepairGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    epochs, steps_per_epoch, batch_size = 12, 500, 64
    for epoch in range(epochs):
        model.train()
        losses = []
        for _ in range(steps_per_epoch):
            observed, mask, baseline, target, starts, lengths = make_batch(
                train_windows, mean, std, rng, batch_size, max_gap)
            observed, mask, baseline, target = (tensor.to(device) for tensor in (observed, mask, baseline, target))
            output = model(observed, mask, baseline)
            missing = (1.0 - mask).unsqueeze(-1)
            loss = (((output - target) ** 2) * missing).sum() / missing.sum().clamp_min(1.0) / target.shape[-1]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(json.dumps({'epoch': epoch + 1, 'train_masked_mse': float(np.mean(losses)),
                          'train_windows': len(train_windows), 'val_windows': len(val_windows),
                          'device': str(device)}), flush=True)

    metrics = evaluate(model, val_windows, mean, std, device, max_gap)
    suffix = f'gap{max_gap}'
    torch.save({'model': model.state_dict(), 'mean': mean, 'std': std,
                'window': WINDOW, 'max_gap': max_gap, 'seed': SEED}, OUT / f'repair_gru_residual_{suffix}.pt')
    result = {'train_tracks': len(train_tracks), 'val_tracks': len(val_tracks),
              'train_windows': len(train_windows), 'val_windows': len(val_windows),
              'max_gap_frames': max_gap,
              'metrics': metrics, 'caveat': 'GT-track synthetic-gap imputation; not detector-output end-to-end evaluation'}
    (OUT / f'metrics_residual_{suffix}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--max-gap', type=int, default=5)
    arguments = parser.parse_args()
    if not 1 <= arguments.max_gap <= WINDOW - 7:
        parser.error(f'--max-gap must be in [1, {WINDOW - 7}]')
    main(smoke=arguments.smoke, max_gap=arguments.max_gap)
