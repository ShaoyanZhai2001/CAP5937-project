#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_waymo_camera_trajectory_repair import MEASUREMENT_NOISE, OUT, make_windows
from train_waymo_trajectory_repair import RepairGRU, WINDOW


SEED = 79
MAX_HORIZON = 12


def make_batch(windows: list[np.ndarray], mean: np.ndarray, std: np.ndarray,
               rng: np.random.Generator, batch_size: int):
    clean = np.stack([windows[index] for index in rng.integers(0, len(windows), batch_size)])
    target = (clean - mean) / std
    context = rng.integers(WINDOW - MAX_HORIZON, WINDOW, size=batch_size)
    noise_scale = rng.uniform(0.5, 2.0, size=(batch_size, 1, 1)).astype(np.float32)
    noise = rng.normal(size=target.shape).astype(np.float32)
    observed = target + noise * (MEASUREMENT_NOISE * noise_scale / std)
    mask = np.zeros((batch_size, WINDOW), dtype=np.float32)
    baseline = observed.copy()
    for index, context_length in enumerate(context):
        mask[index, :context_length] = 1.0
        velocity = observed[index, context_length - 1] - observed[index, context_length - 2]
        for frame in range(context_length, WINDOW):
            baseline[index, frame] = observed[index, context_length - 1] + velocity * (
                frame - context_length + 1
            )
        observed[index, context_length:] = 0.0
    return tuple(torch.from_numpy(value) for value in (observed, mask, baseline, target))


def evaluate(model: RepairGRU, windows: list[np.ndarray], mean: np.ndarray,
             std: np.ndarray, device: torch.device, seed: int = 2029) -> dict:
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(windows), min(3000, len(windows)), replace=False)
    errors = {'gru_center_m': [], 'cv_center_m': [], 'gru_dimension_log_mae': [],
              'cv_dimension_log_mae': [], 'gru_heading_deg': [], 'cv_heading_deg': []}
    model.eval()
    with torch.inference_mode():
        for index in selected:
            clean = windows[index].copy()
            context = int(rng.integers(WINDOW - MAX_HORIZON, WINDOW))
            target = (clean - mean) / std
            noisy = target.copy()
            noise = rng.normal(size=noisy[:context].shape).astype(np.float32)
            noise_scale = float(rng.uniform(0.5, 2.0))
            noisy[:context] += noise * (MEASUREMENT_NOISE * noise_scale / std)
            velocity = noisy[context - 1] - noisy[context - 2]
            baseline = noisy.copy()
            for frame in range(context, WINDOW):
                baseline[frame] = noisy[context - 1] + velocity * (frame - context + 1)
            observed = noisy.copy()
            observed[context:] = 0.0
            mask = np.zeros(WINDOW, dtype=np.float32)
            mask[:context] = 1.0
            generated = model(
                torch.from_numpy(observed[None]).to(device),
                torch.from_numpy(mask[None]).to(device),
                torch.from_numpy(baseline[None]).to(device),
            )[0].cpu().numpy() * std + mean
            cv_state = baseline * std + mean
            for frame in range(context, WINDOW):
                truth = clean[frame]
                errors['gru_center_m'].append(float(np.linalg.norm(generated[frame, :3] - truth[:3])))
                errors['cv_center_m'].append(float(np.linalg.norm(cv_state[frame, :3] - truth[:3])))
                errors['gru_dimension_log_mae'].append(float(np.mean(np.abs(generated[frame, 3:6] - truth[3:6]))))
                errors['cv_dimension_log_mae'].append(float(np.mean(np.abs(cv_state[frame, 3:6] - truth[3:6]))))
                truth_yaw = np.arctan2(truth[6], truth[7])
                for name, state in (('gru_heading_deg', generated[frame]),
                                    ('cv_heading_deg', cv_state[frame])):
                    yaw = np.arctan2(state[6], state[7])
                    delta = np.arctan2(np.sin(yaw - truth_yaw), np.cos(yaw - truth_yaw))
                    errors[name].append(float(abs(np.degrees(delta))))
    return {f'{key}_mean': float(np.mean(values)) for key, values in errors.items()}


def main() -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train_tracks = pickle.loads((OUT / 'train_tracks.pkl').read_bytes())
    val_tracks = pickle.loads((OUT / 'validation_tracks.pkl').read_bytes())
    train_windows, val_windows = make_windows(train_tracks), make_windows(val_tracks)
    if not train_windows or not val_windows:
        raise RuntimeError('trajectory forecast requires train and validation windows')
    mean = np.concatenate(train_windows).mean(axis=0)
    std = np.concatenate(train_windows).std(axis=0).clip(1e-3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RepairGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    epochs, steps_per_epoch, batch_size = 8, 400, 64
    log_path = OUT / 'forecast_training.log'
    with log_path.open('w') as log:
        for epoch in range(epochs):
            model.train()
            losses = []
            for step in range(steps_per_epoch):
                observed, mask, baseline, target = make_batch(
                    train_windows, mean, std, rng, batch_size)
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
            record = {'epoch': epoch + 1, 'future_train_mse': float(np.mean(losses))}
            log.write(json.dumps(record) + '\n')
            log.flush()
            print(json.dumps(record), flush=True)
    metrics = evaluate(model, val_windows, mean, std, device)
    checkpoint = {
        'model': model.state_dict(), 'mean': mean, 'std': std,
        'window': WINDOW, 'max_horizon': MAX_HORIZON, 'seed': SEED,
        'coordinates': 'KITTI camera frame; future masked; no vehicle poses',
        'baseline': 'constant velocity from two latest observed states',
    }
    torch.save(checkpoint, OUT / 'camera_forecast_gru.pt')
    report = {
        'train_tracks': len(train_tracks), 'validation_tracks': len(val_tracks),
        'train_windows': len(train_windows), 'validation_windows': len(val_windows),
        'context_frames': [WINDOW - MAX_HORIZON, WINDOW - 1],
        'forecast_horizon_frames': [1, MAX_HORIZON],
        'metrics': metrics,
        'caveat': 'GT-track future forecasting with synthetic measurement noise; not detector-output repair',
    }
    (OUT / 'forecast_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
