#!/usr/bin/env python3
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from repair_monocon_tracks import repair as repair_tracks
from retune_waymo_generator_thresholds import (
    BOOTSTRAP_ITERATIONS, OUT as TUNED_OUT, SPLIT_SEED, paired_deltas, split_for_fold,
)
from run_waymo_nested_cv import (
    FOLDS, KITTI, RESULTS, ROOT, RANGES, cross_validated_pooled, file_sha256,
    generate_prepared, load_gt_and_transforms, load_tables, pooled,
    prepare_generator, segment_records,
)
from train_waymo_camera_trajectory_repair import train_fold_model


OUT = RESULTS / 'nested_cv_5fold' / 'causal_forecast'
FORECAST_HORIZON = 3
TAIL_SCORE_DECAY = 0.2
TAIL_MIN_SCORE = 0.05


def repair_predictions(base: dict, rows: list[dict], checkpoint_path: Path | None,
                       repair_internal_gaps: bool = False,
                       use_forecast: bool = True) -> dict:
    payload = {'img_bbox': [copy.deepcopy(base[(row['segment'], row['sample_id'])])
                            for row in rows]}
    forecast_bundle = None
    if checkpoint_path is not None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = __import__('train_waymo_trajectory_repair').RepairGRU().to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        forecast_bundle = {
            'model': model, 'device': device,
            'mean': np.asarray(checkpoint['mean'], dtype=np.float32),
            'std': np.asarray(checkpoint['std'], dtype=np.float32),
            'window': int(checkpoint['window']), 'max_horizon': FORECAST_HORIZON,
        }
    summary = repair_tracks(payload, rows, FORECAST_HORIZON, TAIL_SCORE_DECAY,
        False, model_bundle=None, ungated_tail=use_forecast, forecast_bundle=forecast_bundle,
        forecast_center_only=False, repair_internal_gaps=repair_internal_gaps)
    return ({(row['segment'], row['sample_id']): frame
             for row, frame in zip(rows, payload['img_bbox'])}, summary)


def bootstrap_metrics(records: dict, fold_segments: dict[int, list[str]],
                      samples: list[dict]) -> dict:
    point = cross_validated_pooled(records, fold_segments)
    boot = [cross_validated_pooled(records, fold_segments, sample) for sample in samples]
    return {
        **point,
        **{metric + '_ci95': [float(np.percentile([item[metric] or 0. for item in boot], 2.5)),
                              float(np.percentile([item[metric] or 0. for item in boot], 97.5))]
           for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                          'ap3d_iou70', 'recall_iou70')},
    }


def train_or_restore(tracks: list[dict], checkpoint_path: Path, seed: int) -> dict:
    expected_segments = sorted({track['segment'] for track in tracks})
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if (checkpoint.get('seed') == seed and
                checkpoint.get('training_segment_ids') == expected_segments and
                'causal suffix forecasts' in checkpoint.get('training_tasks', '')):
            return {'training_segment_ids': expected_segments,
                    'segments': len(expected_segments),
                    'tracks': checkpoint['training_tracks'],
                    'windows': checkpoint['training_windows'],
                    'training_tasks': checkpoint['training_tasks'],
                    'checkpoint': str(checkpoint_path), 'restored': True}
    return train_fold_model(tracks, checkpoint_path, seed=seed)


def main() -> None:
    folds = pd.read_csv(FOLDS)
    rows = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()]
    threshold_report = json.loads((TUNED_OUT / 'report.json').read_text())
    if (threshold_report.get('split_seed') != SPLIT_SEED or
            threshold_report.get('fold_manifest_sha256') != file_sha256(FOLDS)):
        raise RuntimeError('Generator thresholds do not match the fixed folds')
    gt, transforms, intrinsics = load_gt_and_transforms(rows)
    candidates, _ = load_tables(intrinsics)
    track_cache = ROOT / 'research/trajectory_repair_camera_cv/car_tracks.pkl'
    tracks = pickle.loads(track_cache.read_bytes())
    if not {track['segment'] for track in tracks}.issubset(set(folds.segment)):
        raise RuntimeError('Trajectory cache contains segments outside the fixed 500')

    system_names = ('2D-to-3D', '2D-to-3D+causal CV-tail forecast',
                    '2D-to-3D+causal GRU-tail forecast',
                    '2D-to-3D+linear gap repair',
                    '2D-to-3D+linear gap repair+causal GRU-tail forecast')
    all_records = {name: {bounds: {} for bounds in RANGES} for name in system_names}
    fold_segments, fold_training = {}, []
    for fold in range(5):
        train_segments, _tune_segments, heldout = split_for_fold(folds, fold)
        outer_train = train_segments | _tune_segments
        test_rows = [row for row in rows if row['segment'] in heldout]
        fold_dir = RESULTS / 'nested_cv_5fold' / f'fold_{fold}'
        fitted = pickle.load((fold_dir / 'fitted_generators.pkl').open('rb'))
        if fitted.get('training_segments') != sorted(outer_train):
            raise RuntimeError(f'fold {fold}: 2D-to-3D model does not use exactly the outer 400')
        selected = threshold_report['thresholds_by_fold'][fold]
        prepared = prepare_generator(candidates, test_rows, heldout, fitted['models'],
            fitted['near_classifier'], fitted['close_classifier'])
        base = generate_prepared(prepared, selected['near_threshold'],
                                 selected['close_threshold'], include_empty=True)
        cv_tail, cv_summary = repair_predictions(base, test_rows, None)

        fold_tracks = [track for track in tracks if track['segment'] in outer_train]
        checkpoint_path = OUT / f'fold_{fold}' / 'causal_forecast_gru.pt'
        training = train_or_restore(fold_tracks, checkpoint_path, seed=9100 + fold)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        tracked_segments = {track['segment'] for track in fold_tracks}
        if (set(checkpoint.get('training_segment_ids', [])) != tracked_segments or
                not tracked_segments.issubset(outer_train) or
                'causal suffix forecasts' not in checkpoint.get('training_tasks', '')):
            raise RuntimeError(f'fold {fold}: causal GRU fit provenance is invalid')
        gru_tail, gru_summary = repair_predictions(base, test_rows, checkpoint_path)
        linear_gap, linear_summary = repair_predictions(
            base, test_rows, None, repair_internal_gaps=True, use_forecast=False)
        hybrid, hybrid_summary = repair_predictions(
            base, test_rows, checkpoint_path, repair_internal_gaps=True, use_forecast=True)

        for name, prediction_map in ((system_names[0], base), (system_names[1], cv_tail),
                                     (system_names[2], gru_tail), (system_names[3], linear_gap),
                                     (system_names[4], hybrid)):
            records = segment_records(prediction_map, test_rows, gt, transforms)
            for bounds in RANGES:
                all_records[name][bounds].update(records[bounds])
        fold_segments[fold] = sorted(heldout)
        fold_training.append({
            'fold': fold, 'training_segments': 400, 'outer_test_segments': 100,
            'trained_track_segments': len(tracked_segments),
            'training_track_count': training['tracks'], 'training_windows': training['windows'],
            'training_segment_ids_sha256': __import__('hashlib').sha256(
                '\n'.join(sorted(tracked_segments)).encode()).hexdigest(),
            'checkpoint': str(checkpoint_path),
            'training_objective': training['training_tasks'],
            'cv_tail_repair': cv_summary, 'gru_tail_repair': gru_summary,
            'linear_gap_repair': linear_summary, 'hybrid_repair': hybrid_summary,
        })
        print(f'fold {fold}: trained suffix-forecast GRU on {len(tracked_segments)} train segments; '
              f'test={len(heldout)}', flush=True)

    rng = np.random.default_rng(SPLIT_SEED)
    samples = [{fold: rng.integers(0, len(fold_segments[fold]), len(fold_segments[fold]))
                for fold in range(5)} for _ in range(BOOTSTRAP_ITERATIONS)]
    metrics = {name: {f'{bounds[0]:g}-{bounds[1]:g}m': bootstrap_metrics(
        all_records[name][bounds], fold_segments, samples) for bounds in RANGES}
        for name in system_names}
    comparisons = {}
    for first, second in ((system_names[1], system_names[0]),
                          (system_names[2], system_names[1]),
                          (system_names[3], system_names[0]),
                          (system_names[4], system_names[3])):
        comparisons[first + ' minus ' + second] = {}
        for bounds in RANGES:
            label = f'{bounds[0]:g}-{bounds[1]:g}m'
            point = paired_deltas(all_records[first][bounds], all_records[second][bounds],
                                  fold_segments, None)
            boot = [paired_deltas(all_records[first][bounds], all_records[second][bounds],
                                  fold_segments, sample) for sample in samples]
            comparisons[first + ' minus ' + second][label] = {
                metric: {'delta': point[metric], 'ci95': [
                    float(np.percentile([item[metric] for item in boot], 2.5)),
                    float(np.percentile([item[metric] for item in boot], 97.5))]}
                for metric in point
            }

    final_training = train_or_restore(tracks, OUT / 'final_causal_forecast_gru_500.pt', seed=9200)
    report = {
        'split_seed': SPLIT_SEED, 'fold_manifest': str(FOLDS),
        'fold_manifest_sha256': file_sha256(FOLDS),
        'frame_manifest_sha256': file_sha256(KITTI / 'frame_manifest.jsonl'),
        'training_segments_per_outer_fold': 400, 'outer_test_segments_per_fold': 100,
        'systems': list(system_names),
        'forecast_horizon_frames': FORECAST_HORIZON,
        'tail_score_decay': TAIL_SCORE_DECAY, 'tail_min_score': TAIL_MIN_SCORE,
        'internal_gap_repair': False,
        'causality': 'forecast consumes only detections through each track last observation; no later detections, future images, poses, or labels enter forecast state',
        'thresholds_source': str(TUNED_OUT / 'report.json'),
        'bootstrap_unit': 'paired segment resampling within each outer fold',
        'bootstrap_iterations': BOOTSTRAP_ITERATIONS,
        'metric': 'custom camera-frame oriented 3D IoU; not official Waymo mAP',
        'fold_training': fold_training, 'metrics': metrics,
        'paired_comparisons': comparisons,
        'final_training': {'training_segments': 500,
                           'training_track_segments': final_training['segments'],
                           'checkpoint': str(OUT / 'final_causal_forecast_gru_500.pt'),
                           'independent_test_metrics_on_these_500_segments': None},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'report': str(OUT / 'report.json'),
                      'final_training_segments': 500,
                      'independent_test_metrics_on_these_500_segments': None}, indent=2))


if __name__ == '__main__':
    main()
