#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
import copy
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from repair_monocon_tracks import repair as repair_tracks
from run_waymo_nested_cv import (
    FOLDS, KITTI, RESULTS, ROOT, RANGES, cross_validated_pooled,
    file_sha256, fit_fold, fold_prediction_rows, generate_prepared,
    load_gt_and_transforms, load_tables, pooled, prepare_generator,
    prediction_rows, segment_records,
)
from tune_waymo_frozen_baseline_thresholds import BASELINE_PATHS, filter_predictions
from train_waymo_trajectory_repair import RepairGRU


OUT = RESULTS / 'nested_cv_5fold' / 'extended_generator_thresholds'
NEAR_THRESHOLDS = (0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1)
CLOSE_THRESHOLDS = (0.001, 0.003, 0.005, 0.01, 0.02, 0.05, 0.1,
                    0.2, 0.35, 0.5, 0.7, 0.9)
BOOTSTRAP_ITERATIONS = 1000
SPLIT_SEED = 20261204


def split_for_fold(fold_table: pd.DataFrame, fold: int) -> tuple[set[str], set[str], set[str]]:
    heldout = set(fold_table.loc[fold_table.fold == fold, 'segment'])
    outer_train = fold_table[fold_table.fold != fold]
    train_segments, tune_segments = set(), set()
    for source_split in ('training', 'validation'):
        part = outer_train[outer_train.split == source_split].sort_values('segment')
        ordered = np.random.default_rng(SPLIT_SEED + fold).permutation(part.segment.to_numpy())
        tune_segments.update(ordered[:len(ordered) // 4])
        train_segments.update(ordered[len(ordered) // 4:])
    if (len(train_segments), len(tune_segments), len(heldout)) != (300, 100, 100):
        raise RuntimeError(f'fold {fold}: expected 300/100/100 segments')
    if train_segments & tune_segments or train_segments & heldout or tune_segments & heldout:
        raise RuntimeError(f'fold {fold}: nested segment leakage')
    return train_segments, tune_segments, heldout


def tune_thresholds(prepared: dict, rows: list[dict], tune_segments: set[str],
                    gt: dict, transforms: dict) -> tuple[tuple[float, float], float, list[dict]]:
    best_pair, best_score, surface = None, -np.inf, []
    for near_threshold in NEAR_THRESHOLDS:
        for close_threshold in CLOSE_THRESHOLDS:
            predictions = generate_prepared(prepared, near_threshold, close_threshold)
            records = segment_records(predictions, rows, gt, transforms)
            f1_values, ap_values = [], []
            for bounds in RANGES:
                result = pooled(records[bounds], sorted(tune_segments))
                recall = result['recall_iou25'] or 0.0
                precision = recall * result['gt'] / result['predictions'] if result['predictions'] else 0.0
                f1_values.append(2 * precision * recall / (precision + recall)
                                 if precision + recall else 0.0)
                ap_values.extend(result[metric] or 0.0 for metric in
                                 ('ap3d_iou25', 'ap3d_iou50', 'ap3d_iou70'))
            score = float(np.mean(f1_values))
            surface.append({'near_threshold': near_threshold,
                            'close_threshold': close_threshold,
                            'tune_mean_f1_iou25': score,
                            'tune_mean_ap_iou25_50_70_both_ranges': float(np.mean(ap_values))})
            if score > best_score:
                best_pair, best_score = (near_threshold, close_threshold), score
    return best_pair, best_score, surface


def evaluate_repair_variants(base_predictions: dict, test_rows: list[dict],
                             fold_dir: Path, outer_training_segments: set[str]) -> dict[str, dict]:
    result = {'2D-to-3D': base_predictions}
    linear_payload = {'img_bbox': [copy.deepcopy(base_predictions[(row['segment'], row['sample_id'])])
                                    for row in test_rows]}
    repair_tracks(linear_payload, test_rows, 3, 0.2, False)
    result['2D-to-3D+linear interpolation'] = {
        (row['segment'], row['sample_id']): frame
        for row, frame in zip(test_rows, linear_payload['img_bbox'])}

    checkpoint_path = fold_dir / 'camera_repair_gru.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    recorded_segments = set(checkpoint.get('training_segment_ids', []))
    original_metrics = json.loads((fold_dir / 'metrics.json').read_text())
    if (recorded_segments != set(original_metrics.get('gru_training_segments', [])) or
            not recorded_segments.issubset(outer_training_segments)):
        raise RuntimeError('GRU checkpoint training segments do not match the outer fold')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RepairGRU().to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    gru_payload = {'img_bbox': [copy.deepcopy(base_predictions[(row['segment'], row['sample_id'])])
                                for row in test_rows]}
    repair_tracks(gru_payload, test_rows, 3, 0.2, False, {
        'model': model, 'device': device, 'mean': np.asarray(checkpoint['mean'], np.float32),
        'std': np.asarray(checkpoint['std'], np.float32),
        'window': int(checkpoint['window']),
    })
    result['2D-to-3D+GRU offline repair'] = {
        (row['segment'], row['sample_id']): frame
        for row, frame in zip(test_rows, gru_payload['img_bbox'])}
    return result


def paired_deltas(first: dict, second: dict, fold_segments: dict[int, list[str]],
                  samples: dict[int, np.ndarray] | None) -> dict:
    metrics = ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
               'ap3d_iou70', 'recall_iou70')
    fold_values = {metric: [] for metric in metrics}
    for fold, segments in fold_segments.items():
        sample = None if samples is None else samples[fold]
        first_result = pooled(first, segments, sample)
        second_result = pooled(second, segments, sample)
        for metric in metrics:
            fold_values[metric].append((first_result[metric] or 0.) -
                                       (second_result[metric] or 0.))
    return {metric: float(np.mean(values)) for metric, values in fold_values.items()}


def main() -> None:
    fold_table = pd.read_csv(FOLDS)
    rows = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()]
    if len(fold_table) != 500 or fold_table.segment.nunique() != 500:
        raise RuntimeError('Fixed five-fold manifest is invalid')
    gt, transforms, intrinsics = load_gt_and_transforms(rows)
    candidates, matched = load_tables(intrinsics)
    baseline_report_path = RESULTS / 'nested_cv_5fold' / 'frozen_baseline_thresholds' / 'report.json'
    baseline_report = json.loads(baseline_report_path.read_text())
    if (baseline_report.get('fold_manifest_sha256') != file_sha256(FOLDS) or
            baseline_report.get('split_seed') != SPLIT_SEED):
        raise RuntimeError('Frozen-baseline calibration does not match this fold manifest/seed')
    baseline_thresholds = {item['fold']: item['models'] for item in
                           baseline_report['thresholds_by_fold']}
    baseline_predictions = {}
    for name, paths in BASELINE_PATHS.items():
        baseline_predictions[name] = {}
        for split, path in zip(('training', 'validation'), paths):
            baseline_predictions[name].update(prediction_rows(path, split, rows))
    all_records = {name: {bounds: {} for bounds in RANGES} for name in
                   (*BASELINE_PATHS, '2D-to-3D', '2D-to-3D+linear interpolation',
                    '2D-to-3D+GRU offline repair')}
    thresholds_by_fold, fold_segments = [], {}

    for fold in range(5):
        train_segments, tune_segments, heldout = split_for_fold(fold_table, fold)
        tune_rows = [row for row in rows if row['segment'] in tune_segments]
        test_rows = [row for row in rows if row['segment'] in heldout]
        inner_models, inner_near, inner_close = fit_fold(train_segments, candidates, matched)
        tune_prepared = prepare_generator(candidates, tune_rows, tune_segments,
                                          inner_models, inner_near, inner_close)
        threshold_pair, tune_score, surface = tune_thresholds(
            tune_prepared, tune_rows, tune_segments, gt, transforms)

        fold_dir = RESULTS / 'nested_cv_5fold' / f'fold_{fold}'
        with (fold_dir / 'fitted_generators.pkl').open('rb') as stream:
            fitted = pickle.load(stream)
        if fitted.get('training_segments') != sorted(set(fold_table.loc[
                fold_table.fold != fold, 'segment'])):
            raise RuntimeError(f'fold {fold}: outer generator training provenance mismatch')
        outer_prepared = prepare_generator(candidates, test_rows, heldout,
            fitted['models'], fitted['near_classifier'], fitted['close_classifier'])
        generated = generate_prepared(outer_prepared, *threshold_pair, include_empty=True)
        variants = evaluate_repair_variants(generated, test_rows, fold_dir,
                                            train_segments | tune_segments)
        fold_segments[fold] = sorted(heldout)
        for name, prediction_map in variants.items():
            records = segment_records(prediction_map, test_rows, gt, transforms)
            for bounds in RANGES:
                all_records[name][bounds].update(records[bounds])
        for name, all_predictions in baseline_predictions.items():
            threshold = baseline_thresholds[fold][name]['score_threshold']
            test_predictions = {key: all_predictions[key] for key in all_predictions
                                if key[0] in heldout}
            test_predictions = filter_predictions(test_predictions, threshold)
            records = segment_records(test_predictions, test_rows, gt, transforms)
            for bounds in RANGES:
                all_records[name][bounds].update(records[bounds])
        thresholds_by_fold.append({
            'fold': fold, 'training_segments': 300, 'tune_segments': 100,
            'outer_training_segments': 400, 'outer_test_segments': 100,
            'inner_training_segment_ids_sha256': __import__('hashlib').sha256(
                '\n'.join(sorted(train_segments)).encode()).hexdigest(),
            'threshold_tune_segment_ids_sha256': __import__('hashlib').sha256(
                '\n'.join(sorted(tune_segments)).encode()).hexdigest(),
            'outer_test_segment_ids': sorted(heldout),
            'near_threshold': threshold_pair[0], 'close_threshold': threshold_pair[1],
            'tune_mean_f1_iou25_both_ranges': tune_score,
            'threshold_search_surface': surface,
            'test_frame_count': len(test_rows),
        })
        print(f'fold {fold}: thresholds={threshold_pair}, tune F1={tune_score:.6f}', flush=True)

    rng = np.random.default_rng(SPLIT_SEED)
    samples = [{fold: rng.integers(0, len(fold_segments[fold]), len(fold_segments[fold]))
                for fold in range(5)} for _ in range(BOOTSTRAP_ITERATIONS)]
    metrics, ablations = {}, {}
    for name, ranges in all_records.items():
        metrics[name] = {}
        for bounds, records in ranges.items():
            point = cross_validated_pooled(records, fold_segments)
            boot = [cross_validated_pooled(records, fold_segments, sample) for sample in samples]
            metrics[name][f'{bounds[0]:g}-{bounds[1]:g}m'] = {
                **point,
                **{metric + '_ci95': [float(np.percentile(
                    [item[metric] or 0. for item in boot], 2.5)), float(np.percentile(
                    [item[metric] or 0. for item in boot], 97.5))]
                   for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                                  'ap3d_iou70', 'recall_iou70')},
            }
    for bounds in RANGES:
        range_name = f'{bounds[0]:g}-{bounds[1]:g}m'
        ablations[range_name] = {}
        base = all_records['2D-to-3D'][bounds]
        for name in ('2D-to-3D+linear interpolation', '2D-to-3D+GRU offline repair'):
            other = all_records[name][bounds]
            point = paired_deltas(other, base, fold_segments, None)
            boot = [paired_deltas(other, base, fold_segments, sample) for sample in samples]
            ablations[range_name][name + ' minus 2D-to-3D'] = {
                metric: {'delta': point[metric], 'ci95': [float(np.percentile(
                    [item[metric] for item in boot], 2.5)), float(np.percentile(
                    [item[metric] for item in boot], 97.5))]}
                for metric in point
            }
    baseline_comparisons = {}
    generator_records = all_records['2D-to-3D']
    for baseline_name in BASELINE_PATHS:
        baseline_comparisons[baseline_name] = {}
        for bounds in RANGES:
            baseline_records = all_records[baseline_name][bounds]
            point = paired_deltas(generator_records[bounds], baseline_records,
                                  fold_segments, None)
            boot = [paired_deltas(generator_records[bounds], baseline_records,
                                  fold_segments, sample) for sample in samples]
            baseline_comparisons[baseline_name][f'{bounds[0]:g}-{bounds[1]:g}m'] = {
                metric: {'generator_minus_baseline': point[metric], 'ci95': [
                    float(np.percentile([item[metric] for item in boot], 2.5)),
                    float(np.percentile([item[metric] for item in boot], 97.5))]}
                for metric in point
            }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps({
        'fold_manifest': str(FOLDS), 'fold_manifest_sha256': file_sha256(FOLDS),
        'frame_manifest_sha256': file_sha256(KITTI / 'frame_manifest.jsonl'),
        'split_seed': SPLIT_SEED,
        'training_protocol': '300 inner-train segments; 100 threshold-tune segments; refit on cached 400-segment outer model; 100 outer-test segments',
        'threshold_grid_near': list(NEAR_THRESHOLDS),
        'threshold_grid_close': list(CLOSE_THRESHOLDS),
        'threshold_objective': 'mean F1 at IoU .25 across both distance bins; AP/recall remain outer-test metrics',
        'bootstrap_unit': 'paired video-segment resampling within each outer fold',
        'bootstrap_iterations': BOOTSTRAP_ITERATIONS,
        'metric': 'custom camera-frame oriented 3D IoU; not official Waymo mAP',
        'temporal_caveat': 'linear and bidirectional GRU use future detections for gap repair; offline smoothing only',
        'thresholds_by_fold': thresholds_by_fold, 'metrics': metrics,
        'paired_ablation_deltas': ablations,
        'frozen_baseline_calibration_report': str(baseline_report_path),
        'paired_baseline_deltas': baseline_comparisons,
    }, indent=2) + '\n')
    print(json.dumps({'report': str(OUT / 'report.json'),
                      'thresholds': [{'fold': item['fold'], 'near': item['near_threshold'],
                                      'close': item['close_threshold']}
                                     for item in thresholds_by_fold]}, indent=2))


if __name__ == '__main__':
    main()
