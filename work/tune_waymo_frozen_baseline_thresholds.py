#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from run_waymo_nested_cv import (
    FOLDS, KITTI, RESULTS, ROOT, RANGES, cross_validated_pooled,
    file_sha256, fold_prediction_rows, load_gt_and_transforms,
    pooled, prediction_rows, segment_records,
)


OUT = RESULTS / 'nested_cv_5fold' / 'frozen_baseline_thresholds'
SPLIT_SEED = 20261204
THRESHOLDS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9)
BASELINE_PATHS = {
    'MonoCon': (RESULTS / 'monocon_zero_shot_train/predictions.pkl',
                RESULTS / 'monocon_zero_shot_val_verified/predictions.pkl'),
    'MonoDGP': (RESULTS / 'monodgp_zero_shot_train/predictions.pkl',
                RESULTS / 'monodgp_zero_shot/predictions.pkl'),
    'MonoDETR': (RESULTS / 'monodetr_zero_shot_aspect_train/predictions.pkl',
                 RESULTS / 'monodetr_zero_shot_aspect/predictions.pkl'),
}


def filter_predictions(predictions: dict, threshold: float) -> dict:
    result = {}
    for key, frame in predictions.items():
        keep = np.asarray(frame['score']) >= threshold
        result[key] = {name: np.asarray(value)[keep] for name, value in frame.items()
                       if name in ('name', 'bbox', 'dimensions', 'location', 'rotation_y', 'score')}
    return result


def score_threshold(predictions: dict, rows: list[dict], segments: set[str],
                    threshold: float, gt: dict, transforms: dict) -> float:
    selected_rows = [row for row in rows if row['segment'] in segments]
    records = segment_records(filter_predictions(predictions, threshold), selected_rows,
                              gt, transforms)
    f1_values = []
    for bounds in RANGES:
        result = pooled(records[bounds], sorted(segments))
        recall = result['recall_iou25'] or 0.0
        precision = recall * result['gt'] / result['predictions'] if result['predictions'] else 0.0
        f1_values.append(2 * precision * recall / (precision + recall)
                         if precision + recall else 0.0)
    return float(np.mean(f1_values))


def paired_delta_all(first: dict, second: dict, fold_segments: dict,
                     samples_by_fold: dict | None) -> dict:
    deltas = {metric: [] for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50',
                                        'recall_iou50', 'ap3d_iou70', 'recall_iou70')}
    for fold, segments in fold_segments.items():
        sample = None if samples_by_fold is None else samples_by_fold[fold]
        first_result, second_result = pooled(first, segments, sample), pooled(second, segments, sample)
        for metric in deltas:
            deltas[metric].append((first_result[metric] or 0.0) -
                                  (second_result[metric] or 0.0))
    return {metric: float(np.mean(values)) for metric, values in deltas.items()}


def main() -> None:
    fold_table = pd.read_csv(FOLDS)
    rows = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()]
    gt, transforms, _ = load_gt_and_transforms(rows)
    predictions = {}
    provenance = {}
    for name, paths in BASELINE_PATHS.items():
        predictions[name] = {}
        provenance[name] = {}
        for split, path in zip(('training', 'validation'), paths):
            metadata_path = path.parent / 'run.json'
            metadata = json.loads(metadata_path.read_text())
            if Path(metadata['data_root']).resolve() != KITTI.resolve():
                raise RuntimeError(f'{name} cache uses a different dataset view')
            predictions[name].update(prediction_rows(path, split, rows))
            provenance[name][split] = {
                'prediction_sha256': file_sha256(path),
                'checkpoint': metadata.get('checkpoint'),
                'checkpoint_sha256': metadata.get('checkpoint_sha256'),
                'decoder_min_score': metadata.get('threshold', metadata.get('detection_threshold')),
            }

    selected_by_fold = {}
    oof_by_model = {name: {} for name in predictions}
    oof_generator = {bounds: {} for bounds in RANGES}
    thresholds_by_fold = []
    for fold in range(5):
        heldout = set(fold_table.loc[fold_table.fold == fold, 'segment'])
        outer_train = fold_table[fold_table.fold != fold]
        train_segments, tune_segments = set(), set()
        for source_split in ('training', 'validation'):
            part = outer_train[outer_train.split == source_split].sort_values('segment')
            ordered = np.random.default_rng(SPLIT_SEED + fold).permutation(part.segment.to_numpy())
            tune_segments.update(ordered[:len(ordered) // 4])
            train_segments.update(ordered[len(ordered) // 4:])
        if (len(train_segments), len(tune_segments), len(heldout)) != (300, 100, 100):
            raise RuntimeError(f'fold {fold}: expected 300/100/100 nested split')
        test_rows = [row for row in rows if row['segment'] in heldout]
        generator_path = RESULTS / 'nested_cv_5fold' / f'fold_{fold}' / 'generator_predictions.pkl'
        generator_predictions = fold_prediction_rows(generator_path, test_rows)
        generator_records = segment_records(generator_predictions, test_rows, gt, transforms)
        for bounds in RANGES:
            oof_generator[bounds].update(generator_records[bounds])
        fold_thresholds = {'fold': fold, 'train_segments': len(train_segments),
                           'tune_segments': len(tune_segments), 'test_segments': len(heldout),
                           'models': {}}
        for name, all_predictions in predictions.items():
            best = None
            for threshold in THRESHOLDS:
                score = score_threshold(all_predictions, rows, tune_segments, threshold,
                                        gt, transforms)
                candidate = (score, -threshold)
                if best is None or candidate > best[0]:
                    best = (candidate, threshold, score)
            _, threshold, tune_score = best
            selected = filter_predictions(all_predictions, threshold)
            test_predictions = {key: selected[key] for key in selected
                                if key[0] in heldout}
            records = segment_records(test_predictions, test_rows, gt, transforms)
            for bounds in RANGES:
                oof_by_model[name].setdefault(bounds, {}).update(records[bounds])
            fold_thresholds['models'][name] = {
                'score_threshold': threshold,
                'tune_mean_f1_iou25_both_ranges': tune_score,
                'outer_test': {f'{low:g}-{high:g}m': pooled(records[(low, high)], sorted(heldout))
                               for low, high in RANGES},
            }
        thresholds_by_fold.append(fold_thresholds)
        print(f'fold {fold}: calibrated baseline score thresholds on 100 tune segments', flush=True)

    fold_segments = {fold: sorted(fold_table.loc[fold_table.fold == fold, 'segment'])
                     for fold in range(5)}
    rng = np.random.default_rng(SPLIT_SEED)
    samples = [{fold: rng.integers(0, len(fold_segments[fold]), len(fold_segments[fold]))
                for fold in range(5)} for _ in range(1000)]
    metrics = {}
    for name, per_range in oof_by_model.items():
        metrics[name] = {}
        for bounds, records in per_range.items():
            point = cross_validated_pooled(records, fold_segments)
            boot = [cross_validated_pooled(records, fold_segments, sample)
                    for sample in samples]
            metrics[name][f'{bounds[0]:g}-{bounds[1]:g}m'] = {
                **point,
                **{metric + '_ci95': [float(np.percentile([item[metric] or 0.0 for item in boot], 2.5)),
                                      float(np.percentile([item[metric] or 0.0 for item in boot], 97.5))]
                   for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                                  'ap3d_iou70', 'recall_iou70')},
            }
    paired_comparisons = {}
    for name, per_range in oof_by_model.items():
        paired_comparisons[name] = {}
        for bounds, records in per_range.items():
            key = f'{bounds[0]:g}-{bounds[1]:g}m'
            paired_comparisons[name][key] = {}
            point = paired_delta_all(oof_generator[bounds], records, fold_segments, None)
            boot = [paired_delta_all(oof_generator[bounds], records, fold_segments, sample)
                    for sample in samples]
            for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                           'ap3d_iou70', 'recall_iou70'):
                paired_comparisons[name][key][metric] = {
                    'generator_minus_baseline': point[metric],
                    'delta_ci95': [float(np.percentile([item[metric] for item in boot], 2.5)),
                                   float(np.percentile([item[metric] for item in boot], 97.5))],
                }
    OUT.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(FOLDS.read_bytes()).hexdigest()
    (OUT / 'report.json').write_text(json.dumps({
        'fold_manifest_sha256': digest,
        'frame_manifest_sha256': file_sha256(KITTI / 'frame_manifest.jsonl'),
        'split_seed': SPLIT_SEED,
        'thresholds': list(THRESHOLDS), 'threshold_tune_segments_per_fold': 100,
        'outer_test_segments_per_fold': 100, 'train_segments_per_fold': 300,
        'threshold_objective': 'mean F1 at custom oriented 3D IoU 0.25 across 2-5m and 5-10m on inner tune segments',
        'bootstrap_unit': 'segment, resampled within outer fold',
        'bootstrap_iterations': len(samples),
        'metric': 'custom camera-frame oriented 3D IoU; not official Waymo mAP',
        'baseline_cache_provenance': provenance,
        'thresholds_by_fold': thresholds_by_fold, 'metrics': metrics,
        'paired_comparisons_to_generator': paired_comparisons,
    }, indent=2) + '\n')
    with (OUT / 'summary.csv').open('w', newline='') as stream:
        fields = ('range', 'system', 'score_threshold', 'ap3d_iou25', 'ap3d_iou25_ci95',
                  'recall_iou25', 'recall_iou25_ci95', 'ap3d_iou50', 'recall_iou50',
                  'ap3d_iou70', 'recall_iou70')
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, ranges in metrics.items():
            for bounds, result in ranges.items():
                row = {'range': bounds, 'system': name, **result}
                row['score_threshold'] = ','.join(str(item['models'][name]['score_threshold'])
                                                   for item in thresholds_by_fold)
                row['ap3d_iou25_ci95'] = ','.join(map(str, result['ap3d_iou25_ci95']))
                row['recall_iou25_ci95'] = ','.join(map(str, result['recall_iou25_ci95']))
                writer.writerow({key: row.get(key) for key in fields})
    print(json.dumps({'report': str(OUT / 'report.json'),
                      'summary': str(OUT / 'summary.csv'),
                      'thresholds': {name: [fold['models'][name]['score_threshold']
                                            for fold in thresholds_by_fold]
                                     for name in predictions}}, indent=2))


if __name__ == '__main__':
    main()
