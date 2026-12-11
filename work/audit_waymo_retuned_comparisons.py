#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from run_waymo_nested_cv import (
    FOLDS, KITTI, RESULTS, RANGES, cross_validated_pooled, file_sha256,
    fold_prediction_rows, generate_prepared, load_gt_and_transforms, load_tables,
    pooled, prepare_generator, segment_records,
)
from retune_waymo_generator_thresholds import (
    BOOTSTRAP_ITERATIONS, OUT, SPLIT_SEED, evaluate_repair_variants,
    paired_deltas, split_for_fold,
)
from tune_waymo_frozen_baseline_thresholds import BASELINE_PATHS, filter_predictions


FINETUNED_THRESHOLDS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2,
                        0.35, 0.5, 0.7, 0.9)


def threshold_f1(predictions: dict, rows: list[dict], segments: set[str],
                 threshold: float, gt: dict, transforms: dict) -> float:
    selected = [row for row in rows if row['segment'] in segments]
    records = segment_records(filter_predictions(predictions, threshold), selected, gt, transforms)
    values = []
    for bounds in RANGES:
        result = pooled(records[bounds], sorted(segments))
        recall = result['recall_iou25'] or 0.0
        precision = recall * result['gt'] / result['predictions'] if result['predictions'] else 0.0
        values.append(2 * precision * recall / (precision + recall)
                      if precision + recall else 0.0)
    return float(np.mean(values))


def load_baselines(rows: list[dict]) -> dict:
    result = {}
    for name, paths in BASELINE_PATHS.items():
        result[name] = {}
        for split, path in zip(('training', 'validation'), paths):
            result[name].update(prediction_rows_from_manifest(path, split, rows))
    return result


def prediction_rows_from_manifest(path: Path, split: str, rows: list[dict]) -> dict:
    from run_waymo_nested_cv import prediction_rows
    return prediction_rows(path, split, rows)


def finetuned_paths(fold: int, outer_train: set[str], metrics: dict) -> tuple[Path, Path, Path]:
    fold_dir = RESULTS / 'nested_cv_5fold' / f'fold_{fold}'
    provenance = hashlib.sha256('\n'.join(sorted(outer_train)).encode()).hexdigest()[:10]
    output = fold_dir / f"monocon_finetuned_{provenance}_{metrics['experiment_signature'][:10]}"
    inner_prediction = fold_dir / 'inner_monocon/threshold_predictions/all_candidates/predictions.pkl'
    inner_run = inner_prediction.with_name('run.json')
    checkpoint = Path(metrics['inner_monocon']['checkpoint'])
    try:
        outer_manifest = json.loads((fold_dir / 'monocon_view/fold_segments.json').read_text())
        inner_manifest = json.loads((fold_dir / 'inner_monocon/view/fold_segments.json').read_text())
        inner_meta = json.loads(inner_run.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'fold {fold}: missing inner MonoCon prediction provenance') from exc
    if (inner_manifest.get('training_segments') != sorted(metrics['inner_train_segments']) or
            inner_manifest.get('test_segments') != sorted(metrics['threshold_tune_segments']) or
            outer_manifest.get('training_segments') != sorted(outer_train) or
            outer_manifest.get('test_segments') != sorted(metrics['outer_test_segments'])):
        raise RuntimeError(f'fold {fold}: MonoCon fit segment mismatch')
    if (inner_meta.get('segment_ids') != sorted(metrics['threshold_tune_segments']) or
            inner_meta.get('checkpoint_sha256') != file_sha256(checkpoint)):
        raise RuntimeError(f'fold {fold}: inner MonoCon tune predictions mismatch checkpoint/split')
    training_summary = json.loads((output / 'training/training_summary.json').read_text())
    outer_checkpoint = output / 'training/checkpoints/epoch_003_waymo_finetune.pth'
    if (training_summary.get('seed') != 20260 + fold or
            len(training_summary.get('epochs', [])) != 3 or not outer_checkpoint.is_file()):
        raise RuntimeError(f'fold {fold}: outer MonoCon fit is incomplete')
    output_dirs = sorted(output.glob('test_predictions_*/'))
    matched_prediction = None
    for directory in output_dirs:
        run_path = directory / 'run.json'
        prediction_path = directory / 'predictions.pkl'
        if not run_path.is_file() or not prediction_path.is_file():
            continue
        run = json.loads(run_path.read_text())
        if (run.get('checkpoint_sha256') == file_sha256(outer_checkpoint) and
                run.get('segment_ids') == sorted(metrics['outer_test_segments'])):
            matched_prediction = prediction_path
            break
    if matched_prediction is None:
        raise RuntimeError(f'fold {fold}: no verified outer MonoCon predictions')
    return inner_prediction, checkpoint, matched_prediction


def main() -> None:
    folds = pd.read_csv(FOLDS)
    rows = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()]
    report_path = OUT / 'report.json'
    report = json.loads(report_path.read_text())
    if report.get('split_seed') != SPLIT_SEED or report.get('fold_manifest_sha256') != file_sha256(FOLDS):
        raise RuntimeError('Retuned report uses a different nested split')
    baseline_report = json.loads((RESULTS / 'nested_cv_5fold/frozen_baseline_thresholds/report.json').read_text())
    if baseline_report.get('split_seed') != SPLIT_SEED:
        raise RuntimeError('Frozen baseline threshold calibration uses a different split seed')
    baseline_thresholds = {item['fold']: item['models'] for item in
                           baseline_report['thresholds_by_fold']}
    baselines = load_baselines(rows)
    gt, transforms, intrinsics = load_gt_and_transforms(rows)
    candidates, _matched = load_tables(intrinsics)
    records = {name: {bounds: {} for bounds in RANGES} for name in
        (*BASELINE_PATHS, 'MonoCon fine-tuned', '2D-to-3D',
         '2D-to-3D+linear interpolation', '2D-to-3D+GRU offline repair')}
    thresholds = []
    fold_segments = {}

    for fold in range(5):
        _inner_train, tune_segments, heldout = split_for_fold(folds, fold)
        fold_dir = RESULTS / 'nested_cv_5fold' / f'fold_{fold}'
        outer_meta = json.loads((fold_dir / 'metrics.json').read_text())
        outer_train = set(outer_meta['inner_train_segments']) | set(outer_meta['threshold_tune_segments'])
        test_rows = [row for row in rows if row['segment'] in heldout]
        inner_path, checkpoint, test_path = finetuned_paths(fold, outer_train, outer_meta)
        tune_predictions = fold_prediction_rows(inner_path, [row for row in rows
                                                              if row['segment'] in tune_segments])
        best_threshold, best_f1 = None, -np.inf
        for threshold in FINETUNED_THRESHOLDS:
            score = threshold_f1(tune_predictions,
                [row for row in rows if row['segment'] in tune_segments], tune_segments,
                threshold, gt, transforms)
            if score > best_f1:
                best_threshold, best_f1 = threshold, score
        test_predictions = fold_prediction_rows(test_path, test_rows)
        test_predictions = filter_predictions(test_predictions, best_threshold)
        fine_records = segment_records(test_predictions, test_rows, gt, transforms)
        records['MonoCon fine-tuned'][RANGES[0]].update(fine_records[RANGES[0]])
        records['MonoCon fine-tuned'][RANGES[1]].update(fine_records[RANGES[1]])

        fitted = pickle.load((fold_dir / 'fitted_generators.pkl').open('rb'))
        selected = report['thresholds_by_fold'][fold]
        prepared = prepare_generator(candidates, test_rows, heldout, fitted['models'],
            fitted['near_classifier'], fitted['close_classifier'])
        generated = generate_prepared(prepared, selected['near_threshold'],
                                      selected['close_threshold'], include_empty=True)
        variants = evaluate_repair_variants(generated, test_rows, fold_dir, outer_train)
        for name, prediction_map in variants.items():
            system_records = segment_records(prediction_map, test_rows, gt, transforms)
            for bounds in RANGES:
                records[name][bounds].update(system_records[bounds])

        for name in BASELINE_PATHS:
            threshold = baseline_thresholds[fold][name]['score_threshold']
            test_baseline = {key: frame for key, frame in baselines[name].items()
                             if key[0] in heldout}
            test_baseline = filter_predictions(test_baseline, threshold)
            system_records = segment_records(test_baseline, test_rows, gt, transforms)
            for bounds in RANGES:
                records[name][bounds].update(system_records[bounds])

        fold_segments[fold] = sorted(heldout)
        thresholds.append({'fold': fold, 'monoCon_finetuned_score_threshold': best_threshold,
                           'inner_tune_mean_f1_iou25_both_ranges': best_f1,
                           'inner_tune_segments': len(tune_segments),
                           'outer_test_segments': len(heldout),
                           'inner_checkpoint_sha256': file_sha256(checkpoint),
                           'outer_prediction_file': str(test_path)})
        print(f'fold {fold}: fine-tuned MonoCon threshold={best_threshold}; tune F1={best_f1:.5f}',
              flush=True)

    rng = np.random.default_rng(SPLIT_SEED)
    samples = [{fold: rng.integers(0, len(fold_segments[fold]), len(fold_segments[fold]))
                for fold in range(5)} for _ in range(BOOTSTRAP_ITERATIONS)]
    metrics, comparisons = {}, {}
    generator = records['2D-to-3D']
    reference_systems = ('MonoCon', 'MonoDGP', 'MonoDETR', 'MonoCon fine-tuned',
                         '2D-to-3D+linear interpolation', '2D-to-3D+GRU offline repair')
    for name in reference_systems:
        metrics[name] = {}
        comparisons[name] = {}
        for bounds in RANGES:
            label = f'{bounds[0]:g}-{bounds[1]:g}m'
            system_records = records[name][bounds]
            point = cross_validated_pooled(system_records, fold_segments)
            boot = [cross_validated_pooled(system_records, fold_segments, sample)
                    for sample in samples]
            metrics[name][label] = {
                **point,
                **{metric + '_ci95': [float(np.percentile(
                    [item[metric] or 0. for item in boot], 2.5)), float(np.percentile(
                    [item[metric] or 0. for item in boot], 97.5))]
                   for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                                  'ap3d_iou70', 'recall_iou70')},
            }
            delta = paired_deltas(generator[bounds], system_records, fold_segments, None)
            delta_boot = [paired_deltas(generator[bounds], system_records, fold_segments, sample)
                          for sample in samples]
            comparisons[name][label] = {
                metric: {'generator_minus_system': delta[metric], 'ci95': [
                    float(np.percentile([item[metric] for item in delta_boot], 2.5)),
                    float(np.percentile([item[metric] for item in delta_boot], 97.5))]}
                for metric in delta
            }

    direct_ablation = {}
    for bounds in RANGES:
        label = f'{bounds[0]:g}-{bounds[1]:g}m'
        linear = records['2D-to-3D+linear interpolation'][bounds]
        gru = records['2D-to-3D+GRU offline repair'][bounds]
        point = paired_deltas(gru, linear, fold_segments, None)
        boot = [paired_deltas(gru, linear, fold_segments, sample) for sample in samples]
        direct_ablation[label] = {
            metric: {'gru_minus_linear': point[metric], 'ci95': [
                float(np.percentile([item[metric] for item in boot], 2.5)),
                float(np.percentile([item[metric] for item in boot], 97.5))]}
            for metric in point
        }
    output = {
        'split_seed': SPLIT_SEED, 'fold_manifest_sha256': file_sha256(FOLDS),
        'bootstrap_iterations': BOOTSTRAP_ITERATIONS,
        'bootstrap_unit': 'paired segment bootstrap within outer fold',
        'threshold_objective': 'mean F1 at custom oriented 3D IoU .25 across both bins on inner 100 segments',
        'fine_tuned_monocon_threshold_grid': list(FINETUNED_THRESHOLDS),
        'fine_tuned_monocon_thresholds_by_fold': thresholds,
        'metrics': metrics, 'generator_minus_system': comparisons,
        'direct_gru_minus_linear_ablation': direct_ablation,
        'metric_note': 'custom camera-frame oriented 3D IoU; not official Waymo mAP',
    }
    target = OUT / 'comprehensive_comparisons.json'
    target.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'report': str(target), 'fine_tuned_thresholds':
                      [item['monoCon_finetuned_score_threshold'] for item in thresholds]}, indent=2))


if __name__ == '__main__':
    main()
