#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
from pathlib import Path

from run_waymo_nested_cv import FOLDS, RESULTS, file_sha256


def median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def main() -> None:
    output = RESULTS / 'nested_cv_5fold'
    final_path = output / 'final_training.json'
    report_path = output / 'extended_generator_thresholds/report.json'
    causal_report_path = output / 'causal_forecast/report.json'
    final = json.loads(final_path.read_text())
    report = json.loads(report_path.read_text())
    causal_report = json.loads(causal_report_path.read_text())
    fold_digest = file_sha256(FOLDS)
    if (final.get('fold_manifest_sha256') != fold_digest or
            report.get('fold_manifest_sha256') != fold_digest or
            causal_report.get('fold_manifest_sha256') != fold_digest or
            report.get('split_seed') != 20261204 or
            causal_report.get('final_training', {}).get('training_segments') != 500 or
            len(report.get('thresholds_by_fold', [])) != 5):
        raise RuntimeError('Final model and nested threshold report do not share the fixed folds')
    folds = report['thresholds_by_fold']
    if any((item.get('training_segments'), item.get('tune_segments'),
            item.get('outer_training_segments'), item.get('outer_test_segments')) != (300, 100, 400, 100)
           for item in folds):
        raise RuntimeError('Threshold report has an invalid nested split')
    near = median([float(item['near_threshold']) for item in folds])
    close = median([float(item['close_threshold']) for item in folds])
    source_path = output / final['generator']
    generator = pickle.loads(source_path.read_bytes())
    if generator.get('training_segments') != 500:
        raise RuntimeError('Final generator was not fitted on all 500 segments')
    generator['near_threshold'] = near
    generator['close_threshold'] = close
    generator['threshold_calibration'] = {
        'method': 'median of five inner-fold F1-selected thresholds',
        'objective': report['threshold_objective'],
        'fold_manifest_sha256': fold_digest,
        'source_report': str(report_path),
        'independent_test_metrics_on_these_500_segments': None,
    }
    target_path = output / 'final_generator_500_segments_f1_tuned.pkl'
    with target_path.open('wb') as stream:
        pickle.dump(generator, stream, protocol=pickle.HIGHEST_PROTOCOL)
    final['generator'] = str(target_path)
    final['generator_thresholds'] = {'near': near, 'close': close}
    final['threshold_calibration'] = str(report_path)
    final['causal_forecast_gru'] = {
        'checkpoint': causal_report['final_training']['checkpoint'],
        'training_segments': 500,
        'training_track_segments': causal_report['final_training']['training_track_segments'],
        'independent_test_metrics_on_these_500_segments': None,
        'oof_evaluation_report': str(causal_report_path),
    }
    final['independent_test_metrics_on_these_500_segments'] = None
    final_path.write_text(json.dumps(final, indent=2) + '\n')
    print(json.dumps({'generator': str(target_path), 'training_segments': 500,
                      'near_threshold': near, 'close_threshold': close,
                      'independent_test_metrics_on_these_500_segments': None}, indent=2))


if __name__ == '__main__':
    main()
