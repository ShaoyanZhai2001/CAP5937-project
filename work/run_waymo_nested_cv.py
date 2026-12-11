#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from diagnose_pred2d_temporal_depth import MOTION, STATIC, add_causal_features
from evaluate_waymo_monocon import average_precision, iou3d
from train_waymo_camera_trajectory_repair import train_fold_model
from train_waymo_trajectory_repair import RepairGRU
from repair_monocon_tracks import repair as repair_tracks
import torch


ROOT = Path('/data2/sh224764/waymo_perception_v2/derived/front_near')
KITTI = ROOT / 'research/monocon_waymo'
RESULTS = ROOT / 'research/results'
FOLDS = ROOT / 'research/folds_5.csv'
MATCHED = RESULTS / 'monocon_pred2d_depth'
AXIS = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.],
                 [1., 0., 0., 0.], [0., 0., 0., 1.]])
RANGES = ((2., 5.), (5., 10.))
MODEL_FEATURES = STATIC + ['fx', 'cx', 'cy'] + MOTION
STATIC_DEPTH_FEATURES = STATIC + ['fx', 'cx', 'cy']


def empty_frame() -> dict:
    return {'name': np.array([], dtype='<U16'), 'bbox': np.empty((0, 4), np.float32),
            'dimensions': np.empty((0, 3), np.float32), 'location': np.empty((0, 3), np.float32),
            'rotation_y': np.array([], np.float32), 'score': np.array([], np.float32)}


def experiment_signature() -> str:
    digest = hashlib.sha256()
    for name in ('run_waymo_nested_cv.py', 'train_monocon_waymo.py',
                 'run_monocon_waymo_eval.py', 'train_waymo_camera_trajectory_repair.py',
                 'train_waymo_trajectory_repair.py', 'train_waymo_camera_trajectory_repair.py', 'repair_monocon_tracks.py',
                 'evaluate_waymo_monocon.py', 'monocon_waymo_train_config.yaml'):
        path = Path(__file__).with_name(name)
        digest.update(name.encode())
        digest.update(path.read_bytes())
    digest.update(Path(__file__).with_name('run_monocon_waymo_eval.py').read_bytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def repository_head(path: Path) -> str:
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'],
                                   text=True).strip()


def link_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        destination.unlink()
    destination.symlink_to(source.resolve())


def build_monocon_view(view: Path, rows: list[dict], train_segments: set[str],
                       test_segments: set[str]) -> dict:
    rows_by_segment = defaultdict(list)
    for row in rows:
        rows_by_segment[row['segment']].append(row)
    train_rows = []
    for segment in sorted(train_segments):
        segment_rows = sorted(rows_by_segment[segment], key=lambda row: row['timestamp_micros'])
        for index in range(0, len(segment_rows), 10):
            row = segment_rows[index]
            label = (KITTI / f"{row['split']}/label_2/{row['sample_id']}.txt").read_text().strip()
            if label:
                train_rows.append(row)
    if len(train_rows) % 2:
        train_rows.pop()
    train_ids = [f'{index:06d}' for index in range(len(train_rows))]
    test_rows = [row for row in rows if row['segment'] in test_segments]
    test_ids = [f'{index:06d}' for index in range(len(test_rows))]
    for rows_subset, ids, destination in ((train_rows, train_ids, 'training'),
                                          (test_rows, test_ids, 'validation')):
        for row, new_id in zip(rows_subset, ids):
            source_dir = KITTI / row['split']
            for directory, suffix in (('image_2', '.png'), ('calib', '.txt'), ('label_2', '.txt')):
                link_file(source_dir / directory / f"{row['sample_id']}{suffix}",
                          view / destination / directory / f'{new_id}{suffix}')
    (view / 'ImageSets_1hz').mkdir(parents=True, exist_ok=True)
    (view / 'ImageSets').mkdir(parents=True, exist_ok=True)
    id_text = lambda values: '\n'.join(values) + ('\n' if values else '')
    (view / 'ImageSets_1hz/train.txt').write_text(id_text(train_ids))
    (view / 'ImageSets_1hz/val.txt').write_text(id_text(train_ids))
    (view / 'ImageSets/train.txt').write_text(id_text(train_ids))
    (view / 'ImageSets/val.txt').write_text(id_text(test_ids))
    (view / 'frame_manifest.jsonl').write_text(''.join(json.dumps({
        'sample_id': new_id, 'segment': row['segment'], 'split': 'validation',
        'timestamp_micros': row['timestamp_micros']}) + '\n'
        for row, new_id in zip(test_rows, test_ids)))
    (view / 'fold_segments.json').write_text(json.dumps({
        'training_segments': sorted(train_segments), 'test_segments': sorted(test_segments)}, indent=2) + '\n')
    return {'training_segments': len(train_segments), 'training_frames_1hz': len(train_ids),
            'test_segments': len(test_segments), 'test_frames': len(test_ids)}


def run_finetuned_monocon(view: Path, output: Path, test_rows: list[dict],
                          checkpoint: Path | None = None,
                          seed: int = 2026) -> dict[tuple[str, str], dict]:
    train_output = output / 'training'
    if checkpoint is None:
        checkpoints = sorted((train_output / 'checkpoints').glob('epoch_*_waymo_finetune.pth'))
        summary_path = train_output / 'training_summary.json'
        complete = False
        if checkpoints and summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            complete = len(summary.get('epochs', [])) == 3
        if not complete:
            env = os.environ.copy()
            env.update({'WAYMO_MONOCON_DATA_ROOT': str(view),
                        'MONOCON_TRAIN_OUTPUT': str(train_output),
                        'MONOCON_USE_PREPARED_IMAGESETS': '1',
                        'MONOCON_SEED': str(seed)})
            subprocess.run([sys.executable, str(Path(__file__).with_name('train_monocon_waymo.py'))],
                           check=True, env=env)
            checkpoints = sorted((train_output / 'checkpoints').glob('epoch_*_waymo_finetune.pth'))
        if not checkpoints:
            raise FileNotFoundError(f'No fine-tuned MonoCon checkpoint in {train_output}')
        checkpoint = checkpoints[-1]
    checkpoint_digest = __import__('hashlib').sha256(checkpoint.read_bytes()).hexdigest()
    predictions_output = output / f'test_predictions_{checkpoint_digest[:12]}'
    prediction_path = predictions_output / 'predictions.pkl'
    expected_count = len(test_rows)
    run_path = predictions_output / 'run.json'
    expected_segments = sorted({row['segment'] for row in test_rows})
    run_metadata = json.loads(run_path.read_text()) if run_path.is_file() else {}
    if not prediction_path.is_file() or run_metadata.get('frames') != expected_count or \
            run_metadata.get('segment_ids') != expected_segments or \
            run_metadata.get('checkpoint_sha256') != checkpoint_digest:
        env = os.environ.copy()
        env.update({'WAYMO_MONOCON_DATA_ROOT': str(view),
                    'MONOCON_CHECKPOINT': str(checkpoint),
                    'MONOCON_OUTPUT': str(predictions_output),
                    'MONOCON_EVAL_SPLIT': 'val', 'MONOCON_TEST_THRESHOLD': '0.0'})
        subprocess.run([sys.executable, str(Path(__file__).with_name('run_monocon_waymo_eval.py'))],
                       check=True, env=env)
    with prediction_path.open('rb') as stream:
        predictions = pickle.load(stream)['img_bbox']
    if len(predictions) != expected_count:
        raise RuntimeError(f'Fine-tuned MonoCon returned {len(predictions)} frames; expected {expected_count}')
    return {(row['segment'], row['sample_id']): frame
            for row, frame in zip(test_rows, predictions)}


def fit_finetuned_monocon(train_segments: set[str], tune_segments: set[str],
                          rows: list[dict], output: Path, seed: int) -> Path:
    view = output / 'view'
    build_monocon_view(view, rows, train_segments, tune_segments)
    train_output = output / 'training'
    summary_path = train_output / 'training_summary.json'
    checkpoints = sorted((train_output / 'checkpoints').glob('epoch_*_waymo_finetune.pth'))
    expected_training = sorted(train_segments)
    try:
        summary = json.loads(summary_path.read_text())
        manifest = json.loads((view / 'fold_segments.json').read_text())
    except (OSError, ValueError):
        summary, manifest = {}, {}
    if (summary.get('seed') != seed or len(summary.get('epochs', [])) != 3 or
            manifest.get('training_segments') != expected_training or
            manifest.get('test_segments') != sorted(tune_segments) or not checkpoints):
        env = os.environ.copy()
        env.update({'WAYMO_MONOCON_DATA_ROOT': str(view),
                    'MONOCON_TRAIN_OUTPUT': str(train_output),
                    'MONOCON_TRAIN_CONFIG': str(Path(__file__).with_name(
                        'monocon_waymo_train_config.yaml')),
                    'MONOCON_USE_PREPARED_IMAGESETS': '1', 'MONOCON_SEED': str(seed)})
        subprocess.run([sys.executable, str(Path(__file__).with_name('train_monocon_waymo.py'))],
                       check=True, env=env)
        checkpoints = sorted((train_output / 'checkpoints').glob('epoch_*_waymo_finetune.pth'))
    if not checkpoints or not summary_path.is_file():
        raise FileNotFoundError(f'Incomplete inner MonoCon fit in {train_output}')
    return checkpoints[-1]


def select_monocon_threshold(checkpoint: Path, view: Path, tune_rows: list[dict],
                             tune_segments: set[str], gt: dict, transforms: dict,
                             output: Path) -> tuple[float, float]:
    best_threshold, best_score = None, -np.inf
    thresholds = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9)
    threshold_output = output / 'all_candidates'
    if not (threshold_output / 'predictions.pkl').is_file():
        env = os.environ.copy()
        env.update({'WAYMO_MONOCON_DATA_ROOT': str(view), 'MONOCON_CHECKPOINT': str(checkpoint),
                    'MONOCON_OUTPUT': str(threshold_output), 'MONOCON_EVAL_SPLIT': 'val',
                    'MONOCON_TEST_THRESHOLD': '0.0'})
        subprocess.run([sys.executable, str(Path(__file__).with_name('run_monocon_waymo_eval.py'))],
                       check=True, env=env)
    metadata = json.loads((threshold_output / 'run.json').read_text())
    expected_keys = [(row['segment'], row['sample_id']) for row in tune_rows]
    if (metadata.get('frames') != len(tune_rows) or
            metadata.get('segment_ids') != sorted(tune_segments) or
            metadata.get('checkpoint_sha256') != file_sha256(checkpoint)):
        raise RuntimeError('Inner MonoCon threshold predictions have invalid provenance')
    predictions = fold_prediction_rows(threshold_output / 'predictions.pkl', tune_rows)
    if set(predictions) != set(expected_keys):
        raise RuntimeError('Inner MonoCon predictions do not match tune frames')
    best_threshold, best_score = None, -np.inf
    for threshold in thresholds:
        threshold_predictions = {}
        for key, frame in predictions.items():
            keep = np.asarray(frame['score']) >= threshold
            threshold_predictions[key] = {name: np.asarray(value)[keep]
                for name, value in frame.items() if name in
                ('name', 'bbox', 'dimensions', 'location', 'rotation_y', 'score')}
        records = segment_records(threshold_predictions, tune_rows, gt, transforms)
        score = float(np.mean([pooled(records[bounds], sorted(tune_segments))[metric] or 0.
            for bounds in RANGES for metric in ('ap3d_iou25', 'ap3d_iou50', 'ap3d_iou70')]))
        if score > best_score:
            best_score, best_threshold = score, threshold
    return float(best_threshold), float(best_score)


def prediction_rows(path: Path, split: str, rows: list[dict]) -> dict[tuple[str, str], dict]:
    with path.open('rb') as stream:
        payload = pickle.load(stream)
    frames = payload.get('img_bbox', payload.get('img_bbox2d'))
    if frames is None:
        raise ValueError(f'{path} has no per-frame predictions')
    selected = [row for row in rows if row['split'] == split]
    image_ids = (KITTI / f"ImageSets/{'train' if split == 'training' else 'val'}.txt").read_text().splitlines()
    if len(frames) != len(image_ids) or len(selected) != len(image_ids):
        raise ValueError(f'{path}: cache={len(frames)}, IDs={len(image_ids)}, manifest={len(selected)}')
    if [row['sample_id'] for row in selected] != image_ids:
        raise ValueError(f'{path}: prediction frame order does not match the manifest')
    return {(row['segment'], row['sample_id']): frame for row, frame in zip(selected, frames)}


def fold_prediction_rows(path: Path, rows: list[dict]) -> dict[tuple[str, str], dict]:
    with path.open('rb') as stream:
        frames = pickle.load(stream)['img_bbox']
    if len(frames) != len(rows):
        raise ValueError(f'{path}: cached {len(frames)} frames, expected {len(rows)}')
    return {(row['segment'], row['sample_id']): frame for row, frame in zip(rows, frames)}


def load_gt_and_transforms(rows: list[dict]):
    gt, transforms = {}, {}
    transform_by_segment = {}
    intrinsics_by_segment = {}
    for row in rows:
        key = (row['segment'], row['sample_id'])
        if row['segment'] not in transform_by_segment:
            calibration = pd.read_parquet(ROOT / f"camera_calibration/{row['split']}/{row['segment']}.parquet",
                columns=['key.camera_name', '[CameraCalibrationComponent].extrinsic.transform',
                         '[CameraCalibrationComponent].intrinsic.f_u',
                         '[CameraCalibrationComponent].intrinsic.f_v',
                         '[CameraCalibrationComponent].intrinsic.c_u',
                         '[CameraCalibrationComponent].intrinsic.c_v'])
            camera_to_vehicle = np.asarray(calibration.loc[
                calibration['key.camera_name'] == 1,
                '[CameraCalibrationComponent].extrinsic.transform'].iloc[0], dtype=float).reshape(4, 4)
            transform_by_segment[row['segment']] = camera_to_vehicle @ np.linalg.inv(AXIS)
            camera_row = calibration.loc[calibration['key.camera_name'] == 1].iloc[0]
            intrinsics_by_segment[row['segment']] = {
                'fx': float(camera_row['[CameraCalibrationComponent].intrinsic.f_u']),
                'fy': float(camera_row['[CameraCalibrationComponent].intrinsic.f_v']),
                'cx': float(camera_row['[CameraCalibrationComponent].intrinsic.c_u']),
                'cy': float(camera_row['[CameraCalibrationComponent].intrinsic.c_v']),
            }
        transforms[key] = transform_by_segment[row['segment']]
        label_path = KITTI / f"{row['split']}/label_2/{row['sample_id']}.txt"
        boxes = []
        for line in label_path.read_text().splitlines():
            values = line.split()
            if values[0] != 'Car':
                continue
            dims = np.asarray(list(map(float, values[8:11])))
            location = np.asarray(list(map(float, values[11:14])))
            if not np.all(dims > 0):
                continue
            vehicle_x = float((transforms[key] @ np.append(location, 1.))[0])
            boxes.append({'name': 'Car', 'dimensions': dims.tolist(), 'location': location.tolist(),
                          'rotation_y': float(values[14]), 'vehicle_x': vehicle_x})
        gt[key] = boxes
    return gt, transforms, intrinsics_by_segment


def segment_records(predictions: dict, selected_rows: list[dict], gt: dict,
                    transforms: dict) -> dict:
    records = {bounds: defaultdict(lambda: {'scores': [], 'tp25': [], 'fp25': [],
                                            'tp50': [], 'fp50': [], 'tp70': [], 'fp70': [],
                                            'gt': 0})
               for bounds in RANGES}
    for row in selected_rows:
        key, segment = (row['segment'], row['sample_id']), row['segment']
        true = gt[key]
        predicted = predictions.get(key, empty_frame())
        for bounds in RANGES:
            low, high = bounds
            gt_boxes = [box for box in true if low < box['vehicle_x'] <= high]
            pred_boxes = []
            for index, name in enumerate(predicted['name']):
                if str(name) != 'Car':
                    continue
                location = np.asarray(predicted['location'][index], dtype=float)
                vehicle_x = float((transforms[key] @ np.append(location, 1.))[0])
                if low < vehicle_x <= high:
                    pred_boxes.append({'name': 'Car',
                        'dimensions': np.asarray(predicted['dimensions'][index]).astype(float).tolist(),
                        'location': location.tolist(),
                        'rotation_y': float(predicted['rotation_y'][index]),
                        'score': float(predicted['score'][index])})
            pred_boxes.sort(key=lambda box: box['score'], reverse=True)
            matched = {0.25: set(), 0.5: set(), 0.7: set()}
            entry = records[bounds][segment]
            entry['gt'] += len(gt_boxes)
            for prediction in pred_boxes:
                candidates = [(iou3d(prediction, truth_box), index)
                              for index, truth_box in enumerate(gt_boxes)]
                entry['scores'].append(prediction['score'])
                for threshold, suffix in ((.25, '25'), (.5, '50'), (.7, '70')):
                    eligible = [candidate for candidate in candidates
                                if candidate[1] not in matched[threshold]]
                    overlap, index = max(eligible, default=(0., -1))
                    is_true_positive = overlap >= threshold
                    if is_true_positive:
                        matched[threshold].add(index)
                    entry[f'tp{suffix}'].append(int(is_true_positive))
                    entry[f'fp{suffix}'].append(int(not is_true_positive))
    return records


def pooled(records: dict, segments: list[str], sample: np.ndarray | None = None) -> dict:
    chosen = segments if sample is None else [segments[index] for index in sample]
    scores, tp25, fp25, tp50, fp50, tp70, fp70, gt_count = [], [], [], [], [], [], [], 0
    for segment in chosen:
        entry = records[segment]
        scores.extend(entry['scores'])
        tp25.extend(entry['tp25']); fp25.extend(entry['fp25'])
        tp50.extend(entry['tp50']); fp50.extend(entry['fp50'])
        tp70.extend(entry['tp70']); fp70.extend(entry['fp70'])
        gt_count += entry['gt']
    order = np.argsort(-np.asarray(scores), kind='mergesort') if scores else np.array([], dtype=int)
    arrays = {name: np.asarray(values, dtype=np.int8)[order] for name, values in
              (('tp25', tp25), ('fp25', fp25), ('tp50', tp50), ('fp50', fp50),
               ('tp70', tp70), ('fp70', fp70))}
    return {'gt': int(gt_count), 'predictions': len(scores),
            'ap3d_iou25': average_precision(arrays['tp25'], arrays['fp25'], gt_count),
            'recall_iou25': float(arrays['tp25'].sum() / gt_count) if gt_count else None,
            'ap3d_iou50': average_precision(arrays['tp50'], arrays['fp50'], gt_count),
            'recall_iou50': float(arrays['tp50'].sum() / gt_count) if gt_count else None,
            'ap3d_iou70': average_precision(arrays['tp70'], arrays['fp70'], gt_count),
            'recall_iou70': float(arrays['tp70'].sum() / gt_count) if gt_count else None}


def cross_validated_pooled(records: dict, fold_segments: dict[int, list[str]],
                           samples_by_fold: dict[int, np.ndarray] | None = None) -> dict:
    per_fold = [pooled(records, segments,
        None if samples_by_fold is None else samples_by_fold[fold])
        for fold, segments in fold_segments.items()]
    result = {'gt': sum(item['gt'] for item in per_fold),
              'predictions': sum(item['predictions'] for item in per_fold)}
    for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                   'ap3d_iou70', 'recall_iou70'):
        values = [item[metric] for item in per_fold if item[metric] is not None]
        result[metric] = float(np.mean(values)) if values else None
    result['aggregation'] = 'unweighted mean of fold-specific AP/recall'
    return result


def pooled_oof(records: dict, fold_segments: dict[int, list[str]],
               samples_by_fold: dict[int, np.ndarray] | None = None) -> dict:
    return cross_validated_pooled(records, fold_segments, samples_by_fold)


def fit_fold(train_segments: set[str], candidates: pd.DataFrame, matched: pd.DataFrame,
             features: list[str] = MODEL_FEATURES):
    train_candidates = candidates[candidates.segment.isin(train_segments)].reset_index(drop=True)
    train_matches = matched[matched.segment.isin(train_segments)].copy().reset_index(drop=True)
    if train_candidates.empty or train_matches.empty:
        raise RuntimeError('Empty fold training data')
    if train_candidates.near_label.nunique() < 2 or train_candidates.close_label.nunique() < 2:
        raise RuntimeError('Fold lacks positive or negative range labels')
    vehicle_x = train_matches.forward_x.to_numpy()
    close = train_matches.loc[(vehicle_x > 0) & (vehicle_x <= 5)].reset_index(drop=True)
    mid = train_matches.loc[(vehicle_x > 5) & (vehicle_x <= 10)].reset_index(drop=True)
    if close.empty or mid.empty:
        raise RuntimeError(f'Insufficient close/mid matches: {len(close)}/{len(mid)}')
    models = {'close': fit_state_models(close, features), 'mid': fit_state_models(mid, features)}
    near = fit_fold_classifier(train_candidates, 'near_label', features)
    close_classifier = fit_fold_classifier(train_candidates, 'close_label', features)
    return models, near, close_classifier


def fit_state_models(training: pd.DataFrame, features: list[str] = MODEL_FEATURES):
    locations = np.stack(training.target_location.to_numpy())
    dimensions = np.stack(training.target_dimensions.to_numpy())
    yaw = training.target_yaw.to_numpy()
    depths = locations[:, 2]
    pixels_u = training.center_x.to_numpy() * training.image_width.to_numpy()
    pixels_bottom = training.center_y.to_numpy() * training.image_height.to_numpy() + training.bbox_height.to_numpy() / 2
    base_x = (pixels_u - training.cx.to_numpy()) * depths / training.fx.to_numpy()
    base_y = (pixels_bottom - training.cy.to_numpy()) * depths / training.fy.to_numpy()
    targets = {
        'log_depth': np.log(depths), 'delta_x': locations[:, 0] - base_x,
        'delta_y': locations[:, 1] - base_y, 'log_height': np.log(dimensions[:, 0]),
        'log_width': np.log(dimensions[:, 1]), 'log_length': np.log(dimensions[:, 2]),
        'sin_yaw': np.sin(yaw), 'cos_yaw': np.cos(yaw),
    }
    result = {}
    for name, target in targets.items():
        model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31,
            l2_regularization=2., random_state=2026)
        model.fit(training[features], target)
        result[name] = model
    return result


def fit_fold_classifier(training: pd.DataFrame, target: str,
                        features: list[str] = MODEL_FEATURES):
    model = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=31,
        l2_regularization=2., random_state=2026)
    model.fit(training[features], training[target].to_numpy())
    return model


def fit_static_depth(train_segments: set[str], matched: pd.DataFrame):
    data = matched[matched.segment.isin(train_segments)]
    if data.empty:
        raise RuntimeError('No matched proposals to fit the static depth baseline')
    model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31,
        l2_regularization=2., random_state=2026)
    model.fit(data[STATIC_DEPTH_FEATURES], np.log(data.camera_depth.to_numpy()))
    dimensions = np.median(np.stack(data.target_dimensions.to_numpy()), axis=0)
    return model, dimensions


def generate_static_depth(candidates: pd.DataFrame, rows: list[dict], segment_set: set[str],
                          model, dimensions: np.ndarray) -> dict:
    selected_rows = [row for row in rows if row['segment'] in segment_set]
    output = {(row['segment'], row['sample_id']): empty_frame() for row in selected_rows}
    subset = candidates[candidates.segment.isin(segment_set)].copy().reset_index(drop=True)
    if subset.empty:
        return output
    depth = np.exp(model.predict(subset[STATIC_DEPTH_FEATURES]))
    p2_by_segment = {}
    for row in selected_rows:
        if row['segment'] not in p2_by_segment:
            calib = (KITTI / f"{row['split']}/calib/{row['sample_id']}.txt").read_text().splitlines()
            p2_by_segment[row['segment']] = np.asarray([float(v) for line in calib if line.startswith('P2:')
                for v in line.split()[1:]]).reshape(3, 4)
    for index, row in subset.iterrows():
        key = (row.segment, str(row.sample_id).zfill(6))
        bbox = np.array([row.center_x * row.image_width - row.bbox_width / 2,
                         row.center_y * row.image_height - row.bbox_height / 2,
                         row.center_x * row.image_width + row.bbox_width / 2,
                         row.center_y * row.image_height + row.bbox_height / 2])
        p2 = p2_by_segment[key[0]]
        center_u, bottom_v = (bbox[0] + bbox[2]) / 2, bbox[3]
        location = [(center_u - p2[0, 2]) * depth[index] / p2[0, 0],
                    (bottom_v - p2[1, 2]) * depth[index] / p2[1, 1], depth[index]]
        frame = output[key]
        frame['name'] = np.append(frame['name'], 'Car')
        frame['bbox'] = np.concatenate((frame['bbox'], bbox[None].astype(np.float32)))
        frame['dimensions'] = np.concatenate((frame['dimensions'], dimensions[None].astype(np.float32)))
        frame['location'] = np.concatenate((frame['location'], np.asarray(location, np.float32)[None]))
        frame['rotation_y'] = np.append(frame['rotation_y'], 0.)
        frame['score'] = np.append(frame['score'], float(row.score))
    return output


def prepare_generator(candidates: pd.DataFrame, rows: list[dict], segment_set: set[str],
                      models: dict, near_model, close_model,
                      features: list[str] = MODEL_FEATURES) -> dict:
    selected_rows = [row for row in rows if row['segment'] in segment_set]
    subset = candidates[candidates.segment.isin(segment_set)].copy().reset_index(drop=True)
    if subset.empty:
        return {'rows': selected_rows, 'subset': subset, 'groups': {}, 'boxes': np.empty((0, 4)),
                'near_probability': np.array([]), 'close_probability': np.array([]), 'states': {}}
    near_probability = near_model.predict_proba(subset[features])[:, 1]
    close_probability = close_model.predict_proba(subset[features])[:, 1]
    columns = ('log_depth', 'delta_x', 'delta_y', 'log_height', 'log_width',
               'log_length', 'sin_yaw', 'cos_yaw')
    p2_by_segment = {}
    for row in selected_rows:
        segment = row['segment']
        if segment not in p2_by_segment:
            calib = (KITTI / f"{row['split']}/calib/{row['sample_id']}.txt").read_text().splitlines()
            p2_by_segment[segment] = np.asarray([float(v) for line in calib if line.startswith('P2:')
                                                 for v in line.split()[1:]]).reshape(3, 4)
    p2 = np.stack([p2_by_segment[segment] for segment in subset.segment])
    boxes = np.column_stack((
        subset.center_x.to_numpy() * subset.image_width.to_numpy() - subset.bbox_width.to_numpy() / 2,
        subset.center_y.to_numpy() * subset.image_height.to_numpy() - subset.bbox_height.to_numpy() / 2,
        subset.center_x.to_numpy() * subset.image_width.to_numpy() + subset.bbox_width.to_numpy() / 2,
        subset.center_y.to_numpy() * subset.image_height.to_numpy() + subset.bbox_height.to_numpy() / 2))
    center_u, bottom_v = (boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]
    states = {}
    for head, model_set in models.items():
        matrix = np.column_stack([model_set[name].predict(subset[features]) for name in columns])
        depth = np.exp(matrix[:, 0])
        states[head] = {
            'location': np.column_stack((
                (center_u - p2[:, 0, 2]) * depth / p2[:, 0, 0] + matrix[:, 1],
                (bottom_v - p2[:, 1, 2]) * depth / p2[:, 1, 1] + matrix[:, 2], depth)),
            'dimensions': np.exp(matrix[:, 3:6]),
            'yaw': np.arctan2(matrix[:, 6], matrix[:, 7]),
        }
    groups = defaultdict(list)
    for index, row in enumerate(subset.itertuples()):
        groups[(row.segment, str(row.sample_id).zfill(6))].append(index)
    return {'rows': selected_rows, 'subset': subset, 'groups': groups, 'boxes': boxes,
            'near_probability': near_probability, 'close_probability': close_probability,
            'states': states}


def generate_prepared(prepared: dict, near_threshold: float, close_threshold: float,
                      include_empty: bool = False) -> dict:
    selected_rows = prepared['rows']
    output = ({(row['segment'], row['sample_id']): empty_frame() for row in selected_rows}
              if include_empty else {})
    if not len(prepared['subset']):
        return output
    near_probability = prepared['near_probability']
    close_probability = prepared['close_probability']
    close_mask = close_probability >= close_threshold
    selected = (near_probability >= near_threshold) | close_mask
    scores = prepared['subset'].score.to_numpy() * np.where(close_mask, close_probability,
        near_probability * (1. - close_probability))
    for key, frame_indices in prepared['groups'].items():
        indices = np.asarray(frame_indices, dtype=int)
        indices = indices[selected[indices]]
        if not len(indices):
            continue
        use_close = close_mask[indices]
        location = np.where(use_close[:, None], prepared['states']['close']['location'][indices],
                            prepared['states']['mid']['location'][indices])
        dimensions = np.where(use_close[:, None], prepared['states']['close']['dimensions'][indices],
                              prepared['states']['mid']['dimensions'][indices])
        yaw = np.where(use_close, prepared['states']['close']['yaw'][indices],
                       prepared['states']['mid']['yaw'][indices])
        output[key] = {'name': np.full(len(indices), 'Car'),
            'bbox': prepared['boxes'][indices].astype(np.float32),
            'dimensions': dimensions.astype(np.float32),
            'location': location.astype(np.float32),
            'rotation_y': yaw.astype(np.float32), 'score': scores[indices].astype(np.float32)}
    return output


def generate(candidates: pd.DataFrame, rows: list[dict], segment_set: set[str],
             models: dict, near_model, close_model, near_threshold: float,
             close_threshold: float, features: list[str] = MODEL_FEATURES) -> dict:
    prepared = prepare_generator(candidates, rows, segment_set, models, near_model, close_model,
                                 features)
    return generate_prepared(prepared, near_threshold, close_threshold, include_empty=True)


def load_tables(intrinsics_by_segment: dict):
    candidates = pd.concat([pd.read_csv(MATCHED / 'train_candidates.csv'),
                            pd.read_csv(MATCHED / 'validation_candidates.csv')], ignore_index=True)
    matched = pd.concat([pd.read_csv(MATCHED / 'train_matched.csv'),
                         pd.read_csv(MATCHED / 'validation_matched.csv')], ignore_index=True)
    for table in (candidates, matched):
        table['sample_id'] = table.sample_id.astype(str).str.zfill(6)
        for name in ('fx', 'fy', 'cx', 'cy'):
            table[name] = table.segment.map(lambda segment: intrinsics_by_segment[segment][name])
    candidates = add_causal_features(candidates.reset_index(drop=True))
    temporal = candidates[['segment', 'sample_id', 'detection_index'] + MOTION]
    matched = matched.merge(temporal, on=['segment', 'sample_id', 'detection_index'],
                            how='left', validate='one_to_one')
    if matched[MOTION].isna().any().any():
        raise RuntimeError('Matched proposals are missing causal tracking features')
    matched['target_location'] = list(np.column_stack((matched.target_location_x,
        matched.target_location_y, matched.target_location_z)))
    matched['target_dimensions'] = list(np.column_stack((matched.target_height,
        matched.target_width, matched.target_length)))
    return candidates, matched


def final_artifacts_valid(output: Path, signature: str) -> bool:
    try:
        metadata = json.loads((output / 'final_training.json').read_text())
        oof_report = json.loads((output / 'oof_metrics.json').read_text())
        fold_digest = hashlib.sha256(FOLDS.read_bytes()).hexdigest()
        frame_digest = file_sha256(KITTI / 'frame_manifest.jsonl')
        segment_digest = file_sha256(ROOT / 'segments.csv')
        if (metadata.get('experiment_signature') != signature or
                metadata.get('fold_manifest_sha256') != fold_digest or
                metadata.get('frame_manifest_sha256') != frame_digest or
                metadata.get('segment_manifest_sha256') != segment_digest or
                metadata.get('training_segments') != 500 or
                metadata.get('independent_test_metrics_on_these_500_segments') is not None or
                oof_report.get('experiment_signature') != signature or
                oof_report.get('fold_manifest_sha256') != fold_digest or
                oof_report.get('frame_manifest_sha256') != frame_digest or
                oof_report.get('segment_manifest_sha256') != segment_digest or
                oof_report.get('outer_oof_segments') != 500):
            return False
        if not (output / 'summary_table.csv').is_file() or not (output / 'paired_comparisons.csv').is_file():
            return False
        generator_path = Path(metadata['generator'])
        generator = pickle.loads(generator_path.read_bytes())
        if (generator.get('experiment_signature') != signature or
                generator.get('fold_manifest_sha256') != fold_digest or
                generator.get('frame_manifest_sha256') != frame_digest or
                generator.get('segment_manifest_sha256') != segment_digest or
                generator.get('training_segments') != 500):
            return False
        gru_path = Path(metadata['gru_checkpoint'])
        gru = torch.load(gru_path, map_location='cpu', weights_only=False)
        if (gru.get('seed') != 7305 or not gru.get('training_windows') or
                len(gru.get('training_segments', [])) != 500):
            return False
        monocon_path = Path(metadata['finetuned_monocon_checkpoint'])
        summary_path = monocon_path.parent.parent / 'training_summary.json'
        summary = json.loads(summary_path.read_text())
        return (monocon_path.is_file() and summary.get('seed') == 20265 and
                len(summary.get('epochs', [])) == 3)
    except (OSError, EOFError, ValueError, KeyError, TypeError,
            pickle.PickleError, RuntimeError):
        return False


def train_final_models(output: Path, signature: str, fold_table: pd.DataFrame,
                       rows: list[dict], tracks: list[dict], candidates: pd.DataFrame,
                       matched: pd.DataFrame, fold_thresholds: list[dict]) -> None:
    final_models, final_near, final_close = fit_fold(set(fold_table.segment), candidates, matched)
    final_gru_training = train_fold_model(tracks, output / 'final_camera_repair_gru_500.pt',
                                         seed=7305)
    final_gru_path = output / 'final_camera_repair_gru_500.pt'
    final_gru_checkpoint = torch.load(final_gru_path, map_location='cpu', weights_only=False)
    final_gru_checkpoint['training_segments'] = sorted(set(fold_table.segment))
    final_gru_checkpoint['training_segment_count'] = len(set(fold_table.segment))
    torch.save(final_gru_checkpoint, final_gru_path)
    final_view = output / 'final_monocon_view'
    final_view_counts = build_monocon_view(final_view, rows, set(fold_table.segment), set())
    final_env = os.environ.copy()
    final_env.update({'WAYMO_MONOCON_DATA_ROOT': str(final_view),
                      'MONOCON_TRAIN_OUTPUT': str(output / 'final_monocon_finetuned_500'),
                      'MONOCON_TRAIN_CONFIG': str(Path(__file__).with_name(
                          'monocon_waymo_train_config.yaml')),
                      'MONOCON_USE_PREPARED_IMAGESETS': '1', 'MONOCON_SEED': '20265'})
    subprocess.run([sys.executable, str(Path(__file__).with_name('train_monocon_waymo.py'))],
                   check=True, env=final_env)
    final_checkpoints = sorted((output / 'final_monocon_finetuned_500/checkpoints')
                               .glob('epoch_*_waymo_finetune.pth'))
    if not final_checkpoints:
        raise FileNotFoundError('Final all-500 MonoCon checkpoint was not produced')
    fold_digest = hashlib.sha256(FOLDS.read_bytes()).hexdigest()
    frame_digest = file_sha256(KITTI / 'frame_manifest.jsonl')
    segment_digest = file_sha256(ROOT / 'segments.csv')
    with (output / 'final_generator_500_segments.pkl').open('wb') as stream:
        pickle.dump({'experiment_signature': signature, 'fold_manifest_sha256': fold_digest,
                     'frame_manifest_sha256': frame_digest,
                     'segment_manifest_sha256': segment_digest,
                     'models': final_models, 'near_classifier': final_near,
                     'close_classifier': final_close,
                     'features': MODEL_FEATURES,
                     'coordinates': 'per-segment FRONT camera coordinates with P2 intrinsics',
                     'near_threshold': float(np.median([r['near_threshold'] for r in fold_thresholds])),
                     'close_threshold': float(np.median([r['close_threshold'] for r in fold_thresholds])),
                     'training_segments': len(fold_table),
                     'final_gru_training': final_gru_training,
                     'final_monocon_view': final_view_counts,
                     'final_monocon_checkpoint_dir': str(output / 'final_monocon_finetuned_500')},
                    stream, protocol=pickle.HIGHEST_PROTOCOL)
    (output / 'final_training.json').write_text(json.dumps({
        'experiment_signature': signature,
        'fold_manifest_sha256': fold_digest,
        'frame_manifest_sha256': frame_digest,
        'segment_manifest_sha256': segment_digest,
        'training_segments': 500,
        'generator': str(output / 'final_generator_500_segments.pkl'),
        'gru_checkpoint': str(output / 'final_camera_repair_gru_500.pt'),
        'finetuned_monocon_checkpoint': str(final_checkpoints[-1]),
        'independent_test_metrics_on_these_500_segments': None,
        'note': 'Final models were trained on all 500; performance claims use only five-fold outer out-of-fold predictions.'
    }, indent=2) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--bootstrap-iterations', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--fold-only', type=int, choices=range(5),
                        help='run one isolated outer fold; aggregate after all five workers finish')
    parser.add_argument('--output', type=Path, default=RESULTS / 'nested_cv_5fold')
    args = parser.parse_args()
    if args.bootstrap_iterations <= 0:
        parser.error('--bootstrap-iterations must be positive')
    run_signature = os.environ.get('WAYMO_EXPERIMENT_SIGNATURE', experiment_signature())
    if len(run_signature) != 64 or any(character not in '0123456789abcdef'
                                      for character in run_signature):
        raise RuntimeError('WAYMO_EXPERIMENT_SIGNATURE must be a lowercase SHA256 digest')
    fold_table = pd.read_csv(FOLDS)
    fold_manifest_digest = hashlib.sha256(FOLDS.read_bytes()).hexdigest()
    if len(fold_table) != 500 or fold_table.segment.nunique() != 500:
        raise RuntimeError('Fixed five-fold manifest is missing or invalid')
    rows = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()]
    if {row['segment'] for row in rows} != set(fold_table.segment):
        raise RuntimeError('Fold and frame manifests do not contain the same segments')
    gt, transforms, intrinsics_by_segment = load_gt_and_transforms(rows)
    candidates, matched = load_tables(intrinsics_by_segment)
    track_cache = ROOT / 'research/trajectory_repair_camera_cv/car_tracks.pkl'
    if not track_cache.is_file():
        raise FileNotFoundError(f'Run cache_waymo_cv_tracks.py first: {track_cache}')
    tracks = pickle.loads(track_cache.read_bytes())
    track_segments = {track['segment'] for track in tracks}
    if not track_segments.issubset(set(fold_table.segment)):
        raise RuntimeError('Camera trajectory cache contains segments outside the fixed fold manifest')
    cache_paths = {
        'MonoCon': (RESULTS / 'monocon_zero_shot_train/predictions.pkl',
                    RESULTS / 'monocon_zero_shot_val_verified/predictions.pkl'),
        'MonoDGP': (RESULTS / 'monodgp_zero_shot_train/predictions.pkl',
                    RESULTS / 'monodgp_zero_shot/predictions.pkl'),
        'MonoDETR': (RESULTS / 'monodetr_zero_shot_aspect_train/predictions.pkl',
                     RESULTS / 'monodetr_zero_shot_aspect/predictions.pkl'),
    }
    baselines = {}
    baseline_cache_provenance = {}
    checkpoint_hashes = {}
    for name, paths in cache_paths.items():
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError(f'{name} full 500-segment prediction cache is incomplete: {paths}')
        baselines[name] = {}
        baseline_cache_provenance[name] = {}
        for split, path in zip(('training', 'validation'), paths):
            baselines[name].update(prediction_rows(path, split, rows))
            run_path = path.parent / 'run.json'
            if not run_path.is_file():
                raise FileNotFoundError(f'{name} {split} run metadata is missing: {run_path}')
            run_metadata = json.loads(run_path.read_text())
            expected_split_frames = sum(row['split'] == split for row in rows)
            if run_metadata.get('frames') != expected_split_frames:
                raise RuntimeError(f'{name} {split} cache metadata frame count is incorrect')
            if Path(run_metadata.get('data_root', '')).resolve() != KITTI.resolve():
                raise RuntimeError(f'{name} {split} cache was produced from a different data root')
            checkpoint_value = run_metadata.get('checkpoint')
            if checkpoint_value:
                checkpoint_path = Path(checkpoint_value)
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(f'{name} {split} checkpoint is missing: {checkpoint_path}')
                checkpoint_key = str(checkpoint_path.resolve())
                if checkpoint_key not in checkpoint_hashes:
                    checkpoint_hashes[checkpoint_key] = file_sha256(checkpoint_path)
                observed_hash = checkpoint_hashes[checkpoint_key]
                recorded_hash = run_metadata.get('checkpoint_sha256')
                if recorded_hash and recorded_hash != observed_hash:
                    raise RuntimeError(f'{name} {split} checkpoint hash mismatch')
                run_metadata['checkpoint_sha256_verified'] = observed_hash
            baseline_cache_provenance[name][split] = run_metadata or None
        print(f'loaded {name}: {len(baselines[name])} frames', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    systems_oof = {name: {} for name in (*baselines, 'MonoCon fine-tuned',
        '2D-only depth regression', '2D-to-3D (no temporal features)', '2D-to-3D',
        '2D-to-3D+linear interpolation', '2D-to-3D+GRU offline repair')}
    fold_thresholds = []
    thresholds = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9)
    fold_indices = [args.fold_only] if args.fold_only is not None else range(5)
    for fold in fold_indices:
        heldout = set(fold_table.loc[fold_table.fold == fold, 'segment'])
        outer_train = fold_table[fold_table.fold != fold]
        train_segments, tune_segments = set(), set()
        for source_split in ('training', 'validation'):
            part = outer_train[outer_train.split == source_split].sort_values('segment')
            ordered = np.random.default_rng(args.seed + fold).permutation(part.segment.to_numpy())
            tune_segments.update(ordered[:len(ordered) // 4])
            train_segments.update(ordered[len(ordered) // 4:])
        outer_train_segments = set(outer_train.segment)
        if train_segments & tune_segments or train_segments & heldout or tune_segments & heldout:
            raise RuntimeError(f'Fold {fold}: segment leakage across inner/outer partitions')
        if (train_segments | tune_segments) != outer_train_segments:
            raise RuntimeError(f'Fold {fold}: inner partitions do not cover all outer-training segments')
        if len(train_segments) != 300 or len(tune_segments) != 100 or len(heldout) != 100:
            raise RuntimeError(f'Fold {fold}: expected 300/100/100, got '
                               f'{len(train_segments)}/{len(tune_segments)}/{len(heldout)}')
        fold_dir = args.output / f'fold_{fold}'
        inner_dir = fold_dir / 'inner_monocon'
        inner_view = inner_dir / 'view'
        inner_output = inner_dir
        inner_tune_output = inner_dir / 'threshold_predictions'
        test_rows = [row for row in rows if row['segment'] in heldout]
        frame_keys = [(row['segment'], row['sample_id']) for row in test_rows]
        expected_frame_keys = [[segment, sample_id] for segment, sample_id in frame_keys]
        provenance = hashlib.sha256('\n'.join(sorted(outer_train.segment)).encode()).hexdigest()[:10]
        finetuned_dir = fold_dir / f'monocon_finetuned_{provenance}_{run_signature[:10]}'
        metrics_path = fold_dir / 'metrics.json'
        cached_paths = {
            '2D-to-3D': fold_dir / 'generator_predictions.pkl',
            '2D-to-3D (no temporal features)': fold_dir / 'no_temporal_predictions.pkl',
            '2D-only depth regression': fold_dir / 'static_depth_predictions.pkl',
            '2D-to-3D+linear interpolation': fold_dir / 'generator_linear_predictions.pkl',
            '2D-to-3D+GRU offline repair': fold_dir / 'generator_gru_predictions.pkl'}
        required_fold_files = [fold_dir / 'fitted_generators.pkl', *cached_paths.values()]
        expected_systems = set(systems_oof)
        try:
            cached_metrics = json.loads(metrics_path.read_text())
        except (OSError, ValueError):
            cached_metrics = {}
        view_path = fold_dir / 'monocon_view'
        view_manifest_path = view_path / 'fold_segments.json'
        try:
            view_manifest = json.loads(view_manifest_path.read_text())
        except (OSError, ValueError):
            view_manifest = {}
        try:
            inner_manifest = json.loads((inner_view / 'fold_segments.json').read_text())
            inner_summary = json.loads((inner_output / 'training/training_summary.json').read_text())
            inner_checkpoints = sorted((inner_output / 'training/checkpoints').glob(
                'epoch_*_waymo_finetune.pth'))
            inner_thresholds = json.loads((inner_dir / 'selected_threshold.json').read_text())
        except (OSError, ValueError):
            inner_manifest, inner_summary, inner_checkpoints, inner_thresholds = {}, {}, [], {}
        training_summary_path = finetuned_dir / 'training/training_summary.json'
        training_checkpoint_dir = finetuned_dir / 'training/checkpoints'
        try:
            training_summary = json.loads(training_summary_path.read_text())
        except (OSError, ValueError):
            training_summary = {}
        reusable = (all(path.is_file() for path in required_fold_files) and
            cached_metrics.get('experiment_signature') == run_signature and
            cached_metrics.get('fold_manifest_sha256') == fold_manifest_digest and
            cached_metrics.get('fold') == fold and
            cached_metrics.get('outer_test_segments') == sorted(heldout) and
            cached_metrics.get('inner_train_segments') == sorted(train_segments) and
            cached_metrics.get('threshold_tune_segments') == sorted(tune_segments) and
            cached_metrics.get('test_frame_keys') == expected_frame_keys and
            set(cached_metrics.get('metrics', {})) == expected_systems and
            view_manifest.get('training_segments') == sorted(outer_train_segments) and
            view_manifest.get('test_segments') == sorted(heldout) and
            inner_manifest.get('training_segments') == sorted(train_segments) and
            inner_manifest.get('test_segments') == sorted(tune_segments) and
            inner_summary.get('seed') == 20250 + fold and
            len(inner_summary.get('epochs', [])) == 3 and bool(inner_checkpoints) and
            inner_thresholds.get('threshold') == cached_metrics.get('thresholds', {}).get(
                'monocon_threshold') and
            inner_thresholds.get('checkpoint_sha256') == (file_sha256(inner_checkpoints[-1])
                if inner_checkpoints else None) and
            inner_thresholds.get('tune_segments') == sorted(tune_segments) and
            len(training_summary.get('epochs', [])) == 3 and
            bool(list(training_checkpoint_dir.glob('epoch_*_waymo_finetune.pth'))))
        if reusable:
            with (fold_dir / 'fitted_generators.pkl').open('rb') as stream:
                fitted = pickle.load(stream)
            reusable = fitted.get('training_segments') == sorted(outer_train_segments)
            try:
                gru_meta = torch.load(fold_dir / 'camera_repair_gru.pt',
                                      map_location='cpu', weights_only=False)
                metrics_meta = cached_metrics.get('gru_training_segments', [])
                reusable = (reusable and gru_meta.get('training_segment_ids') == metrics_meta and
                    set(metrics_meta).issubset(outer_train_segments))
            except (OSError, RuntimeError, EOFError):
                reusable = False
        if reusable:
            cached_predictions = {name: fold_prediction_rows(path, test_rows)
                                 for name, path in cached_paths.items()}
            fine_tuned = run_finetuned_monocon(view_path, finetuned_dir,
                                               test_rows, seed=20260 + fold)
            systems_oof['MonoCon fine-tuned'].update(fine_tuned)
            for name, predictions in cached_predictions.items():
                systems_oof[name].update(predictions)
            for name, predictions in baselines.items():
                systems_oof[name].update({key: predictions[key] for key in frame_keys})
            fold_thresholds.append(cached_metrics['thresholds'])
            print(f'fold {fold}: restored completed outer-test artifacts', flush=True)
            continue
        print(f'fold {fold}: fitting inner model (300 segments)', flush=True)
        inner_models, inner_near, inner_close = fit_fold(train_segments, candidates, matched)
        static_features = STATIC_DEPTH_FEATURES
        inner_static_models, inner_static_near, inner_static_close = fit_fold(
            train_segments, candidates, matched, static_features)
        tune_rows = [row for row in rows if row['segment'] in tune_segments]
        tune_prepared = prepare_generator(candidates, tune_rows, tune_segments,
                                          inner_models, inner_near, inner_close)
        tune_static_prepared = prepare_generator(candidates, tune_rows, tune_segments,
            inner_static_models, inner_static_near, inner_static_close, static_features)
        selected_threshold, best_score = None, -np.inf
        selected_static_threshold, best_static_score = None, -np.inf
        for near_t in thresholds:
            for close_t in thresholds:
                generated = generate_prepared(tune_prepared, near_t, close_t)
                report = segment_records(generated, tune_rows, gt, transforms)
                ap = [pooled(report[bounds], sorted(tune_segments))[metric] or 0.
                      for bounds in RANGES for metric in
                      ('ap3d_iou25', 'ap3d_iou50', 'ap3d_iou70')]
                score = float(np.mean(ap))
                if score > best_score:
                    best_score, selected_threshold = score, (near_t, close_t)
                static_generated = generate_prepared(tune_static_prepared, near_t, close_t)
                static_report = segment_records(static_generated, tune_rows, gt, transforms)
                static_ap = [pooled(static_report[bounds], sorted(tune_segments))[metric] or 0.
                             for bounds in RANGES for metric in
                             ('ap3d_iou25', 'ap3d_iou50', 'ap3d_iou70')]
                static_score = float(np.mean(static_ap))
                if static_score > best_static_score:
                    best_static_score = static_score
                    selected_static_threshold = (near_t, close_t)
        fold_thresholds.append({'fold': fold, 'nested_split_seed': args.seed + fold,
                                'inner_train_segments': len(train_segments),
                                'threshold_tune_segments': len(tune_segments),
                                'near_threshold': selected_threshold[0],
                                'close_threshold': selected_threshold[1],
                                'tune_mean_ap3d_iou25_50_70': best_score,
                                'no_temporal_near_threshold': selected_static_threshold[0],
                                'no_temporal_close_threshold': selected_static_threshold[1],
                                'no_temporal_tune_mean_ap3d_iou25_50_70': best_static_score})
        inner_monocon_checkpoint = fit_finetuned_monocon(
            train_segments, tune_segments, rows, inner_dir, seed=20250 + fold)
        threshold_path = inner_dir / 'selected_threshold.json'
        try:
            saved_threshold = json.loads(threshold_path.read_text())
        except (OSError, ValueError):
            saved_threshold = {}
        if (saved_threshold.get('checkpoint_sha256') == file_sha256(inner_monocon_checkpoint) and
                saved_threshold.get('tune_segments') == sorted(tune_segments)):
            monocon_threshold = float(saved_threshold['threshold'])
            monocon_tune_score = float(saved_threshold['tune_mean_ap3d_iou25_50_70'])
        else:
            monocon_threshold, monocon_tune_score = select_monocon_threshold(
                inner_monocon_checkpoint, inner_view, tune_rows, tune_segments,
                gt, transforms, inner_tune_output)
            threshold_path.write_text(json.dumps({
                'threshold': monocon_threshold, 'tune_mean_ap3d_iou25_50_70': monocon_tune_score,
                'tune_segments': sorted(tune_segments),
                'checkpoint_sha256': file_sha256(inner_monocon_checkpoint)}, indent=2) + '\n')
        fold_thresholds[-1].update({'monocon_threshold': monocon_threshold,
                                    'monocon_tune_mean_ap3d_iou25_50_70': monocon_tune_score})
        print(f'fold {fold}: selected thresholds={selected_threshold}, tune AP={best_score:.6f}; '
              'refitting on all 400 outer-training segments', flush=True)
        full_models, full_near, full_close = fit_fold(set(outer_train.segment), candidates, matched)
        full_static_models, full_static_near, full_static_close = fit_fold(
            set(outer_train.segment), candidates, matched, static_features)
        static_model, static_dimensions = fit_static_depth(set(outer_train.segment), matched)
        static_predictions = generate_static_depth(candidates, test_rows, heldout,
                                                  static_model, static_dimensions)
        generated = generate(candidates, test_rows, heldout, full_models, full_near, full_close,
                             *selected_threshold)
        no_temporal_generated = generate(candidates, test_rows, heldout, full_static_models,
            full_static_near, full_static_close, *selected_static_threshold, static_features)
        fold_dir.mkdir(parents=True, exist_ok=True)
        with (fold_dir / 'fitted_generators.pkl').open('wb') as stream:
            pickle.dump({'training_segments': sorted(outer_train.segment),
                         'features': MODEL_FEATURES, 'models': full_models,
                         'near_classifier': full_near, 'close_classifier': full_close,
                         'thresholds': selected_threshold,
                         'no_temporal_features': static_features,
                         'no_temporal_models': full_static_models,
                         'no_temporal_near_classifier': full_static_near,
                         'no_temporal_close_classifier': full_static_close,
                         'no_temporal_thresholds': selected_static_threshold},
                        stream, protocol=pickle.HIGHEST_PROTOCOL)
        monocon_view = fold_dir / 'monocon_view'
        view_counts = build_monocon_view(monocon_view, rows, set(outer_train.segment), heldout)
        finetuned_monocon = run_finetuned_monocon(monocon_view, finetuned_dir,
            test_rows, seed=20260 + fold)
        generator_payload = {'img_bbox': [generated[(row['segment'], row['sample_id'])]
                                           for row in test_rows]}
        with (fold_dir / 'generator_predictions.pkl').open('wb') as stream:
            pickle.dump(generator_payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        no_temporal_payload = {'img_bbox': [no_temporal_generated[(row['segment'], row['sample_id'])]
                                            for row in test_rows]}
        with (fold_dir / 'no_temporal_predictions.pkl').open('wb') as stream:
            pickle.dump(no_temporal_payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        with (fold_dir / 'static_depth_predictions.pkl').open('wb') as stream:
            pickle.dump({'img_bbox': [static_predictions[(row['segment'], row['sample_id'])]
                                      for row in test_rows]}, stream,
                        protocol=pickle.HIGHEST_PROTOCOL)
        linear_payload = pickle.loads(pickle.dumps(generator_payload, protocol=pickle.HIGHEST_PROTOCOL))
        linear_summary = repair_tracks(linear_payload, test_rows, 3, .2, False)
        with (fold_dir / 'generator_linear_predictions.pkl').open('wb') as stream:
            pickle.dump(linear_payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        fold_tracks = [track for track in tracks if track['segment'] in set(outer_train.segment)]
        gru_checkpoint = fold_dir / 'camera_repair_gru.pt'
        gru_training = train_fold_model(fold_tracks, gru_checkpoint, seed=7300 + fold)
        gru_training_segments = sorted({track['segment'] for track in fold_tracks})
        recorded_gru_segments = gru_training.get('training_segment_ids', [])
        if recorded_gru_segments != gru_training_segments or not set(gru_training_segments).issubset(outer_train_segments):
            raise RuntimeError('GRU training includes a segment outside the outer train split')
        gru_checkpoint_data = torch.load(gru_checkpoint, map_location='cpu', weights_only=False)
        gru_checkpoint_data['training_segments'] = gru_training_segments
        gru_checkpoint_data['training_segment_count'] = len(gru_training_segments)
        torch.save(gru_checkpoint_data, gru_checkpoint)
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(gru_checkpoint, map_location=device, weights_only=False)
        gru_model = RepairGRU().to(device)
        gru_model.load_state_dict(checkpoint['model'], strict=True)
        gru_model.eval()
        gru_payload = pickle.loads(pickle.dumps(generator_payload, protocol=pickle.HIGHEST_PROTOCOL))
        gru_summary = repair_tracks(gru_payload, test_rows, 3, .2, False,
            {'model': gru_model, 'device': device,
             'mean': np.asarray(checkpoint['mean'], np.float32),
             'std': np.asarray(checkpoint['std'], np.float32),
             'window': int(checkpoint['window'])})
        with (fold_dir / 'generator_gru_predictions.pkl').open('wb') as stream:
            pickle.dump(gru_payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        linear_map = {(row['segment'], row['sample_id']): pred
                      for row, pred in zip(test_rows, linear_payload['img_bbox'])}
        gru_map = {(row['segment'], row['sample_id']): pred
                   for row, pred in zip(test_rows, gru_payload['img_bbox'])}
        for name, prediction_map in baselines.items():
            systems_oof[name].update({key: prediction_map[key] for key in generated})
        systems_oof['MonoCon fine-tuned'].update(finetuned_monocon)
        systems_oof['2D-only depth regression'].update(static_predictions)
        systems_oof['2D-to-3D (no temporal features)'].update(no_temporal_generated)
        systems_oof['2D-to-3D'].update(generated)
        systems_oof['2D-to-3D+linear interpolation'].update(linear_map)
        systems_oof['2D-to-3D+GRU offline repair'].update(gru_map)
        fold_result = {}
        fold_predictions = {**baselines, 'MonoCon fine-tuned': finetuned_monocon,
                            '2D-only depth regression': static_predictions,
                            '2D-to-3D (no temporal features)': no_temporal_generated,
                            '2D-to-3D': generated,
                            '2D-to-3D+linear interpolation': linear_map,
                            '2D-to-3D+GRU offline repair': gru_map}
        for name, prediction_map in fold_predictions.items():
            result = segment_records(prediction_map, test_rows, gt, transforms)
            fold_result[name] = {f'{low:g}-{high:g}m': pooled(result[(low, high)], sorted(heldout))
                                 for low, high in RANGES}
        (fold_dir / 'metrics.json').write_text(json.dumps({
            'experiment_signature': run_signature,
            'fold_manifest_sha256': fold_manifest_digest, 'fold': fold,
            'outer_test_segments': sorted(heldout), 'test_frame_keys': expected_frame_keys,
            'inner_train_segment_count': len(train_segments),
            'inner_train_segments': sorted(train_segments),
            'threshold_tune_segment_count': len(tune_segments),
            'threshold_tune_segments': sorted(tune_segments),
            'thresholds': fold_thresholds[-1], 'metrics': fold_result,
            'inner_monocon': {'training_segments': sorted(train_segments),
                'tune_segments': sorted(tune_segments),
                'checkpoint': str(inner_monocon_checkpoint),
                'threshold': monocon_threshold,
                'tune_mean_ap3d_iou25_50_70': monocon_tune_score},
            'gru_training_segments': gru_training_segments,
            'linear_repair': linear_summary, 'gru_repair': gru_summary,
            'gru_training': gru_training, 'finetuned_monocon_view': view_counts}, indent=2) + '\n')
        print(json.dumps({'fold': fold, 'metrics': fold_result}, indent=2), flush=True)

    if args.fold_only is not None:
        print(json.dumps({'completed_fold': args.fold_only,
                          'metrics_path': str(args.output / f'fold_{args.fold_only}' / 'metrics.json')},
                         indent=2), flush=True)
        return

    segments = sorted(fold_table.segment)
    fold_segments = {fold: sorted(fold_table.loc[fold_table.fold == fold, 'segment'])
                     for fold in range(5)}
    rng = np.random.default_rng(args.seed)
    bootstrap = {name: {bounds: [] for bounds in RANGES} for name in systems_oof}
    bootstrap_samples = [{fold: rng.integers(0, len(fold_segments[fold]),
        len(fold_segments[fold])) for fold in range(5)}
        for _ in range(args.bootstrap_iterations)]
    point = {}
    for name, prediction_map in systems_oof.items():
        record = segment_records(prediction_map, rows, gt, transforms)
        point[name] = {bounds: pooled_oof(record[bounds], fold_segments)
                       for bounds in RANGES}
        for sample in bootstrap_samples:
            for bounds in RANGES:
                bootstrap[name][bounds].append(pooled_oof(record[bounds], fold_segments, sample))
    frame_manifest_path = KITTI / 'frame_manifest.jsonl'
    segment_manifest_path = ROOT / 'segments.csv'
    baseline_repository_commits = {
        'MonoCon': repository_head(Path('/data2/sh224764/external_models/monocon-pytorch')),
        'MonoDGP': repository_head(Path('/data2/sh224764/external_models/MonoDGP')),
        'MonoDETR': repository_head(Path('/data2/sh224764/external_models/MonoDETR'))}
    report = {'experiment_signature': run_signature,
        'fold_manifest': str(FOLDS), 'fold_manifest_sha256': fold_manifest_digest,
        'frame_manifest_sha256': hashlib.sha256(frame_manifest_path.read_bytes()).hexdigest(),
        'segment_manifest_sha256': hashlib.sha256(segment_manifest_path.read_bytes()).hexdigest(),
        'baseline_cache_provenance': baseline_cache_provenance,
        'baseline_repository_commits': baseline_repository_commits,
        'outer_oof_segments': len(segments),
        'bootstrap_unit': 'video segment; paired resampling across systems',
        'cross_fold_aggregation': 'mean fold-specific AP/recall; never rank scores from independently trained fold models together',
        'confidence_intervals': 'paired segment bootstrap within each outer fold; fold metrics macro-averaged in each resample',
        'iterations': args.bootstrap_iterations, 'threshold_selection': 'mean AP3D over IoU 0.25, 0.50, and 0.70 and both 2-5 and 5-10 m bins on inner 100 segments',
        'threshold_grid': list(thresholds),
        'evaluation': 'custom camera-frame oriented 3D IoU AP; distance bins selected by per-segment vehicle-forward x; not official Waymo mAP',
        'temporal_repair_causality': 'Linear interpolation and bidirectional-GRU gap repair use the later re-detection in each test segment; these are offline smoothing ablations, not causal online forecasts.',
        'coordinate_handling': 'per-segment FRONT camera P2 intrinsics for back-projection and calibration extrinsics for vehicle-forward distance; all systems evaluated on identical frames',
        'population': '500-segment FRONT near-distance subset; estimates are conditional on this GT-selected subset, not the full Waymo benchmark',
        'generator_proposal_coverage': {'segments_total': len(segments),
            'segments_with_2d_candidates': int(candidates.segment.nunique()),
            'segments_without_2d_candidates': sorted(set(segments) - set(candidates.segment)),
            'candidate_rows': int(len(candidates)),
            'segments_with_gt_matched_candidates': int(matched.segment.nunique()),
            'gt_matched_candidate_rows': int(len(matched)),
            'near_label_positive_rows': int(candidates.near_label.sum()),
            'near_label_positive_fraction': float(candidates.near_label.mean()),
            'close_label_positive_rows': int(candidates.close_label.sum()),
            'close_label_positive_fraction': float(candidates.close_label.mean())},
        'generator_features': MODEL_FEATURES,
        'metrics': {}, 'thresholds_by_fold': fold_thresholds}
    for bounds in RANGES:
        key = f'{bounds[0]:g}-{bounds[1]:g}m'
        report['metrics'][key] = {}
        for name in systems_oof:
            entry = {'point': point[name][bounds]}
            for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                           'ap3d_iou70', 'recall_iou70'):
                samples = [item[metric] or 0. for item in bootstrap[name][bounds]]
                entry[f'{metric}_ci95'] = np.quantile(samples, [.025, .975]).tolist()
            report['metrics'][key][name] = entry
        report['metrics'][key]['paired_differences'] = {}
        names = list(systems_oof)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                difference = {}
                for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                               'ap3d_iou70', 'recall_iou70'):
                    deltas = [(bootstrap[second][bounds][j][metric] or 0.) -
                              (bootstrap[first][bounds][j][metric] or 0.)
                              for j in range(args.bootstrap_iterations)]
                    difference[f'point_delta_{metric}'] = (
                        (point[second][bounds][metric] or 0.) -
                        (point[first][bounds][metric] or 0.))
                    difference[f'delta_{metric}_ci95'] = np.quantile(deltas, [.025, .975]).tolist()
                report['metrics'][key]['paired_differences'][f'{second} - {first}'] = difference
    (args.output / 'oof_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    table_rows = []
    for range_name, systems in report['metrics'].items():
        for system, values in systems.items():
            if system == 'paired_differences':
                continue
            row = {'range': range_name, 'system': system}
            row.update(values['point'])
            for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                           'ap3d_iou70', 'recall_iou70'):
                row[f'{metric}_ci95_low'], row[f'{metric}_ci95_high'] = values[f'{metric}_ci95']
            table_rows.append(row)
    pd.DataFrame(table_rows).to_csv(args.output / 'summary_table.csv', index=False)
    pair_rows = []
    for range_name, range_report in report['metrics'].items():
        for comparison, values in range_report['paired_differences'].items():
            for metric in ('ap3d_iou25', 'recall_iou25', 'ap3d_iou50', 'recall_iou50',
                           'ap3d_iou70', 'recall_iou70'):
                low, high = values[f'delta_{metric}_ci95']
                pair_rows.append({'range': range_name, 'comparison': comparison,
                    'metric': metric, 'point_delta': values[f'point_delta_{metric}'],
                    'delta_ci95_low': low, 'delta_ci95_high': high})
    pd.DataFrame(pair_rows).to_csv(args.output / 'paired_comparisons.csv', index=False)
    if final_artifacts_valid(args.output, run_signature):
        print('verified all-500 final model artifacts; skipping retraining', flush=True)
    else:
        train_final_models(args.output, run_signature, fold_table, rows, tracks,
                           candidates, matched, fold_thresholds)
    (args.output / 'oof_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'completed': True, 'oof_report': str(args.output / 'oof_metrics.json'),
                      'final_model_training_segments': 500}, indent=2))


if __name__ == '__main__':
    main()
