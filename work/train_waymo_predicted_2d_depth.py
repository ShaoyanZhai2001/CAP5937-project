#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from diagnose_waymo_height_depth import AXIS, LID, ROOT, iou, projected_bbox

KITTI = ROOT / 'research/monocon_waymo'
MANIFEST = KITTI / 'frame_manifest.jsonl'
OUTPUT = ROOT / 'research/results/monocon_pred2d_depth'
FEATURES = ['bbox_width', 'bbox_height', 'center_x', 'center_y', 'aspect', 'score',
            'fy', 'image_width', 'image_height']


def load_predictions(path: Path) -> list[dict]:
    with path.open('rb') as stream:
        prediction = pickle.load(stream)
    frames = prediction.get('img_bbox2d')
    if frames is None:
        raise RuntimeError(f'{path} has no img_bbox2d output')
    return frames


def process_split(split: str, prediction_path: Path, minimum_score: float,
                  detection_iou_threshold: float = 0.25) -> pd.DataFrame:
    name = 'training' if split == 'train' else 'validation'
    ids = (KITTI / 'ImageSets' / f'{split}.txt').read_text().splitlines()
    manifest = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    frames = [row for row in manifest if row['split'] == name]
    if len(frames) != len(ids):
        raise RuntimeError(f'{split}: frame manifest / ImageSet mismatch ({len(frames)} != {len(ids)})')
    if [row['sample_id'] for row in frames] != ids:
        raise RuntimeError(f'{split}: frame manifest ordering differs from ImageSet')
    detector = load_predictions(prediction_path)
    if len(detector) != len(ids):
        raise RuntimeError(f'{split}: prediction count mismatch ({len(detector)} != {len(ids)})')
    data_root = Path('/data2/sh224764/waymo_perception_v2/derived/front_near')
    box_col = LID
    records, candidate_records, gt_counts, prediction_count = [], [], {}, 0
    gt_bin_counts = {f'{low}_{high}m': 0 for low, high in ((0, 2), (2, 5), (5, 10))}
    for index, (frame_info, detections) in enumerate(zip(frames, detector)):
        if index % 20000 == 0:
            print(f'{split}: {index}/{len(frames)} frames', flush=True)
        segment, timestamp = frame_info['segment'], int(frame_info['timestamp_micros'])
        segment_dir = data_root / name
        # Cache per-segment calibration and annotation tables to avoid reopening per frame.
        if index == 0 or segment != cached_segment:
            cached_segment = segment
            boxes = pd.read_parquet(data_root / f'lidar_box/{name}/{segment}.parquet')
            boxes = boxes[boxes['[LiDARBoxComponent].type'] == 1]
            boxes_by_time = {int(t): g.reset_index(drop=True) for t, g in
                             boxes.groupby('key.frame_timestamp_micros', sort=False)}
            camera_boxes = pd.read_parquet(data_root / f'camera_box/{name}/{segment}.parquet')
            camera_boxes = camera_boxes[(camera_boxes['key.camera_name'] == 1) &
                                        (camera_boxes['[CameraBoxComponent].type'] == 1)]
            camera_by_time = {int(t): g.to_dict('records') for t, g in
                              camera_boxes.groupby('key.frame_timestamp_micros', sort=False)}
            calibration = pd.read_parquet(data_root / f'camera_calibration/{name}/{segment}.parquet')
            calibration = calibration[calibration['key.camera_name'] == 1].iloc[0]
            vehicle_to_camera = AXIS @ np.linalg.inv(np.asarray(
                calibration['[CameraCalibrationComponent].extrinsic.transform']).reshape(4, 4))
            intrinsics = tuple(float(calibration[f'[CameraCalibrationComponent].intrinsic.{key}'])
                               for key in ('f_u', 'f_v', 'c_u', 'c_v'))
            image_width = int(calibration['[CameraCalibrationComponent].width'])
            image_height = int(calibration['[CameraCalibrationComponent].height'])
        predicted = []
        for detection_index, (class_name, bbox, score) in enumerate(zip(
                detections['name'], detections['bbox'], detections['score'])):
            if str(class_name) != 'Car' or float(score) < minimum_score:
                continue
            x1, y1, x2, y2 = map(float, bbox)
            if x2 <= x1 or y2 <= y1:
                continue
            predicted.append((np.array([x1, y1, x2, y2]), float(score), detection_index))
            candidate_records.append({'segment': segment, 'sample_id': ids[index],
                'detection_index': detection_index, 'bbox_width': x2-x1, 'bbox_height': y2-y1,
                'center_x': (x1+x2)/2/image_width, 'center_y': (y1+y2)/2/image_height,
                'aspect': (x2-x1)/(y2-y1), 'score': float(score), 'fy': intrinsics[1],
                'image_width': image_width, 'image_height': image_height,
                'near_label': 0, 'close_label': 0})
        prediction_count += len(predicted)
        lidar_gt = boxes_by_time.get(timestamp)
        camera_gt = camera_by_time.get(timestamp, [])
        if lidar_gt is None or not camera_gt:
            continue
        lidar_gt = lidar_gt[(lidar_gt[box_col + 'center.x'] > 0) &
                            (lidar_gt[box_col + 'center.x'] <= 10)].reset_index(drop=True)
        candidates = []
        for gt_index, box in lidar_gt.iterrows():
            projection = projected_bbox(box, vehicle_to_camera, intrinsics, image_width, image_height)
            if projection is None:
                continue
            for camera_index, label in enumerate(camera_gt):
                cx, cy = float(label['[CameraBoxComponent].box.center.x']), float(label['[CameraBoxComponent].box.center.y'])
                width, height = float(label['[CameraBoxComponent].box.size.x']), float(label['[CameraBoxComponent].box.size.y'])
                label_box = np.array([cx-width/2, cy-height/2, cx+width/2, cy+height/2])
                overlap = iou(projection, label_box)
                if overlap >= 0.1:
                    candidates.append((overlap, gt_index, camera_index, label_box))
        visible_gt, used_lidar, used_camera = [], set(), set()
        for overlap, gt_index, camera_index, label_box in sorted(candidates, reverse=True):
            if gt_index in used_lidar or camera_index in used_camera:
                continue
            visible_gt.append((lidar_gt.iloc[gt_index], label_box))
            used_lidar.add(gt_index)
            used_camera.add(camera_index)
        gt_counts[index] = len(visible_gt)
        for gt_box, _ in visible_gt:
            distance = float(gt_box[box_col + 'center.x'])
            for low, high in ((0, 2), (2, 5), (5, 10)):
                if low < distance <= high:
                    gt_bin_counts[f'{low}_{high}m'] += 1
        candidates = []
        for gt_index, (gt_box, gt_bbox) in enumerate(visible_gt):
            for pred_index, (bbox, score, _) in enumerate(predicted):
                overlap = iou(gt_bbox, bbox)
                if overlap >= detection_iou_threshold:
                    candidates.append((overlap, gt_index, pred_index))
        used_gt, used_pred = set(), set()
        for overlap, gt_index, pred_index in sorted(candidates, reverse=True):
            if gt_index in used_gt or pred_index in used_pred:
                continue
            box, _ = visible_gt[gt_index]
            bbox, score, detection_index = predicted[pred_index]
            x1, y1, x2, y2 = bbox
            width, height = x2 - x1, y2 - y1
            if width <= 1 or height <= 1:
                continue
            center_vehicle = np.array([float(box[box_col + f'center.{axis}']) for axis in ('x','y','z',)])
            camera_depth = float((vehicle_to_camera @ np.append(center_vehicle, 1.0))[2])
            if not np.isfinite(camera_depth) or camera_depth <= 0:
                continue
            center_bottom = np.array([float(box[box_col + f'center.{axis}'])
                                      for axis in ('x', 'y', 'z')])
            height_3d = float(box[box_col + 'size.z'])
            center_bottom[2] -= height_3d / 2
            location_camera = (vehicle_to_camera @ np.append(center_bottom, 1.0))[:3]
            forward_vehicle = np.array([np.cos(float(box[box_col+'heading'])),
                                        np.sin(float(box[box_col+'heading'])), 0.0])
            forward_camera = vehicle_to_camera[:3, :3] @ forward_vehicle
            yaw_camera = float(np.arctan2(-forward_camera[2], forward_camera[0]))
            size_hwl = [height_3d, float(box[box_col+'size.y']), float(box[box_col+'size.x'])]
            records.append({'segment': segment, 'sample_id': ids[index],
                'detection_index': detection_index,
                'forward_x': float(box[box_col + 'center.x']), 'camera_depth': camera_depth,
                'bbox_width': width, 'bbox_height': height,
                'center_x': (x1 + x2) / 2 / image_width,
                'center_y': (y1 + y2) / 2 / image_height,
                'aspect': width / height, 'score': score, 'fy': intrinsics[1],
                'image_width': image_width, 'image_height': image_height,
                'target_location_x': float(location_camera[0]),
                'target_location_y': float(location_camera[1]),
                'target_location_z': float(location_camera[2]),
                'target_height': size_hwl[0], 'target_width': size_hwl[1],
                'target_length': size_hwl[2], 'target_yaw': yaw_camera})
            candidate_record = candidate_records[-len(predicted) + pred_index]
            candidate_record['near_label'] = int(0 < float(box[box_col+'center.x']) <= 10.0)
            candidate_record['close_label'] = int(0 < float(box[box_col+'center.x']) <= 5.0)
            used_gt.add(gt_index); used_pred.add(pred_index)
    result = pd.DataFrame(records)
    result.attrs['gt_bins'] = gt_bin_counts
    result.attrs['gt_counts'] = int(sum(gt_counts.values()))
    result.attrs['prediction_count'] = prediction_count
    result.attrs['candidate_records'] = candidate_records
    return result


def training_dimension_prior() -> list[float]:
    component = '[LiDARBoxComponent].box.'
    dimensions = []
    manifest = pd.read_csv('/data2/sh224764/waymo_perception_v2/derived/front_near/segments.csv')
    for row in manifest[manifest.split == 'training'].itertuples(index=False):
        boxes = pd.read_parquet(ROOT / f'lidar_box/training/{row.segment}.parquet', columns=[
            '[LiDARBoxComponent].type', component+'size.x', component+'size.y', component+'size.z'])
        boxes = boxes[boxes['[LiDARBoxComponent].type'] == 1]
        if len(boxes):
            dimensions.append(boxes[[component+'size.z', component+'size.y', component+'size.x']].to_numpy())
    if not dimensions:
        raise RuntimeError('No training Car dimensions')
    return np.median(np.concatenate(dimensions), axis=0).astype(float).tolist()


def make_3d_predictions(path: Path, model: HistGradientBoostingRegressor,
                        dimensions: list[float], minimum_score: float) -> dict:
    frames = load_predictions(path)
    ids = (KITTI / 'ImageSets/val.txt').read_text().splitlines()
    if len(frames) != len(ids):
        raise RuntimeError('Validation prediction frame count mismatch')
    output_frames = []
    for frame_id, detections in zip(ids, frames):
        calib_lines = (KITTI / f'validation/calib/{frame_id}.txt').read_text().splitlines()
        p2 = np.asarray([float(x) for line in calib_lines if line.startswith('P2:')
                         for x in line.split()[1:]], dtype=float).reshape(3, 4)
        proposals = []
        for class_name, bbox, score in zip(detections['name'], detections['bbox'], detections['score']):
            if str(class_name) != 'Car' or float(score) < minimum_score:
                continue
            bbox = np.asarray(bbox, dtype=np.float32)
            width, height = float(bbox[2]-bbox[0]), float(bbox[3]-bbox[1])
            if width <= 1 or height <= 1:
                continue
            feature = {'bbox_width': width, 'bbox_height': height,
                'center_x': float((bbox[0]+bbox[2])/2/1920),
                'center_y': float((bbox[1]+bbox[3])/2/1280),
                'aspect': width/height, 'score': float(score), 'fy': p2[1,1],
                'image_width': 1920, 'image_height': 1280}
            proposals.append((bbox, float(score), feature))
        if proposals:
            features = pd.DataFrame([proposal[2] for proposal in proposals])[FEATURES]
            depths = np.exp(model.predict(features))
        else:
            depths = []
        locations, boxes, scores = [], [], []
        for (bbox, score, _), depth in zip(proposals, depths):
            center_u, bottom_v = (bbox[0]+bbox[2])/2, bbox[3]
            location = [(center_u-p2[0,2])*depth/p2[0,0],
                        (bottom_v-p2[1,2])*depth/p2[1,1], depth]
            locations.append(location); boxes.append(bbox.tolist()); scores.append(score)
        count = len(scores)
        output_frames.append({'name': np.full(count, 'Car'), 'bbox': np.asarray(boxes, dtype=np.float32).reshape(-1,4),
            'dimensions': np.tile(np.asarray(dimensions, dtype=np.float32), (count,1)),
            'location': np.asarray(locations, dtype=np.float32).reshape(-1,3),
            'rotation_y': np.zeros(count, dtype=np.float32), 'score': np.asarray(scores, dtype=np.float32)})
    return {'img_bbox': output_frames}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-predictions', type=Path,
        default=ROOT / 'research/results/monocon_zero_shot_train/predictions.pkl')
    parser.add_argument('--val-predictions', type=Path,
        default=ROOT / 'research/results/monocon_zero_shot_val_verified/predictions.pkl')
    parser.add_argument('--score-threshold', type=float, default=0.05)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    training = process_split('train', args.train_predictions, args.score_threshold)
    validation = process_split('val', args.val_predictions, args.score_threshold)
    training_candidates = pd.DataFrame(training.attrs.pop('candidate_records'))
    validation_candidates = pd.DataFrame(validation.attrs.pop('candidate_records'))
    training.to_csv(OUTPUT / 'train_matched.csv', index=False)
    validation.to_csv(OUTPUT / 'validation_matched.csv', index=False)
    training_candidates.to_csv(OUTPUT / 'train_candidates.csv', index=False)
    validation_candidates.to_csv(OUTPUT / 'validation_candidates.csv', index=False)
    if training.empty or validation.empty:
        raise RuntimeError('No matched predicted 2D boxes in train or validation')
    model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31,
                                          l2_regularization=2., random_state=2026)
    model.fit(training[FEATURES], np.log(training.camera_depth))
    validation = validation.copy()
    validation['predicted_camera_depth'] = np.exp(model.predict(validation[FEATURES]))
    model_path = OUTPUT / 'predicted_2d_depth_model.pkl'
    with model_path.open('wb') as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    dimensions = training_dimension_prior()
    stage2_predictions = make_3d_predictions(args.val_predictions, model, dimensions, args.score_threshold)
    stage2_path = OUTPUT / 'predictions_2d_depth.pkl'
    with stage2_path.open('wb') as stream:
        pickle.dump(stage2_predictions, stream, protocol=pickle.HIGHEST_PROTOCOL)
    result = {'input': 'MonoCon img_bbox2d predictions; train and validation use same checkpoint family',
        'match': 'projected LiDAR-to-camera annotation IoU >= 0.1, then detector 2D box-to-annotation IoU >= 0.25',
        'score_threshold': args.score_threshold, 'training_matched': len(training),
        'validation_matched': len(validation), 'validation_gt_near_boxes': validation.attrs.get('gt_counts'),
        'validation_2d_prediction_count': validation.attrs.get('prediction_count'),
        'bins': {}}
    for low, high in ((0, 2), (2, 5), (5, 10)):
        subset = validation[(validation.forward_x > low) & (validation.forward_x <= high)]
        errors = np.abs(subset.predicted_camera_depth - subset.camera_depth)
        key = f'{low}_{high}m'
        gt_count = validation.attrs.get('gt_bins', {}).get(key, 0)
        result['bins'][key] = {'matched_predictions': len(subset), 'ground_truth_objects': gt_count,
            '2d_match_coverage': len(subset) / gt_count if gt_count else None,
            'median_abs_error_m': float(errors.median()) if len(errors) else None,
            'mean_abs_error_m': float(errors.mean()) if len(errors) else None,
            'median_relative_abs_error': float((errors / subset.camera_depth).median()) if len(errors) else None}
    result.update({'target': 'camera optical-axis depth; bins selected by vehicle-forward x',
        'dimension_prior_hwl': dimensions, 'stage2_predictions': str(stage2_path),
        '3d_box_assumptions': 'fixed training-median dimensions and camera yaw 0; all score-filtered Car 2D proposals converted to 3D'})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'depth_regression.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
