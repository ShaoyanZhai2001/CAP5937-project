#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
import argparse
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get('WAYMO_MONOCON_DATA_ROOT',
    '/data2/sh224764/waymo_front_500/research/monocon_waymo'))
WAYMO_ROOT = Path(os.environ.get('WAYMO_SOURCE_ROOT', '/data2/sh224764/waymo_front_500'))
DEFAULT_PREDICTIONS = Path('/data2/sh224764/waymo_front_500/research/results/monocon_zero_shot/predictions.pkl')
RANGES = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0), (20.0, 80.0)]
CLASSES = ('Car', 'Pedestrian', 'Cyclist')


def rectangle_xz(box: dict) -> np.ndarray:
    height, width, length = map(float, box['dimensions'])
    yaw = float(box['rotation_y'])
    local = np.array([[-length / 2, -width / 2], [-length / 2, width / 2],
                      [length / 2, width / 2], [length / 2, -width / 2]])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, sine], [-sine, cosine]])
    return local @ rotation.T + np.asarray(box['location'], dtype=float)[[0, 2]]


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    return float(abs(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) -
                     np.dot(poly[:, 1], np.roll(poly[:, 0], -1))) * 0.5)


def polygon_intersection(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    output = subject
    signed = np.dot(clip[:, 0], np.roll(clip[:, 1], -1)) - np.dot(clip[:, 1], np.roll(clip[:, 0], -1))
    orientation = 1.0 if signed >= 0 else -1.0
    for i in range(len(clip)):
        start, end = clip[i], clip[(i + 1) % len(clip)]
        edge = end - start
        source, output = output, []
        if len(source) == 0:
            break
        previous = source[-1]
        previous_side = orientation * np.cross(edge, previous - start)
        for current in source:
            current_side = orientation * np.cross(edge, current - start)
            if (current_side >= 0) != (previous_side >= 0):
                delta = current - previous
                denominator = np.cross(edge, delta)
                if abs(denominator) > 1e-12:
                    ratio = np.cross(edge, start - previous) / denominator
                    output.append(previous + ratio * delta)
            if current_side >= 0:
                output.append(current)
            previous, previous_side = current, current_side
        output = np.asarray(output, dtype=float).reshape(-1, 2)
    return output


def iou3d(first: dict, second: dict) -> float:
    h1, _, _ = map(float, first['dimensions'])
    h2, _, _ = map(float, second['dimensions'])
    y1, y2 = float(first['location'][1]), float(second['location'][1])
    overlap_h = max(0.0, min(y1, y2) - max(y1 - h1, y2 - h2))
    if overlap_h == 0:
        return 0.0
    poly1, poly2 = rectangle_xz(first), rectangle_xz(second)
    intersection = polygon_area(polygon_intersection(poly1, poly2)) * overlap_h
    volume1 = float(np.prod(first['dimensions']))
    volume2 = float(np.prod(second['dimensions']))
    union = volume1 + volume2 - intersection
    return intersection / union if union > 0 else 0.0


def average_precision(tp: np.ndarray, fp: np.ndarray, total_gt: int) -> float | None:
    if total_gt == 0:
        return None
    if len(tp) == 0:
        return 0.0
    recall = np.cumsum(tp) / total_gt
    precision = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([precision[0]], precision, [0.0]))
    changes = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))


def validation_vehicle_transforms() -> dict[str, np.ndarray]:
    import pandas as pd

    manifest = [json.loads(line) for line in (DATA / 'frame_manifest.jsonl').read_text().splitlines()]
    axis_transform = np.array([[0.0, -1.0, 0.0, 0.0],
                               [0.0, 0.0, -1.0, 0.0],
                               [1.0, 0.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0, 1.0]])
    transforms_by_segment = {}
    transforms_by_frame = {}
    for row in manifest:
        if row['split'] != 'validation':
            continue
        segment = row['segment']
        if segment not in transforms_by_segment:
            if (WAYMO_ROOT / 'segments.csv').is_file():
                path = WAYMO_ROOT / f"camera_calibration/validation/{segment}.parquet"
            else:
                path = WAYMO_ROOT / f"final/perception/camera_calibration/{segment}.parquet"
            calibration = pd.read_parquet(path, columns=[
                'key.camera_name', '[CameraCalibrationComponent].extrinsic.transform'])
            camera_to_vehicle = np.asarray(calibration.loc[
                calibration['key.camera_name'] == 1,
                '[CameraCalibrationComponent].extrinsic.transform'].iloc[0], dtype=float).reshape(4, 4)
            transforms_by_segment[segment] = camera_to_vehicle @ np.linalg.inv(axis_transform)
        transforms_by_frame[row['sample_id']] = transforms_by_segment[segment]
    return transforms_by_frame


def vehicle_forward_x(location_camera: np.ndarray, camera_to_vehicle_kitti: np.ndarray) -> float:
    return float((camera_to_vehicle_kitti @ np.append(location_camera, 1.0))[0])


def read_gt(frame_id: str, camera_to_vehicle_kitti: np.ndarray) -> list[dict]:
    path = DATA / 'validation/label_2' / f'{frame_id}.txt'
    boxes = []
    for line in path.read_text().splitlines():
        values = line.split()
        location = list(map(float, values[11:14]))
        boxes.append({'name': values[0], 'dimensions': list(map(float, values[8:11])),
                      'location': location, 'vehicle_x': vehicle_forward_x(
                          np.asarray(location), camera_to_vehicle_kitti),
                      'rotation_y': float(values[14])})
    return boxes


def main(predictions_path: Path, output_path: Path) -> None:
    ids = (DATA / 'ImageSets/val.txt').read_text().splitlines()
    with predictions_path.open('rb') as stream:
        predictions = pickle.load(stream)['img_bbox']
    if len(ids) != len(predictions):
        raise RuntimeError(f'val ID/prediction mismatch: {len(ids)} vs {len(predictions)}')
    vehicle_transforms = validation_vehicle_transforms()
    ground_truth = [read_gt(frame_id, vehicle_transforms[frame_id]) for frame_id in ids]
    results = {'frames': len(ids), 'num_predictions': sum(len(p['name']) for p in predictions),
               'range_definition': 'Waymo vehicle-frame longitudinal x, using per-segment FRONT camera extrinsics',
               'matching': 'greedy per-frame, class-specific oriented 3D IoU (custom; not official Waymo AP)',
               'metrics': {}}

    for class_name in CLASSES:
        for low, high in RANGES:
            gt_by_frame = []
            pred_records = []
            for frame_index, (gt_frame, pred_frame) in enumerate(zip(ground_truth, predictions)):
                selected_gt = [g for g in gt_frame if g['name'] == class_name and low < g['vehicle_x'] <= high]
                gt_by_frame.append(selected_gt)
                for index, name in enumerate(pred_frame['name']):
                    box = {'name': str(name), 'dimensions': np.asarray(pred_frame['dimensions'][index]).tolist(),
                           'location': np.asarray(pred_frame['location'][index]).tolist(),
                           'rotation_y': float(pred_frame['rotation_y'][index]),
                           'score': float(pred_frame['score'][index])}
                    box['vehicle_x'] = vehicle_forward_x(box['location'], vehicle_transforms[ids[frame_index]])
                    if name == class_name and low < box['vehicle_x'] <= high:
                        pred_records.append((box['score'], frame_index, box))
            gt_count = sum(map(len, gt_by_frame))
            pred_records.sort(key=lambda item: item[0], reverse=True)
            candidate_ious = []
            for _, frame_index, prediction in pred_records:
                candidate_ious.append([
                    (iou3d(prediction, gt), gt_index, gt)
                    for gt_index, gt in enumerate(gt_by_frame[frame_index])
                ])
            for threshold in (0.25, 0.5):
                frame_matched = [set() for _ in ids]
                tp, fp, matched_center_errors = [], [], []
                for prediction_index, (_, frame_index, prediction) in enumerate(pred_records):
                    candidates = [candidate for candidate in candidate_ious[prediction_index]
                                  if candidate[1] not in frame_matched[frame_index]]
                    best = max(candidates, default=(0.0, -1, None), key=lambda item: item[0])
                    if best[0] >= threshold:
                        tp.append(1)
                        fp.append(0)
                        frame_matched[frame_index].add(best[1])
                        matched_center_errors.append(float(np.linalg.norm(
                            np.asarray(prediction['location']) - np.asarray(best[2]['location']))))
                    else:
                        tp.append(0)
                        fp.append(1)
                suffix = f'iou{int(threshold * 100)}'
                results['metrics'][f'{class_name}_{low:g}_{high:g}m_{suffix}'] = {
                    'gt': gt_count, 'predictions': len(pred_records),
                    f'ap3d_{suffix}': average_precision(np.asarray(tp), np.asarray(fp), gt_count),
                    f'recall_{suffix}': float(sum(tp) / gt_count) if gt_count else None,
                    f'mean_center_error_m_{suffix}_matches': float(np.mean(matched_center_errors))
                    if matched_center_errors else None,
                }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    same = {'dimensions': [1.5, 1.8, 4.2], 'location': [0.0, 1.5, 10.0], 'rotation_y': 0.0}
    if abs(iou3d(same, same) - 1.0) > 1e-9:
        raise RuntimeError('3D IoU geometry sanity check failed')
    axis = np.array([[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0],
                     [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    if abs(vehicle_forward_x(np.array([0.0, 0.0, 10.0]), np.linalg.inv(axis)) - 10.0) > 1e-9:
        raise RuntimeError('camera-to-vehicle longitudinal transform sanity check failed')
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    main(args.predictions, args.output or args.predictions.with_name('custom_metrics.json'))
