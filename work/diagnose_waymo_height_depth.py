#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path('/data2/sh224764/waymo_perception_v2/derived/front_near')
OUTPUT = ROOT / 'research/results/height_depth_diagnostic.json'
CAM = '[CameraBoxComponent].box.'
LID = '[LiDARBoxComponent].box.'
AXIS = np.array([[0., -1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])


def projected_bbox(box, transform, intrinsics, image_width, image_height):
    length, width, height = (float(box[LID + 'size.' + axis]) for axis in ('x', 'y', 'z'))
    heading = float(box[LID + 'heading'])
    signs = np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                      [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]], dtype=float)
    local = signs * np.array([length, width, height]) / 2
    c, s = math.cos(heading), math.sin(heading)
    rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    center = np.array([float(box[LID + 'center.' + axis]) for axis in ('x','y','z')])
    corners = (transform @ np.column_stack([local @ rotation.T + center, np.ones(8)]).T).T[:, :3]
    visible = corners[:, 2] > .1
    if not visible.any():
        return None
    fu, fv, cu, cv = intrinsics
    points = corners[visible]
    uv = np.column_stack([fu * points[:,0] / points[:,2] + cu,
                          fv * points[:,1] / points[:,2] + cv])
    return np.array([max(0., uv[:,0].min()), max(0., uv[:,1].min()),
                     min(image_width, uv[:,0].max()), min(image_height, uv[:,1].max())])


def iou(a, b):
    intersection = max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0.,min(a[3],b[3])-max(a[1],b[1]))
    area_a = max(0.,a[2]-a[0]) * max(0.,a[3]-a[1])
    area_b = max(0.,b[2]-b[0]) * max(0.,b[3]-b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def main():
    segments = pd.read_csv(ROOT / 'segments.csv')
    records = []
    for index, row in enumerate(segments.to_dict('records'), 1):
        split, segment = row['split'], row['segment']
        lidar = pd.read_parquet(ROOT / f'lidar_box/{split}/{segment}.parquet')
        depth_col = LID + 'center.x'
        lidar = lidar[(lidar['[LiDARBoxComponent].type'] == 1) & (lidar[depth_col] > 0) & (lidar[depth_col] <= 10)].reset_index(drop=True)
        if lidar.empty:
            continue
        camera = pd.read_parquet(ROOT / f'camera_box/{split}/{segment}.parquet')
        camera = camera[camera['key.camera_name'] == 1]
        calibration = pd.read_parquet(ROOT / f'camera_calibration/{split}/{segment}.parquet')
        calibration = calibration[calibration['key.camera_name'] == 1].iloc[0]
        vehicle_to_camera = AXIS @ np.linalg.inv(np.asarray(calibration['[CameraCalibrationComponent].extrinsic.transform']).reshape(4,4))
        intrinsics = tuple(float(calibration[f'[CameraCalibrationComponent].intrinsic.{key}']) for key in ('f_u','f_v','c_u','c_v'))
        width, height = int(calibration['[CameraCalibrationComponent].width']), int(calibration['[CameraCalibrationComponent].height'])
        camera_by_time = {int(t): g.to_dict('records') for t,g in camera.groupby('key.frame_timestamp_micros', sort=False)}
        for timestamp, group in lidar.groupby('key.frame_timestamp_micros', sort=False):
            labels = camera_by_time.get(int(timestamp), [])
            if not labels:
                continue
            pairs = []
            for li, box in group.iterrows():
                projection = projected_bbox(box, vehicle_to_camera, intrinsics, width, height)
                if projection is None:
                    continue
                for ci, label in enumerate(labels):
                    if int(label['[CameraBoxComponent].type']) != 1:
                        continue
                    cx, cy = float(label[CAM+'center.x']), float(label[CAM+'center.y'])
                    sx, sy = float(label[CAM+'size.x']), float(label[CAM+'size.y'])
                    overlap = iou(projection, [cx-sx/2, cy-sy/2, cx+sx/2, cy+sy/2])
                    if overlap >= .1:
                        pairs.append((overlap, li, ci))
            used_lidar, used_camera = set(), set()
            for overlap, li, ci in sorted(pairs, reverse=True):
                if li in used_lidar or ci in used_camera:
                    continue
                box, label = group.loc[li], labels[ci]
                pix_h = float(label[CAM+'size.y'])
                if pix_h <= 1:
                    continue
                records.append({'split': split, 'segment': segment,
                    'depth': float(box[depth_col]), 'pixel_height': pix_h,
                    'fy': intrinsics[1], 'object_height': float(box[LID+'size.z']),
                    'height_depth_product': float(box[depth_col]) * pix_h / intrinsics[1],
                    'timestamp': int(timestamp), 'camera_track': str(label['key.camera_object_id']),
                    'image_width': width, 'image_height': height,
                    'pixel_width': sx, 'pixel_center_x': cx, 'pixel_center_y': cy})
                used_lidar.add(li); used_camera.add(ci)
        if index % 25 == 0:
            print(f'{index}/{len(segments)} segments; {len(records)} matches', flush=True)
    data = pd.DataFrame(records)
    train = data[data.split == 'training']
    prior = float(train.height_depth_product.median())
    data['estimated_depth'] = prior * data.fy / data.pixel_height
    data = data.sort_values(['split', 'segment', 'camera_track', 'timestamp']).reset_index(drop=True)
    track_keys = ['split', 'segment', 'camera_track']
    for column in ('pixel_center_x', 'pixel_center_y', 'pixel_width', 'pixel_height'):
        previous = data.groupby(track_keys, sort=False)[column].shift(1)
        previous_time = data.groupby(track_keys, sort=False)['timestamp'].shift(1)
        delta_time = (data.timestamp - previous_time) / 1e6
        data[f'prev_{column}'] = previous
        data[f'velocity_{column}'] = (data[column] - previous) / delta_time.where(delta_time > 0)
    static_features = ['pixel_height', 'pixel_width', 'pixel_center_x', 'pixel_center_y', 'fy', 'image_width', 'image_height']
    temporal_features = static_features + [f'velocity_{c}' for c in ('pixel_center_x', 'pixel_center_y', 'pixel_width', 'pixel_height')]
    train_mask, val_mask = data.split.eq('training'), data.split.eq('validation')
    models = {}
    for name, features in (('gt2d_static_oracle', static_features), ('gt2d_causal_track_oracle', temporal_features)):
        estimator = HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=31,
                                                   l2_regularization=2.0, random_state=2026)
        estimator.fit(data.loc[train_mask, features], np.log(data.loc[train_mask, 'depth']))
        data[f'{name}_depth'] = np.exp(estimator.predict(data[features]))
        models[name] = features
    results = {'matching': 'same-frame same-class projected 3D box to camera box; greedy one-to-one IoU >= 0.1',
        'train_median_fy_height_product_m': prior, 'matched_objects': len(data),
        'learned_depth_models': 'HistGradientBoosting on GT camera boxes; causal track velocity uses GT camera_object_id; oracle diagnostic, not deployable detector inference',
        'bins': {}}
    for low, high in ((0,2),(2,5),(5,10)):
        results['bins'][f'{low}_{high}m'] = {}
        for split in ('training','validation'):
            part = data[(data.split == split) & (data.depth > low) & (data.depth <= high)]
            errors = np.abs(part.estimated_depth - part.depth)
            results['bins'][f'{low}_{high}m'][split] = {'count': len(part),
                'median_true_depth_m': float(part.depth.median()) if len(part) else None,
                'median_pixel_height': float(part.pixel_height.median()) if len(part) else None,
                'median_depth_abs_error_m': float(errors.median()) if len(part) else None,
                'median_depth_relative_abs_error': float((errors / part.depth).median()) if len(part) else None}
            if split == 'validation':
                for model_name in models:
                    predicted = part[f'{model_name}_depth']
                    model_errors = np.abs(predicted - part.depth)
                    results['bins'][f'{low}_{high}m'][split][model_name] = {
                        'median_depth_abs_error_m': float(model_errors.median()) if len(part) else None,
                        'median_depth_relative_abs_error': float((model_errors / part.depth).median()) if len(part) else None,
                        'mean_depth_abs_error_m': float(model_errors.mean()) if len(part) else None}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
