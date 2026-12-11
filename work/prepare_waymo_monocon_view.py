#!/usr/bin/env python3
"""Materialize a KITTI-layout view of Waymo FRONT frames for MonoCon eval."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import cv2
import numpy as np
import pandas as pd

ROOT = Path('/data2/sh224764/waymo_front_500')
SOURCE_ROOT = Path(os.environ.get('WAYMO_SOURCE_ROOT', ROOT))
OUT = Path(os.environ.get('WAYMO_KITTI_OUT', ROOT / 'research/monocon_waymo'))
MIN_H, MAX_TRUNC, MAX_OCC = 25.0, 0.5, 2


def corners3d(center: np.ndarray, dims_lhw: np.ndarray, yaw: float) -> np.ndarray:
    length, height, width = dims_lhw
    corners = np.array([
        [-length/2, 0, -width/2], [-length/2, 0, width/2],
        [length/2, 0, width/2], [length/2, 0, -width/2],
        [-length/2, -height, -width/2], [-length/2, -height, width/2],
        [length/2, -height, width/2], [length/2, -height, -width/2],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return corners @ rotation.T + center


def project_bbox(corners: np.ndarray, projection: np.ndarray,
                 width: int, height: int, near_plane: float = 0.1):
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
             (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
    points = [point for point in corners if point[2] >= near_plane]
    for first, second in edges:
        a, b = corners[first], corners[second]
        if (a[2] < near_plane <= b[2]) or (b[2] < near_plane <= a[2]):
            ratio = (near_plane - a[2]) / (b[2] - a[2])
            points.append(a + ratio * (b - a))
    if not points:
        return None
    points = np.asarray(points)
    homogeneous = points @ projection.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    raw = np.array([pixels[:, 0].min(), pixels[:, 1].min(),
                    pixels[:, 0].max(), pixels[:, 1].max()])
    clipped = np.array([np.clip(raw[0], 0, width - 1), np.clip(raw[1], 0, height - 1),
                        np.clip(raw[2], 0, width - 1), np.clip(raw[3], 0, height - 1)])
    raw_area = max(0.0, raw[2] - raw[0]) * max(0.0, raw[3] - raw[1])
    clipped_area = max(0.0, clipped[2] - clipped[0]) * max(0.0, clipped[3] - clipped[1])
    truncation = 1.0 - clipped_area / raw_area if raw_area > 0 else 1.0
    return clipped, float(np.clip(truncation, 0.0, 1.0))


def main() -> None:
    for split in ('training', 'validation'):
        for leaf in ('image_2', 'calib', 'label_2'):
            (OUT / split / leaf).mkdir(parents=True, exist_ok=True)
    image_sets = OUT / 'ImageSets'
    image_sets.mkdir(parents=True, exist_ok=True)
    subset_manifest = SOURCE_ROOT / 'segments.csv'
    is_front_subset = subset_manifest.is_file()
    manifest = list(csv.DictReader((subset_manifest if is_front_subset else
                                    ROOT / 'final/manifest.csv').open()))
    counts = {}
    report = []
    for split_name, split in (('training', 'training'), ('validation', 'validation')):
        rows = [r for r in manifest if r['split'] == split]
        frame_ids = []
        for row in rows:
            segment = row['segment']
            if is_front_subset:
                image_path = SOURCE_ROOT / f'camera_image/{split}/{segment}.parquet'
                camera_path = SOURCE_ROOT / f'camera_box/{split}/{segment}.parquet'
                lidar_path = SOURCE_ROOT / f'lidar_box/{split}/{segment}.parquet'
                calib_path = SOURCE_ROOT / f'camera_calibration/{split}/{segment}.parquet'
                pose_path = SOURCE_ROOT / f'vehicle_pose/{split}/{segment}.parquet'
                video_path = SOURCE_ROOT / f'videos/{split}/{segment}.mp4'
            else:
                camera_path = ROOT / f'final/perception/camera_box/{segment}.parquet'
                lidar_path = ROOT / f'final/perception/lidar_box/{segment}.parquet'
                calib_path = ROOT / f'final/perception/camera_calibration/{segment}.parquet'
                pose_path = ROOT / f'final/perception/vehicle_pose/{segment}.parquet'
                video_path = ROOT / f'final/videos/{segment}.mp4'
            poses = pd.read_parquet(pose_path,
                                    columns=['key.frame_timestamp_micros'])
            poses = poses.sort_values('key.frame_timestamp_micros').drop_duplicates(
                'key.frame_timestamp_micros').reset_index(drop=True)
            if is_front_subset:
                image_rows = pd.read_parquet(image_path, columns=[
                    'key.frame_timestamp_micros', 'key.camera_name',
                    '[CameraImageComponent].image'])
                image_rows = image_rows[image_rows['key.camera_name'] == 1].sort_values(
                    'key.frame_timestamp_micros').reset_index(drop=True)
                frame_timestamps = image_rows['key.frame_timestamp_micros'].astype('int64').tolist()
                if frame_timestamps != poses['key.frame_timestamp_micros'].astype('int64').tolist():
                    raise RuntimeError(f'{segment}: FRONT image and vehicle-pose timestamps differ')
            else:
                image_rows = None
            lidar = pd.read_parquet(lidar_path)
            lidar = lidar[lidar['[LiDARBoxComponent].type'].isin([1, 2, 4])]
            lidar_by_timestamp = {
                int(timestamp): group.to_dict('records')
                for timestamp, group in lidar.groupby('key.frame_timestamp_micros', sort=False)
            }
            calib_rows = pd.read_parquet(calib_path)
            calib = calib_rows[calib_rows['key.camera_name'] == 1].iloc[0]
            camera_to_vehicle = np.asarray(calib['[CameraCalibrationComponent].extrinsic.transform'], dtype=np.float64).reshape(4, 4)
            vehicle_to_kitti_camera = np.array([[0.0, -1.0, 0.0, 0.0],
                                                 [0.0, 0.0, -1.0, 0.0],
                                                 [1.0, 0.0, 0.0, 0.0],
                                                 [0.0, 0.0, 0.0, 1.0]]) @ np.linalg.inv(camera_to_vehicle)
            fx = float(calib['[CameraCalibrationComponent].intrinsic.f_u'])
            fy = float(calib['[CameraCalibrationComponent].intrinsic.f_v'])
            cx = float(calib['[CameraCalibrationComponent].intrinsic.c_u'])
            cy = float(calib['[CameraCalibrationComponent].intrinsic.c_v'])
            width = int(calib['[CameraCalibrationComponent].width'])
            height = int(calib['[CameraCalibrationComponent].height'])
            p2 = np.array([[fx, 0, cx, 0], [0, fy, cy, 0], [0, 0, 1, 0]], dtype=np.float64)
            tr = np.zeros((3, 4), dtype=np.float64)
            tr[:, :3] = np.eye(3)
            calib_text = [
                'P0: ' + ' '.join(map(str, p2.ravel())),
                'P1: ' + ' '.join(map(str, p2.ravel())),
                'P2: ' + ' '.join(map(str, p2.ravel())),
                'P3: ' + ' '.join(map(str, p2.ravel())),
                'R0_rect: ' + ' '.join(map(str, np.eye(3).ravel())),
                'Tr_velo_to_cam: ' + ' '.join(map(str, tr.ravel())),
                'Tr_imu_to_velo: ' + ' '.join(map(str, tr.ravel())),
            ]
            cap = None if is_front_subset else cv2.VideoCapture(str(video_path))
            for frame_i, timestamp in enumerate(frame_timestamps):
                frame_id = f'{len(frame_ids):06d}'
                image_dst = OUT / split / 'image_2' / f'{frame_id}.png'
                if is_front_subset:
                    jpeg_dst = image_dst.with_suffix('.jpg')
                    jpeg_dst.unlink(missing_ok=True)
                    image_dst.unlink(missing_ok=True)
                    jpeg_dst.write_bytes(image_rows.iloc[frame_i]['[CameraImageComponent].image'])
                    image_dst.symlink_to(jpeg_dst.name)
                else:
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError(f'{segment}: video ended at frame {frame_i} of {len(frame_timestamps)}')
                    cv2.imwrite(str(image_dst), image)
                (OUT / split / 'calib' / f'{frame_id}.txt').write_text('\n'.join(calib_text) + '\n')
                labels = []
                for obj in lidar_by_timestamp.get(timestamp, []):
                    kind = int(obj['[LiDARBoxComponent].type'])
                    name = {1: 'Car', 2: 'Pedestrian', 4: 'Cyclist'}.get(kind)
                    if name is None:
                        continue
                    comp = '[LiDARBoxComponent].box.'
                    center_vehicle = np.array([obj[comp+'center.x'], obj[comp+'center.y'], obj[comp+'center.z'], 1.0])
                    center_cam = vehicle_to_kitti_camera @ center_vehicle
                    if center_cam[2] <= 0:
                        continue
                    length, width_box, height_box = (float(obj[comp+'size.x']), float(obj[comp+'size.y']), float(obj[comp+'size.z']))
                    yaw_vehicle = float(obj[comp+'heading'])
                    forward_cam = vehicle_to_kitti_camera[:3, :3] @ np.array([math.cos(yaw_vehicle), math.sin(yaw_vehicle), 0.0])
                    yaw_cam = math.atan2(-forward_cam[2], forward_cam[0])
                    center_bottom_vehicle = center_vehicle[:3].copy()
                    center_bottom_vehicle[2] -= height_box / 2.0
                    center_bottom = (vehicle_to_kitti_camera @ np.append(center_bottom_vehicle, 1.0))[:3]
                    corners = corners3d(center_bottom, np.array([length, height_box, width_box]), yaw_cam)
                    projected = project_bbox(corners, p2[:, :3], width, height)
                    if projected is None:
                        continue
                    bbox, truncation = projected
                    bbox = bbox.tolist()
                    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                        continue
                    bbox_h = bbox[3]-bbox[1]
                    distance = float(center_cam[2])
                    if distance <= 0.1 or distance > 80.0:
                        continue
                    occlusion = 0
                    alpha = math.atan2(-center_cam[0], center_cam[2]) + yaw_cam
                    if alpha > math.pi: alpha -= 2*math.pi
                    if alpha < -math.pi: alpha += 2*math.pi
                    labels.append((name, truncation, occlusion, alpha, bbox, height_box, width_box, length, center_bottom, yaw_cam, bbox_h))
                label_lines = []
                for name, trunc, occ, alpha, bbox, h, w, length, loc, yaw, _ in labels:
                    label_lines.append(f'{name} {trunc:.4f} {occ:d} {alpha:.6f} {bbox[0]:.3f} {bbox[1]:.3f} {bbox[2]:.3f} {bbox[3]:.3f} {h:.4f} {w:.4f} {length:.4f} {loc[0]:.4f} {loc[1]:.4f} {loc[2]:.4f} {yaw:.6f}')
                (OUT / split / 'label_2' / f'{frame_id}.txt').write_text('\n'.join(label_lines) + ('\n' if label_lines else ''))
                frame_ids.append(frame_id)
                near_count = sum(1 for lab in labels if 0.0 < lab[8][2] <= 10.0)
                report.append({'sample_id': frame_id, 'segment': segment, 'split': split,
                               'timestamp_micros': timestamp, 'label_count': len(labels),
                               'near_label_count_forward_10m': near_count,
                               'image_path': str(image_dst)})
            if cap is not None:
                ok, _ = cap.read()
                cap.release()
                if ok:
                    raise RuntimeError(f'{segment}: video has more frames than vehicle poses ({len(frame_timestamps)})')
        (image_sets / f'{"train" if split == "training" else "val"}.txt').write_text('\n'.join(frame_ids) + '\n')
        counts[split] = len(frame_ids)
    (OUT / 'frame_manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in report))
    (OUT / 'conversion_summary.json').write_text(json.dumps({
        'frames': counts, 'frame_records': len(report),
        'labeled_boxes': sum(row['label_count'] for row in report),
        'coordinate_note': 'Waymo Vehicle→FRONT Camera transform; 3D boxes projected in KITTI camera axes with near-plane clipping; labels retained for camera depth >0.1 m. Custom metrics require a camera-box projection audit and are not official Waymo AP.'}, indent=2) + '\n')
    print(json.dumps({'frames': counts, 'frame_rows': len(report)}))


if __name__ == '__main__':
    main()
