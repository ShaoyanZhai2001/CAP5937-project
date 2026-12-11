#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from diagnose_pred2d_temporal_depth import MOTION, STATIC, add_causal_features, box_iou


ROOT = Path('/data2/sh224764/waymo_perception_v2/derived/front_near')
KITTI = ROOT / 'research/monocon_waymo'
RESULTS = ROOT / 'research/results/monocon_pred2d_depth'


def make_features(frames: list[dict], frame_ids: list[str], manifest: list[dict]) -> dict[int, pd.DataFrame]:
    rows = []
    focal_by_segment = {}
    for frame_index, (frame, frame_id, info) in enumerate(zip(frames, frame_ids, manifest)):
        segment = info['segment']
        if segment not in focal_by_segment:
            calib = (KITTI / f"validation/calib/{frame_id}.txt").read_text().splitlines()
            focal_by_segment[segment] = float(next(line for line in calib if line.startswith('P2:')).split()[6])
        for detection_index, (name, bbox, score) in enumerate(zip(frame['name'], frame['bbox'], frame['score'])):
            if str(name) != 'Car':
                continue
            x1, y1, x2, y2 = map(float, bbox)
            width, height = x2-x1, y2-y1
            if width <= 1 or height <= 1:
                continue
            rows.append({'segment': segment, 'sample_id': int(frame_id),
                         'frame_index': frame_index, 'detection_index': detection_index,
                         'bbox_width': width, 'bbox_height': height,
                         'center_x': (x1+x2)/2/1920, 'center_y': (y1+y2)/2/1280,
                         'aspect': width/height, 'score': float(score), 'fy': focal_by_segment[segment],
                         'image_width': 1920, 'image_height': 1280})
    detections = pd.DataFrame(rows)
    if detections.empty:
        raise RuntimeError('No Car 2D detections')
    detections = add_causal_features(detections)
    return {int(frame): group for frame, group in detections.groupby('frame_index', sort=False)}


def run(args: argparse.Namespace) -> None:
    with args.predictions.open('rb') as stream:
        prediction = pickle.load(stream)
    frames_3d, frames_2d = prediction['img_bbox'], prediction['img_bbox2d']
    frame_ids = (KITTI / 'ImageSets/val.txt').read_text().splitlines()
    manifest = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()
                if json.loads(line)['split'] == 'validation']
    if not (len(frames_3d) == len(frames_2d) == len(frame_ids) == len(manifest)):
        raise RuntimeError('Validation frame alignment mismatch')
    grouped = make_features(frames_2d, frame_ids, manifest)
    with args.model.open('rb') as stream:
        bundle = pickle.load(stream)
    model, features = bundle['model'], bundle['features']
    calibration_by_segment = {}
    output = []
    changed = 0
    for frame_index, (frame3, frame2) in enumerate(zip(frames_3d, frames_2d)):
        original = {key: np.asarray(value).copy() for key, value in frame3.items()}
        dets = grouped.get(frame_index)
        if dets is not None:
            depths = np.exp(model.predict(dets[features]))
            boxes2 = np.asarray(frame2['bbox'], dtype=float).reshape(-1, 4)
            car2 = [(index, boxes2[index]) for index, name in enumerate(frame2['name'])
                    if str(name) == 'Car']
            car3 = [index for index, name in enumerate(frame3['name']) if str(name) == 'Car']
            cost = np.full((len(dets), len(car3)), 1e6, dtype=float)
            det_rows = list(dets.itertuples())
            for row, item in enumerate(det_rows):
                box = np.array([item.center_x*1920-item.bbox_width/2,
                                item.center_y*1280-item.bbox_height/2,
                                item.center_x*1920+item.bbox_width/2,
                                item.center_y*1280+item.bbox_height/2])
                for column, idx3 in enumerate(car3):
                    cost[row, column] = 1.0 - box_iou(box, np.asarray(frame3['bbox'][idx3], dtype=float))
            rows_idx, cols_idx = linear_sum_assignment(cost) if cost.size else ([], [])
            segment = manifest[frame_index]['segment']
            if segment not in calibration_by_segment:
                calibration_by_segment[segment] = np.asarray([
                    float(value) for line in (KITTI / f"validation/calib/{frame_ids[frame_index]}.txt").read_text().splitlines()
                    if line.startswith('P2:') for value in line.split()[1:]]).reshape(3, 4)
            p2 = calibration_by_segment[segment]
            for row, column in zip(rows_idx, cols_idx):
                if cost[row, column] > 0.75:
                    continue
                idx3 = car3[column]
                item = det_rows[row]
                depth = float(depths[row])
                center_u = (item.center_x * 1920)
                bottom_v = item.center_y * 1280 + item.bbox_height / 2
                original['location'][idx3] = [(center_u-p2[0,2])*depth/p2[0,0],
                                              (bottom_v-p2[1,2])*depth/p2[1,1], depth]
                changed += 1
        output.append(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        pickle.dump({'img_bbox': output}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps({'frames': len(output), 'refined_3d_boxes': changed,
                      'method': 'train-only temporal 2D depth regressor; refine matched native Car 3D boxes; keep dimensions, yaw, and score',
                      'warning': 'the diagnostic regressor is trained on GT-matched proposals; detector-level results remain to be validated'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, default=ROOT / 'research/results/monocon_zero_shot_val_verified/predictions.pkl')
    parser.add_argument('--model', type=Path, default=RESULTS / 'static_plus_track_motion_depth_model.pkl')
    parser.add_argument('--output', type=Path, default=RESULTS / 'predictions_temporal_depth_refined.pkl')
    run(parser.parse_args())
