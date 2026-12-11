#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

from train_waymo_trajectory_repair import RepairGRU

ROOT = Path(os.environ.get('WAYMO_SOURCE_ROOT', '/data2/sh224764/waymo_perception_v2/derived/front_near'))
DATA = Path(os.environ.get('WAYMO_MONOCON_DATA_ROOT',
    '/data2/sh224764/waymo_perception_v2/derived/front_near/research/monocon_waymo'))
AXIS = np.array([[0.0, -1.0, 0.0, 0.0],
                 [0.0, 0.0, -1.0, 0.0],
                 [1.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 1.0]])


def iou2d(first: np.ndarray, second: np.ndarray) -> float:
    left = np.maximum(first[:2], second[:2])
    right = np.minimum(first[2:], second[2:])
    intersection = np.prod(np.maximum(right - left, 0.0))
    area_first = np.prod(np.maximum(first[2:] - first[:2], 0.0))
    area_second = np.prod(np.maximum(second[2:] - second[:2], 0.0))
    union = area_first + area_second - intersection
    return float(intersection / union) if union > 0 else 0.0


def project_kitti_box(location: np.ndarray, dimensions: np.ndarray, yaw: float,
                      projection: np.ndarray) -> np.ndarray:
    height, width, length = map(float, dimensions)
    corners = np.array([
        [-length / 2, 0, -width / 2], [-length / 2, 0, width / 2],
        [length / 2, 0, width / 2], [length / 2, 0, -width / 2],
        [-length / 2, -height, -width / 2], [-length / 2, -height, width / 2],
        [length / 2, -height, width / 2], [length / 2, -height, -width / 2],
    ], dtype=float)
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
    corners = corners @ rotation.T + np.asarray(location, dtype=float)
    valid = corners[:, 2] > 0.1
    if not valid.any():
        return np.zeros(4, dtype=float)
    projected = corners[valid] @ projection[:, :3].T + projection[:, 3]
    pixels = projected[:, :2] / projected[:, 2:3]
    return np.array([np.clip(pixels[:, 0].min(), 0, 1920),
                     np.clip(pixels[:, 1].min(), 0, 1280),
                     np.clip(pixels[:, 0].max(), 0, 1920),
                     np.clip(pixels[:, 1].max(), 0, 1280)])


def predicted_bbox(track: dict, ordinal: int) -> np.ndarray:
    last = track['observations'][-1]
    if len(track['observations']) < 2:
        return last['bbox']
    previous = track['observations'][-2]
    span = last['ordinal'] - previous['ordinal']
    velocity = (last['bbox'] - previous['bbox']) / max(span, 1)
    return last['bbox'] + velocity * (ordinal - last['ordinal'])


def load_vehicle_transforms(rows: list[dict]) -> dict[str, np.ndarray]:
    by_segment = {}
    by_frame = {}
    for row in rows:
        segment = row['segment']
        if segment not in by_segment:
            calibration_path = (ROOT / f"camera_calibration/{row['split']}/{segment}.parquet"
                                if (ROOT / 'segments.csv').is_file() else
                                ROOT / f"final/perception/camera_calibration/{segment}.parquet")
            calib = pd.read_parquet(
                calibration_path,
                columns=['key.camera_name', '[CameraCalibrationComponent].extrinsic.transform'])
            camera_to_vehicle = np.asarray(calib.loc[
                calib['key.camera_name'] == 1,
                '[CameraCalibrationComponent].extrinsic.transform'].iloc[0], dtype=float).reshape(4, 4)
            by_segment[segment] = camera_to_vehicle @ np.linalg.inv(AXIS)
        by_frame[(segment, row['sample_id'])] = by_segment[segment]
    return by_frame


def make_tracks(frames: list[dict], indices: list[int], timestamps: list[int],
                max_gap: int) -> list[dict]:
    tracks = []
    active = []
    for ordinal, frame_index in enumerate(indices):
        frame = frames[frame_index]
        names = frame['name']
        boxes = np.asarray(frame.get('bbox', np.zeros((len(names), 4))), dtype=float).reshape(-1, 4)
        detections = [{'index': index, 'name': str(names[index]), 'bbox': boxes[index].astype(float),
                       'location': np.asarray(frame['location'][index], dtype=float),
                       'dimensions': np.asarray(frame['dimensions'][index], dtype=float),
                       'yaw': float(frame['rotation_y'][index]), 'score': float(frame['score'][index]),
                       'ordinal': ordinal, 'frame_index': frame_index,
                       'timestamp': timestamps[ordinal]}
                      for index in range(len(names))]
        candidates = [track for track in active
                      if ordinal - track['observations'][-1]['ordinal'] <= max_gap + 1]
        cost = np.full((len(candidates), len(detections)), 1e6, dtype=float)
        for row, track in enumerate(candidates):
            expected = predicted_bbox(track, ordinal)
            center_expected = (expected[:2] + expected[2:]) / 2
            diagonal = max(float(np.linalg.norm(expected[2:] - expected[:2])), 1.0)
            area_expected = max(float(np.prod(np.maximum(expected[2:] - expected[:2], 0.0))), 1.0)
            for column, detection in enumerate(detections):
                if track['name'] != detection['name']:
                    continue
                box = detection['bbox']
                center = (box[:2] + box[2:]) / 2
                distance = float(np.linalg.norm(center - center_expected) / diagonal)
                area = max(float(np.prod(np.maximum(box[2:] - box[:2], 0.0))), 1.0)
                area_ratio = area / area_expected
                overlap = iou2d(expected, box)
                if overlap < 0.03 and (distance > 0.35 or not 0.4 <= area_ratio <= 2.5):
                    continue
                cost[row, column] = 1.0 - overlap + 0.25 * distance + 0.05 * abs(np.log(area_ratio))
        matched_detections = set()
        if cost.size:
            rows, columns = linear_sum_assignment(cost)
            for row, column in zip(rows, columns):
                if cost[row, column] >= 1e5:
                    continue
                candidates[row]['observations'].append(detections[column])
                matched_detections.add(column)
        for column, detection in enumerate(detections):
            if column not in matched_detections:
                track = {'name': detection['name'], 'observations': [detection]}
                tracks.append(track)
                active.append(track)
        active = [track for track in active
                  if ordinal - track['observations'][-1]['ordinal'] <= max_gap + 1]
    return tracks


def interpolate_angle(first: float, second: float, alpha: float) -> float:
    delta = np.arctan2(np.sin(second - first), np.cos(second - first))
    return float(first + alpha * delta)


def append_box(frame: dict, name: str, bbox: np.ndarray, location: np.ndarray,
               dimensions: np.ndarray, yaw: float, score: float) -> None:
    frame['name'] = np.append(frame['name'], name)
    frame['bbox'] = np.concatenate([np.asarray(frame['bbox']).reshape(-1, 4), bbox.reshape(1, 4)])
    frame['location'] = np.concatenate([np.asarray(frame['location']).reshape(-1, 3), location.reshape(1, 3)])
    frame['dimensions'] = np.concatenate([
        np.asarray(frame['dimensions']).reshape(-1, 3), dimensions.reshape(1, 3)])
    frame['rotation_y'] = np.append(frame['rotation_y'], yaw)
    frame['score'] = np.append(frame['score'], score)
    if 'alpha' in frame:
        frame['alpha'] = np.append(frame['alpha'], yaw - np.arctan2(location[0], location[2]))
    if 'truncated' in frame:
        frame['truncated'] = np.append(frame['truncated'], 0.0)
    if 'occluded' in frame:
        frame['occluded'] = np.append(frame['occluded'], 0)
    if 'sample_idx' in frame:
        sample = frame['sample_idx'][0] if len(frame['sample_idx']) else 0
        frame['sample_idx'] = np.append(frame['sample_idx'], sample)


def trajectory_repair_state(track: dict, left: dict, right: dict, frame_count: int,
                            max_gap: int, model_bundle: dict) -> np.ndarray | None:
    window = int(model_bundle['window'])
    earliest_start = right['ordinal'] - (window - 3)
    latest_start = min(left['ordinal'] - 3, frame_count - window)
    candidates = [observation['ordinal'] for observation in track['observations']
                  if earliest_start <= observation['ordinal'] <= latest_start]
    if not candidates:
        return None
    start = max(candidates)
    end = start + window
    left_index, right_index = left['ordinal'] - start, right['ordinal'] - start
    if left_index < 3 or right_index > window - 3:
        return None

    state_by_ordinal = {}
    for observation in track['observations']:
        if start <= observation['ordinal'] < end:
            state_by_ordinal[observation['ordinal'] - start] = np.array([
                *observation['location'],
                *np.log(np.maximum(observation['dimensions'], 1e-3)),
                np.sin(observation['yaw']), np.cos(observation['yaw']),
            ], dtype=np.float32)
    if left_index not in state_by_ordinal or right_index not in state_by_ordinal:
        return None

    observed_raw = np.zeros((window, 8), dtype=np.float32)
    mask = np.zeros(window, dtype=np.float32)
    for index, state in state_by_ordinal.items():
        observed_raw[index] = state
        mask[index] = 1.0
    observed_indices = np.flatnonzero(mask)
    origin = observed_raw[observed_indices[0], :3].copy()
    observed_raw[observed_indices, :3] -= origin

    baseline_raw = observed_raw.copy()
    missing = np.flatnonzero(mask == 0)
    if len(missing):
        for index in missing:
            previous = observed_indices[observed_indices < index]
            following = observed_indices[observed_indices > index]
            if len(previous) and len(following):
                first, last = previous[-1], following[0]
                if last - first - 1 <= max_gap:
                    alpha = (index - first) / (last - first)
                    baseline_raw[index] = observed_raw[first] * (1 - alpha) + observed_raw[last] * alpha
            elif len(previous):
                baseline_raw[index] = observed_raw[previous[-1]]
            elif len(following):
                baseline_raw[index] = observed_raw[following[0]]

    mean, std = model_bundle['mean'], model_bundle['std']
    observed = (observed_raw - mean) / std
    observed[mask == 0] = 0.0
    baseline = (baseline_raw - mean) / std
    device = model_bundle['device']
    with torch.inference_mode():
        generated = model_bundle['model'](
            torch.from_numpy(observed[None]).to(device),
            torch.from_numpy(mask[None]).to(device),
            torch.from_numpy(baseline[None]).to(device),
        )[0].cpu().numpy() * std + mean
    generated[:, :3] += origin
    return generated[left_index + 1:right_index]


def trajectory_forecast_tail(track: dict, last: dict, frame_count: int,
                             max_gap: int, model_bundle: dict) -> np.ndarray | None:
    window = int(model_bundle['window'])
    horizon_cap = min(max_gap, int(model_bundle['max_horizon']))
    minimum_context = window - horizon_cap
    latest_start = last['ordinal'] - minimum_context + 1
    earliest_start = last['ordinal'] - window + 1
    starts = [item['ordinal'] for item in track['observations']
              if earliest_start <= item['ordinal'] <= latest_start]
    if not starts:
        return None
    start = max(starts)
    context = last['ordinal'] - start + 1
    horizon = min(horizon_cap, window - context, frame_count - last['ordinal'] - 1)
    if context < minimum_context or context >= window or horizon < 1:
        return None

    observations = {item['ordinal'] - start: item for item in track['observations']
                    if start <= item['ordinal'] <= last['ordinal']}
    if len(observations) != context or 0 not in observations or context - 1 not in observations:
        return None
    ordered = [observations[index] for index in range(context)]
    if len(ordered) < 2:
        return None
    raw = np.zeros((window, 8), dtype=np.float32)
    for index, item in enumerate(ordered):
        raw[index] = np.array([
            *item['location'], *np.log(np.maximum(item['dimensions'], 1e-3)),
            np.sin(item['yaw']), np.cos(item['yaw']),
        ], dtype=np.float32)
    origin = raw[0, :3].copy()
    raw[:context, :3] -= origin
    mean, std = model_bundle['mean'], model_bundle['std']
    normalized = (raw[:context] - mean) / std
    velocity = (normalized[-1] - normalized[-2]) / max(
        ordered[-1]['ordinal'] - ordered[-2]['ordinal'], 1)
    observed = np.zeros((window, 8), dtype=np.float32)
    observed[:context] = normalized
    mask = np.zeros(window, dtype=np.float32)
    mask[:context] = 1.0
    baseline = np.zeros_like(observed)
    baseline[:context] = normalized
    for offset in range(1, window - context + 1):
        baseline[context + offset - 1] = normalized[-1] + velocity * offset
    device = model_bundle['device']
    with torch.inference_mode():
        generated = model_bundle['model'](
            torch.from_numpy(observed[None]).to(device),
            torch.from_numpy(mask[None]).to(device),
            torch.from_numpy(baseline[None]).to(device),
        )[0].cpu().numpy() * std + mean
    generated[:, :3] += origin
    return generated[context:context + horizon]


def repair(predictions: dict, rows: list[dict], max_gap: int,
           score_decay: float, extrapolate_tail: bool,
           model_bundle: dict | None = None,
           ungated_tail: bool = False,
           forecast_bundle: dict | None = None,
           forecast_center_only: bool = False,
           repair_internal_gaps: bool = True) -> dict:
    if len(rows) != len(predictions['img_bbox']):
        raise ValueError(f'prediction frames ({len(predictions["img_bbox"])}) do not match rows ({len(rows)})')
    frame_index = {(row['segment'], row['sample_id']): index for index, row in enumerate(rows)}
    transforms = load_vehicle_transforms(rows)
    by_segment = defaultdict(list)
    for row in rows:
        by_segment[row['segment']].append(row)
    additions = defaultdict(list)
    summary = {'segments': len(by_segment), 'tracks': 0, 'candidate_gaps': 0,
               'added_boxes': 0, 'suppressed_duplicate_boxes': 0,
               'trajectory_model_gaps': 0, 'linear_fallback_gaps': 0,
               'tail_2d_supported_boxes': 0, 'tail_unconditional_boxes': 0,
               'tail_gru_tracks': 0, 'tail_gru_fallback_tracks': 0,
               'added_by_vehicle_x_bin': {'0_5m': 0, '5_10m': 0, '10m_plus': 0}}
    frames = predictions['img_bbox']
    frames_2d = predictions.get('img_bbox2d', [{} for _ in frames])
    for segment_rows in by_segment.values():
        segment_rows.sort(key=lambda row: row['timestamp_micros'])
        indices = [frame_index[(row['segment'], row['sample_id'])] for row in segment_rows]
        timestamps = [int(row['timestamp_micros']) for row in segment_rows]
        calib_values = None
        calib_path = DATA / f"{segment_rows[0]['split']}/calib" / f"{segment_rows[0]['sample_id']}.txt"
        for line in calib_path.read_text().splitlines():
            if line.startswith('P2:'):
                calib_values = np.asarray(list(map(float, line.split()[1:])), dtype=float).reshape(3, 4)
                break
        if calib_values is None:
            raise RuntimeError(f'missing P2 projection matrix for {segment_rows[0]["sample_id"]}')
        for frame_index_value in indices:
            frame = frames[frame_index_value]
            names = frame['name']
            boxes = np.asarray(frame.get('bbox', [])).reshape(-1, 4)
            if 'bbox' not in frame or len(boxes) != len(names):
                frame['bbox'] = np.asarray([
                    project_kitti_box(frame['location'][box_index], frame['dimensions'][box_index],
                                      frame['rotation_y'][box_index], calib_values)
                    for box_index in range(len(names))
                ], dtype=float).reshape(-1, 4)
        tracks = make_tracks(frames, indices, timestamps, max_gap)
        summary['tracks'] += len(tracks)
        for track in tracks:
            observations = track['observations']
            if len(observations) < 2:
                continue
            for left, right in zip(observations, observations[1:]):
                gap = right['ordinal'] - left['ordinal'] - 1
                if not repair_internal_gaps or gap < 1 or gap > max_gap:
                    continue
                summary['candidate_gaps'] += 1
                dt = right['timestamp'] - left['timestamp']
                if dt <= 0:
                    continue
                generated_states = None
                if model_bundle is not None:
                    generated_states = trajectory_repair_state(
                        track, left, right, len(segment_rows), max_gap, model_bundle)
                    if generated_states is None or len(generated_states) != gap:
                        summary['linear_fallback_gaps'] += 1
                    else:
                        summary['trajectory_model_gaps'] += 1
                for offset in range(1, gap + 1):
                    alpha = (timestamps[left['ordinal'] + offset] - left['timestamp']) / dt
                    bbox = (1 - alpha) * left['bbox'] + alpha * right['bbox']
                    frame_id = segment_rows[left['ordinal'] + offset]['sample_id']
                    frame_key = (segment_rows[left['ordinal'] + offset]['segment'], frame_id)
                    global_index = frame_index[frame_key]
                    target_frame = frames[global_index]
                    existing_boxes = np.asarray(target_frame.get('bbox', [])).reshape(-1, 4)
                    existing_names = target_frame['name']
                    if any(str(name) == track['name'] and iou2d(bbox, existing_boxes[j]) > 0.3
                           for j, name in enumerate(existing_names)):
                        summary['suppressed_duplicate_boxes'] += 1
                        continue
                    if generated_states is not None and len(generated_states) == gap:
                        state = generated_states[offset - 1]
                        location = state[:3]
                        dimensions = np.exp(np.clip(state[3:6], -3.0, 3.0))
                        yaw = float(np.arctan2(state[6], state[7]))
                    else:
                        location = (1 - alpha) * left['location'] + alpha * right['location']
                        dimensions = (1 - alpha) * left['dimensions'] + alpha * right['dimensions']
                        yaw = interpolate_angle(left['yaw'], right['yaw'], alpha)
                    vehicle_x = float((transforms[frame_key] @ np.append(location, 1.0))[0])
                    if not 0.0 < vehicle_x < 10.0:
                        continue
                    confidence = min(left['score'], right['score']) * np.exp(-score_decay * gap)
                    additions[global_index].append((track['name'], bbox, location, dimensions, yaw, confidence))
                    summary['added_boxes'] += 1
                    bin_name = '0_5m' if vehicle_x < 5 else '5_10m'
                    summary['added_by_vehicle_x_bin'][bin_name] += 1
            if extrapolate_tail:
                last = observations[-1]
                previous = observations[-2] if len(observations) > 1 else None
                if previous is not None:
                    span = last['ordinal'] - previous['ordinal']
                    location_velocity = (last['location'] - previous['location']) / max(span, 1)
                    yaw_velocity = np.arctan2(np.sin(last['yaw'] - previous['yaw']),
                                              np.cos(last['yaw'] - previous['yaw'])) / max(span, 1)
                    bbox_velocity = (last['bbox'] - previous['bbox']) / max(span, 1)
                else:
                    location_velocity = np.zeros(3)
                    yaw_velocity = 0.0
                    bbox_velocity = np.zeros(4)
                bbox_history = [(last['ordinal'], last['bbox'])]
                for offset in range(1, max_gap + 1):
                    ordinal = last['ordinal'] + offset
                    if ordinal >= len(segment_rows):
                        break
                    frame_id = segment_rows[ordinal]['sample_id']
                    global_index = frame_index[(segment_rows[ordinal]['segment'], frame_id)]
                    target_frame = frames[global_index]
                    location = last['location'] + location_velocity * offset
                    vehicle_x = float((transforms[(segment_rows[ordinal]['segment'], frame_id)] @ np.append(location, 1.0))[0])
                    if vehicle_x <= 0:
                        break
                    if bbox_history:
                        last_ordinal, last_bbox = bbox_history[-1]
                        if len(bbox_history) > 1:
                            prev_ordinal, prev_bbox = bbox_history[-2]
                            velocity_2d = (last_bbox - prev_bbox) / max(last_ordinal - prev_ordinal, 1)
                        else:
                            velocity_2d = bbox_velocity
                        expected_bbox = last_bbox + velocity_2d * (ordinal - last_ordinal)
                    else:
                        expected_bbox = last['bbox'] + bbox_velocity * offset
                    two_d = frames_2d[global_index]
                    candidate_indices = [j for j, name in enumerate(two_d.get('name', []))
                                         if str(name) == track['name']]
                    if not candidate_indices:
                        break
                    candidate_ious = [(iou2d(expected_bbox, np.asarray(two_d['bbox'][j], dtype=float)), j)
                                      for j in candidate_indices]
                    best_iou, best_index = max(candidate_ious)
                    if best_iou < 0.1:
                        break
                    supported_bbox = np.asarray(two_d['bbox'][best_index], dtype=float)
                    existing_boxes = np.asarray(target_frame.get('bbox', [])).reshape(-1, 4)
                    if any(str(name) == track['name'] and iou2d(supported_bbox, existing_boxes[j]) > 0.3
                           for j, name in enumerate(target_frame['name'])):
                        bbox_history.append((ordinal, supported_bbox))
                        continue
                    if vehicle_x >= 10.0:
                        bbox_history.append((ordinal, supported_bbox))
                        continue
                    alpha = (ordinal - last['ordinal'])
                    dimensions = last['dimensions'].copy()
                    yaw = last['yaw'] + yaw_velocity * alpha
                    confidence_2d = float(two_d['score'][best_index])
                    confidence = min(last['score'], confidence_2d) * np.exp(-score_decay * offset)
                    additions[global_index].append((track['name'], supported_bbox, location,
                                                    dimensions, yaw, confidence))
                    summary['added_boxes'] += 1
                    summary['tail_2d_supported_boxes'] += 1
                    bin_name = '0_5m' if vehicle_x < 5 else '5_10m'
                    summary['added_by_vehicle_x_bin'][bin_name] += 1
                    bbox_history.append((ordinal, supported_bbox))
            elif ungated_tail and len(observations) >= 3:
                for observation_index, last in enumerate(observations):
                    next_ordinal = (observations[observation_index + 1]['ordinal']
                                    if observation_index + 1 < len(observations)
                                    else len(segment_rows))
                    horizon = min(max_gap, next_ordinal - last['ordinal'] - 1)
                    history = observations[max(0, observation_index - 4):observation_index + 1]
                    if horizon < 1 or len(history) < 3:
                        continue
                    spans = np.diff([item['ordinal'] for item in history]).astype(float)
                    location_steps = np.diff([item['location'] for item in history], axis=0)
                    bbox_steps = np.diff([item['bbox'] for item in history], axis=0)
                    location_velocity = np.median(location_steps / spans[:, None], axis=0)
                    bbox_velocity = np.median(bbox_steps / spans[:, None], axis=0)
                    yaw_steps = [np.arctan2(np.sin(second['yaw'] - first['yaw']),
                                            np.cos(second['yaw'] - first['yaw'])) / span
                                 for first, second, span in zip(history, history[1:], spans)]
                    yaw_velocity = float(np.median(yaw_steps))
                    last_frame = segment_rows[last['ordinal']]
                    last_frame_key = (last_frame['segment'], last_frame['sample_id'])
                    last_vehicle_x = float((transforms[last_frame_key]
                                             @ np.append(last['location'], 1.0))[0])
                    history_vehicle_x = [float((transforms[(segment_rows[item['ordinal']]['segment'],
                                                            segment_rows[item['ordinal']]['sample_id'])]
                                                @ np.append(item['location'], 1.0))[0])
                                         for item in history]
                    vehicle_velocity = float(np.median(np.diff(history_vehicle_x) / spans))
                    if vehicle_velocity >= -0.02:
                        continue
                    forecast_states = None
                    if forecast_bundle is not None:
                        prefix_track = {'observations': observations[:observation_index + 1]}
                        forecast_states = trajectory_forecast_tail(
                            prefix_track, last, len(segment_rows), max_gap, forecast_bundle)
                        if forecast_states is None:
                            summary['tail_gru_fallback_tracks'] += 1
                        else:
                            summary['tail_gru_tracks'] += 1
                    for offset in range(1, horizon + 1):
                        ordinal = last['ordinal'] + offset
                        row = segment_rows[ordinal]
                        global_index = frame_index[(row['segment'], row['sample_id'])]
                        if forecast_states is not None and offset <= len(forecast_states):
                            state = forecast_states[offset - 1]
                            location = state[:3]
                            if forecast_center_only:
                                dimensions = last['dimensions'].copy()
                                yaw = last['yaw'] + yaw_velocity * offset
                            else:
                                dimensions = np.exp(np.clip(state[3:6], -3.0, 3.0))
                                yaw = float(np.arctan2(state[6], state[7]))
                        else:
                            location = last['location'] + location_velocity * offset
                            dimensions = last['dimensions'].copy()
                            yaw = last['yaw'] + yaw_velocity * offset
                        vehicle_x = float((transforms[(row['segment'], row['sample_id'])]
                                           @ np.append(location, 1.0))[0])
                        if vehicle_x <= 0 or vehicle_x >= last_vehicle_x + 0.05:
                            break
                        if vehicle_x >= 10.0:
                            continue
                        bbox = last['bbox'] + bbox_velocity * offset
                        bbox[[0, 2]] = np.clip(bbox[[0, 2]], 0.0, 1920.0)
                        bbox[[1, 3]] = np.clip(bbox[[1, 3]], 0.0, 1280.0)
                        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                            break
                        target_frame = frames[global_index]
                        existing_boxes = np.asarray(target_frame.get('bbox', [])).reshape(-1, 4)
                        if any(str(name) == track['name'] and iou2d(bbox, existing_boxes[index]) > 0.3
                               for index, name in enumerate(target_frame['name'])):
                            continue
                        if any(pending[0] == track['name'] and iou2d(bbox, pending[1]) > 0.3
                               for pending in additions[global_index]):
                            continue
                        confidence = min(last['score'], history[-2]['score']) * np.exp(-score_decay * offset)
                        if confidence < 0.05:
                            break
                        additions[global_index].append((track['name'], bbox.copy(), location,
                                                        dimensions, yaw, confidence))
                        summary['added_boxes'] += 1
                        summary['tail_unconditional_boxes'] += 1
                        summary['added_by_vehicle_x_bin']['0_5m' if vehicle_x < 5 else '5_10m'] += 1
    for index, boxes in additions.items():
        for box in boxes:
            append_box(frames[index], *box)
    summary['input_boxes'] = sum(len(frame['name']) for frame in frames) - summary['added_boxes']
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-gap', type=int, default=3)
    parser.add_argument('--score-decay', type=float, default=0.2)
    tail_group = parser.add_mutually_exclusive_group()
    tail_group.add_argument('--extrapolate-tail', action='store_true')
    tail_group.add_argument('--tail-without-2d', action='store_true')
    parser.add_argument('--trajectory-checkpoint', type=Path)
    parser.add_argument('--forecast-checkpoint', type=Path)
    parser.add_argument('--forecast-center-only', action='store_true')
    parser.add_argument('--segments', type=Path,
                        help='Text file of segment IDs; defaults to original validation segments')
    args = parser.parse_args()
    if args.max_gap < 1:
        raise ValueError('--max-gap must be positive')
    manifest = [row for row in map(json.loads, (DATA / 'frame_manifest.jsonl').read_text().splitlines())]
    if args.segments:
        selected_segments = set(args.segments.read_text().splitlines())
        rows = [row for row in manifest if row['segment'] in selected_segments]
        if {row['segment'] for row in rows} != selected_segments:
            raise ValueError('Segment list and frame manifest do not match')
    else:
        rows = [row for row in manifest if row['split'] == 'validation']
    with args.predictions.open('rb') as stream:
        predictions = pickle.load(stream)
    model_bundle = None
    if args.trajectory_checkpoint:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(args.trajectory_checkpoint, map_location=device, weights_only=False)
        model = RepairGRU().to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        model_bundle = {
            'model': model, 'device': device,
            'mean': np.asarray(checkpoint['mean'], dtype=np.float32),
            'std': np.asarray(checkpoint['std'], dtype=np.float32),
            'window': int(checkpoint['window']),
        }
    forecast_bundle = None
    if args.forecast_checkpoint:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(args.forecast_checkpoint, map_location=device, weights_only=False)
        model = RepairGRU().to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        forecast_bundle = {
            'model': model, 'device': device,
            'mean': np.asarray(checkpoint['mean'], dtype=np.float32),
            'std': np.asarray(checkpoint['std'], dtype=np.float32),
            'window': int(checkpoint['window']),
            'max_horizon': int(checkpoint['max_horizon']),
        }
    summary = repair(predictions, rows, args.max_gap, args.score_decay,
                     args.extrapolate_tail, model_bundle, args.tail_without_2d,
                     forecast_bundle, args.forecast_center_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        pickle.dump(predictions, stream, protocol=pickle.HIGHEST_PROTOCOL)
    args.output.with_suffix('.json').write_text(json.dumps({
        'input_predictions': str(args.predictions), 'output_predictions': str(args.output),
        'method': ('same-class 2D IoU association; camera-space GRU state generation with '
                   'linear fallback' if model_bundle is not None else
                   'same-class 2D IoU association; short-gap camera-coordinate linear 3D box interpolation'),
        'inputs': 'monocular detector boxes, per-segment camera extrinsic, frame timestamps; no Waymo poses or GT labels',
        'max_gap_frames': args.max_gap, 'score_decay_per_gap_frame': args.score_decay,
        'tail_extrapolation_gated_by_2d': args.extrapolate_tail,
        'tail_extrapolation_without_2d': args.tail_without_2d,
        'tail_forecast_checkpoint': str(args.forecast_checkpoint) if args.forecast_checkpoint else None,
        'tail_forecast_center_only': args.forecast_center_only,
        'summary': summary,
    }, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    if iou2d(np.array([0, 0, 2, 2]), np.array([0, 0, 2, 2])) != 1.0:
        raise RuntimeError('2D IoU sanity check failed')
    if abs(interpolate_angle(np.deg2rad(179), np.deg2rad(-179), 0.5) - np.pi) > 1e-6:
        raise RuntimeError('angle interpolation sanity check failed')
    main()
