#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


ROOT = Path('/data2/sh224764/waymo_perception_v2/derived/front_near/research/results/monocon_pred2d_depth')
STATIC = ['bbox_width', 'bbox_height', 'center_x', 'center_y', 'aspect', 'score',
          'fy', 'image_width', 'image_height']
MOTION = ['velocity_center_x', 'velocity_center_y', 'velocity_log_width',
          'velocity_log_height', 'history_gap']


def box_iou(first: np.ndarray, second: np.ndarray) -> float:
    low, high = np.maximum(first[:2], second[:2]), np.minimum(first[2:], second[2:])
    intersection = float(np.prod(np.maximum(high - low, 0)))
    areas = [float(np.prod(np.maximum(box[2:] - box[:2], 0))) for box in (first, second)]
    return intersection / max(areas[0] + areas[1] - intersection, 1e-9)


def add_causal_features(data: pd.DataFrame, max_gap: int = 10) -> pd.DataFrame:
    result = data.copy()
    frames = result.sample_id.to_numpy(dtype=np.int64)
    widths, heights = result.bbox_width.to_numpy(), result.bbox_height.to_numpy()
    centers_x, centers_y = result.center_x.to_numpy(), result.center_y.to_numpy()
    image_widths, image_heights = result.image_width.to_numpy(), result.image_height.to_numpy()
    boxes = np.column_stack((centers_x*image_widths-widths/2,
                             centers_y*image_heights-heights/2,
                             centers_x*image_widths+widths/2,
                             centers_y*image_heights+heights/2))
    velocities = np.zeros((len(result), len(MOTION)), dtype=np.float64)
    result['frame'] = frames
    for _, indices in result.groupby('segment', sort=False).groups.items():
        active: list[int] = []
        for index in sorted(indices, key=lambda item: frames[item]):
            active = [old for old in active if frames[index] - frames[old] <= max_gap]
            if active:
                old_indices = np.asarray(active, dtype=int)
                low = np.maximum(boxes[old_indices, :2], boxes[index, :2])
                high = np.minimum(boxes[old_indices, 2:], boxes[index, 2:])
                intersection = np.prod(np.maximum(high - low, 0), axis=1)
                old_areas = np.maximum(widths[old_indices], 0) * np.maximum(heights[old_indices], 0)
                current_area = max(widths[index], 0) * max(heights[index], 0)
                union = old_areas + current_area - intersection
                overlaps = intersection / np.maximum(union, 1e-9)
                ratios = current_area / np.maximum(old_areas, 1.0)
                eligible = (overlaps >= 0.1) & (ratios >= 0.4) & (ratios <= 2.5)
            else:
                eligible = np.zeros(0, dtype=bool)
                overlaps = np.zeros(0, dtype=float)
                old_indices = np.zeros(0, dtype=int)
            if eligible.any():
                candidate_positions = np.flatnonzero(eligible)
                best_position = max(candidate_positions,
                                    key=lambda position: (overlaps[position], old_indices[position]))
                old = int(old_indices[best_position])
                gap = max(int(frames[index] - frames[old]), 1)
                velocities[index] = ((centers_x[index]-centers_x[old])/gap,
                    (centers_y[index]-centers_y[old])/gap,
                    np.log(widths[index]/widths[old])/gap,
                    np.log(heights[index]/heights[old])/gap, gap)
                active.remove(old)
            active.append(index)
    for column, values in zip(MOTION, velocities.T):
        result[column] = values
    return result


def main() -> None:
    train = pd.read_csv(ROOT / 'train_matched.csv')
    validation = pd.read_csv(ROOT / 'validation_matched.csv')
    train, validation = add_causal_features(train), add_causal_features(validation)
    report = {'training_matched_proposals': len(train), 'validation_matched_proposals': len(validation),
              'association': 'greedy causal 2D IoU >= 0.1, area ratio 0.4–2.5, max frame-id gap 10',
              'results': {}}
    for feature_set, features in (('static', STATIC), ('static_plus_track_motion', STATIC + MOTION)):
        model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31,
                                              l2_regularization=2.0, random_state=2026)
        model.fit(train[features], np.log(train.camera_depth))
        with (ROOT / f'{feature_set}_depth_model.pkl').open('wb') as stream:
            pickle.dump({'model': model, 'features': features}, stream,
                        protocol=pickle.HIGHEST_PROTOCOL)
        prediction = np.exp(model.predict(validation[features]))
        report['results'][feature_set] = {}
        for low, high in ((0, 2), (2, 5), (5, 10)):
            selected = (validation.forward_x > low) & (validation.forward_x <= high)
            errors = np.abs(prediction[selected] - validation.loc[selected, 'camera_depth'].to_numpy())
            report['results'][feature_set][f'{low}_{high}m'] = {
                'n': int(selected.sum()),
                'median_abs_depth_error_m': float(np.median(errors)) if len(errors) else None,
                'median_signed_depth_error_m': float(np.median(
                    prediction[selected] - validation.loc[selected, 'camera_depth'].to_numpy()))
                    if len(errors) else None,
                'history_fraction': float((validation.loc[selected, 'history_gap'] > 0).mean())
                    if len(errors) else None,
            }
    report['caveat'] = 'Diagnostic on GT-matched predicted 2D detections; association is not detector-wide inference and does not establish 3D AP.'
    output = ROOT / 'temporal_depth_diagnostic.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
