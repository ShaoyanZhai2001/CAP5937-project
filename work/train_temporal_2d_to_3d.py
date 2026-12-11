#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from diagnose_pred2d_temporal_depth import STATIC, MOTION, add_causal_features, box_iou


ROOT = Path('/data2/sh224764/waymo_perception_v2/derived/front_near')
KITTI = ROOT / 'research/monocon_waymo'
OUT = ROOT / 'research/results/temporal_2d_to_3d_close_range'
FEATURES = STATIC + MOTION
MATCHED_ROOT = ROOT / 'research/results/monocon_pred2d_depth'


def load_processed_split(split: str):
    prefix = 'train' if split == 'train' else 'validation'
    image_set = 'train' if split == 'train' else 'val'
    frame_ids = (KITTI / f'ImageSets/{image_set}.txt').read_text().splitlines()
    frame_index = {sample_id: index for index, sample_id in enumerate(frame_ids)}
    candidates = pd.read_csv(MATCHED_ROOT / f'{prefix}_candidates.csv')
    matched = pd.read_csv(MATCHED_ROOT / f'{prefix}_matched.csv')
    for table in (candidates, matched):
        table['sample_id'] = table.sample_id.astype(str).str.zfill(6)
    candidates['frame_index'] = candidates.sample_id.map(frame_index)
    if candidates.frame_index.isna().any():
        raise RuntimeError(f'{split}: candidate IDs are not in ImageSet')
    candidates['frame_index'] = candidates.frame_index.astype(int)
    candidates['bbox'] = list(np.column_stack((
        candidates.center_x*candidates.image_width-candidates.bbox_width/2,
        candidates.center_y*candidates.image_height-candidates.bbox_height/2,
        candidates.center_x*candidates.image_width+candidates.bbox_width/2,
        candidates.center_y*candidates.image_height+candidates.bbox_height/2)))
    candidates = add_causal_features(candidates)
    temporal = candidates[['segment','sample_id','detection_index'] + MOTION]
    matched = matched.merge(temporal, on=['segment','sample_id','detection_index'],
                            how='left', validate='one_to_one')
    if matched[MOTION].isna().any().any():
        raise RuntimeError(f'{split}: matched proposals missing temporal features')
    matched['target_location'] = list(np.column_stack((
        matched.target_location_x, matched.target_location_y, matched.target_location_z)))
    matched['target_dimensions'] = list(np.column_stack((
        matched.target_height, matched.target_width, matched.target_length)))
    by_frame = {int(frame): group for frame, group in candidates.groupby('frame_index', sort=False)}
    return matched, by_frame, candidates


def labels(path: Path) -> list[dict]:
    output = []
    for line in path.read_text().splitlines():
        values = line.split()
        if values[0] != 'Car':
            continue
        bbox = np.asarray(list(map(float, values[4:8])))
        dimensions = np.asarray(list(map(float, values[8:11])))
        location = np.asarray(list(map(float, values[11:14])))
        if np.all(dimensions > 0) and location[2] > 0:
            output.append({'bbox': bbox, 'dimensions': dimensions,
                           'location': location, 'yaw': float(values[14])})
    return output


def collect(split: str, prediction_path: Path) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], pd.DataFrame]:
    split_dir = 'training' if split == 'train' else 'validation'
    with prediction_path.open('rb') as stream:
        prediction = pickle.load(stream)['img_bbox2d']
    split_name = 'training' if split == 'train' else 'validation'
    frame_ids = (KITTI / f'ImageSets/{split}.txt').read_text().splitlines()
    manifest = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()
                if json.loads(line)['split'] == split_name]
    if len(prediction) != len(frame_ids) or len(manifest) != len(frame_ids):
        raise RuntimeError(f'{split}: predictions, manifest and IDs are not aligned')
    records = []
    segment_fy: dict[str, float] = {}
    for frame_index, (detections, frame_id, info) in enumerate(zip(prediction, frame_ids, manifest)):
        segment = info['segment']
        if segment not in segment_fy:
            lines = (KITTI / f'{split_dir}/calib/{frame_id}.txt').read_text().splitlines()
            segment_fy[segment] = float(next(line for line in lines if line.startswith('P2:')).split()[6])
        for detection_index, (name, bbox, score) in enumerate(zip(
                detections['name'], detections['bbox'], detections['score'])):
            if str(name) != 'Car' or float(score) < 0.05:
                continue
            x1, y1, x2, y2 = map(float, bbox)
            width, height = x2-x1, y2-y1
            if width <= 1 or height <= 1:
                continue
            records.append({'segment': segment, 'sample_id': int(frame_id),
                'frame_index': frame_index, 'detection_index': detection_index,
                'bbox_width': width, 'bbox_height': height,
                'center_x': (x1+x2)/2/1920, 'center_y': (y1+y2)/2/1280,
                'aspect': width/height, 'score': float(score), 'fy': segment_fy[segment],
                'image_width': 1920, 'image_height': 1280,
                'bbox': np.asarray(bbox, dtype=float)})
    candidates = pd.DataFrame(records)
    candidates = add_causal_features(candidates)
    candidates['near_label'] = 0
    candidates['close_label'] = 0
    targets = []
    candidates_by_frame = {int(frame): group for frame, group in
                           candidates.groupby('frame_index', sort=False)}
    for frame_index, frame_id in enumerate(frame_ids):
        if frame_index % 10000 == 0:
            print(f'{split}: matching GT {frame_index}/{len(frame_ids)}', flush=True)
        subset = candidates_by_frame.get(frame_index)
        truth = labels(KITTI / f'{split_dir}/label_2/{frame_id}.txt')
        if subset is None or not truth:
            continue
        proposals = list(subset.index)
        matrix = np.full((len(proposals), len(truth)), -1.0)
        for r, proposal_idx in enumerate(proposals):
            bbox = candidates.at[proposal_idx, 'bbox']
            for c, gt in enumerate(truth):
                matrix[r, c] = box_iou(bbox, gt['bbox'])
        matches = [(matrix[r, c], r, c) for r in range(len(proposals)) for c in range(len(truth))
                   if matrix[r, c] >= 0.25]
        used_r, used_c = set(), set()
        for overlap, r, c in sorted(matches, reverse=True):
            if r in used_r or c in used_c:
                continue
            record = candidates.loc[proposals[r]].to_dict()
            record.update({'target_location': truth[c]['location'],
                           'target_dimensions': truth[c]['dimensions'],
                           'target_yaw': truth[c]['yaw']})
            targets.append(record)
            candidates.at[proposals[r], 'near_label'] = int(truth[c]['location'][2] <= 10.0)
            candidates.at[proposals[r], 'close_label'] = int(truth[c]['location'][2] <= 5.0)
            used_r.add(r); used_c.add(c)
    return (pd.DataFrame(targets),
            {int(frame): group for frame, group in candidates.groupby('frame_index', sort=False)},
            candidates)


def fit_models(training: pd.DataFrame) -> dict[str, HistGradientBoostingRegressor]:
    locations = np.stack(training.target_location.to_numpy())
    dimensions = np.stack(training.target_dimensions.to_numpy())
    yaw = training.target_yaw.to_numpy()
    depths = locations[:, 2]
    fx, fy, cx, cy = training.fy.to_numpy(), training.fy.to_numpy(), 960.0, 640.0
    base_x = (training.center_x.to_numpy()*1920-cx)*depths/fx
    base_y = (training.center_y.to_numpy()*1280+training.bbox_height.to_numpy()/2-cy)*depths/fy
    targets = {
        'log_depth': np.log(depths),
        'delta_x': locations[:, 0]-base_x,
        'delta_y': locations[:, 1]-base_y,
        'log_height': np.log(dimensions[:, 0]),
        'log_width': np.log(dimensions[:, 1]),
        'log_length': np.log(dimensions[:, 2]),
        'sin_yaw': np.sin(yaw), 'cos_yaw': np.cos(yaw),
    }
    models = {}
    for name, target in targets.items():
        model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31,
                                              l2_regularization=2.0, random_state=2026)
        model.fit(training[FEATURES], target)
        models[name] = model
    return models


def fit_near_classifier(candidates: pd.DataFrame, target: str) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=31,
                                           l2_regularization=2.0, random_state=2026)
    model.fit(candidates[FEATURES], candidates[target].to_numpy())
    return model


def predict_split(split: str, prediction_path: Path, candidates: dict[int, pd.DataFrame],
                  models: dict[str, dict[str, HistGradientBoostingRegressor]],
                  near_classifier, close_classifier,
                  output: Path, near_threshold: float = 0.5,
                  close_threshold: float = 0.5) -> None:
    split_dir = 'training' if split == 'train' else 'validation'
    with prediction_path.open('rb') as stream:
        source = pickle.load(stream)
    frames = []
    fy_by_segment = {}
    frame_ids = (KITTI / f'ImageSets/{split}.txt').read_text().splitlines()
    manifest = [json.loads(line) for line in (KITTI / 'frame_manifest.jsonl').read_text().splitlines()
                if json.loads(line)['split'] == ('training' if split == 'train' else 'validation')]
    all_candidates = pd.concat(candidates.values(), ignore_index=True)
    names = ('log_depth','delta_x','delta_y','log_height','log_width','log_length','sin_yaw','cos_yaw')
    near_probability = near_classifier.predict_proba(all_candidates[FEATURES])[:, 1]
    close_probability = close_classifier.predict_proba(all_candidates[FEATURES])[:, 1]
    all_candidates['pred_frame_index'] = np.concatenate([
        np.full(len(group), frame_index, dtype=np.int32)
        for frame_index, group in candidates.items()])
    for split_name, select in (('close', close_probability >= close_threshold),
                               ('mid', close_probability < close_threshold)):
        subset = all_candidates.loc[select]
        if subset.empty:
            continue
        matrix = np.column_stack([models[split_name][name].predict(subset[FEATURES]) for name in names])
        all_candidates.loc[select, 'pred_depth'] = np.exp(matrix[:, 0])
        all_candidates.loc[select, 'pred_dx'] = matrix[:, 1]
        all_candidates.loc[select, 'pred_dy'] = matrix[:, 2]
        all_candidates.loc[select, 'pred_dimensions'] = pd.Series(
            list(np.exp(matrix[:, 3:6])), index=subset.index, dtype=object)
        all_candidates.loc[select, 'pred_yaw'] = np.arctan2(matrix[:, 6], matrix[:, 7])
    all_candidates['pred_near_probability'] = near_probability
    all_candidates['pred_close_probability'] = close_probability
    all_candidates['pred_score'] = all_candidates.score.to_numpy() * np.where(
        close_probability >= close_threshold, close_probability, near_probability*(1.0-close_probability))
    all_candidates = all_candidates[(near_probability >= near_threshold) |
                                    (close_probability >= close_threshold)]
    candidates_by_frame = {int(frame): group for frame, group in
                           all_candidates.groupby('pred_frame_index', sort=False)}
    for frame_index, (frame_id, info) in enumerate(zip(frame_ids, manifest)):
        segment = info['segment']
        if segment not in fy_by_segment:
            calib = (KITTI / f'{split_dir}/calib/{frame_id}.txt').read_text().splitlines()
            p2 = np.asarray([float(v) for line in calib if line.startswith('P2:') for v in line.split()[1:]]).reshape(3,4)
            fy_by_segment[segment] = p2
        p2 = fy_by_segment[segment]
        subset = candidates_by_frame.get(frame_index)
        if subset is None:
            frames.append({'name': np.array([], dtype='<U16'), 'bbox': np.empty((0,4)), 'dimensions': np.empty((0,3)),
                'location': np.empty((0,3)), 'rotation_y': np.array([]), 'score': np.array([])})
            continue
        depths = subset.pred_depth.to_numpy()
        boxes2 = np.stack(subset.bbox.to_numpy())
        u = (boxes2[:,0]+boxes2[:,2])/2
        bottom = boxes2[:,3]
        x = (u-p2[0,2])*depths/p2[0,0] + subset.pred_dx.to_numpy()
        y = (bottom-p2[1,2])*depths/p2[1,1] + subset.pred_dy.to_numpy()
        yaw = subset.pred_yaw.to_numpy()
        frames.append({'name': np.full(len(subset), 'Car'),
            'bbox': boxes2.astype(np.float32),
            'dimensions': np.stack(subset.pred_dimensions.to_numpy()).astype(np.float32),
            'location': np.column_stack([x,y,depths]).astype(np.float32),
            'rotation_y': yaw.astype(np.float32), 'score': subset.pred_score.to_numpy(dtype=np.float32)})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        pickle.dump({'img_bbox': frames}, stream, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply-existing', action='store_true')
    parser.add_argument('--near-threshold', type=float, default=0.5)
    parser.add_argument('--close-threshold', type=float, default=0.5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train_path = ROOT / 'research/results/monocon_zero_shot_train/predictions.pkl'
    val_path = ROOT / 'research/results/monocon_zero_shot_val_verified/predictions.pkl'
    if args.apply_existing:
        print('loading validation candidates and saved 3D state heads', flush=True)
        _, val_candidates, _ = load_processed_split('val')
        names = ('log_depth','delta_x','delta_y','log_height','log_width','log_length','sin_yaw','cos_yaw')
        models = {part: {name: pickle.load((OUT / f'{part}_{name}.pkl').open('rb')) for name in names}
                  for part in ('close','mid')}
        near_classifier = pickle.load((OUT / 'near_classifier.pkl').open('rb'))
        close_classifier = pickle.load((OUT / 'close_classifier.pkl').open('rb'))
        predict_split('val', val_path, val_candidates, models, near_classifier,
                      close_classifier, args.output or OUT / 'predictions.pkl',
                      args.near_threshold, args.close_threshold)
        return
    print('collecting train detections and labels', flush=True)
    training, _, train_candidates = load_processed_split('train')
    print(f'train matched proposals: {len(training)}; collecting validation', flush=True)
    validation, val_candidates, _ = load_processed_split('val')
    if training.empty or validation.empty:
        raise RuntimeError('No matched 2D/3D training or validation examples')
    depths = np.stack(training.target_location.to_numpy())[:, 2]
    close_training = training.loc[depths <= 5.0].reset_index(drop=True)
    mid_training = training.loc[(depths > 5.0) & (depths <= 10.0)].reset_index(drop=True)
    if close_training.empty or mid_training.empty or train_candidates.near_label.nunique() < 2 or train_candidates.close_label.nunique() < 2:
        raise RuntimeError('Insufficient near-range positives or negative candidates')
    print(f'validation matched proposals: {len(validation)}; close/mid train: {len(close_training)}/{len(mid_training)}; fitting heads', flush=True)
    models = {'close': fit_models(close_training), 'mid': fit_models(mid_training)}
    near_classifier = fit_near_classifier(train_candidates, 'near_label')
    close_classifier = fit_near_classifier(train_candidates, 'close_label')
    for part, heads in models.items():
        for name, model in heads.items():
            with (OUT / f'{part}_{name}.pkl').open('wb') as stream:
                pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    for name, model in (('near_classifier', near_classifier), ('close_classifier', close_classifier)):
        with (OUT / f'{name}.pkl').open('wb') as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    predict_split('val', val_path, val_candidates, models, near_classifier,
                  close_classifier, args.output or OUT / 'predictions.pkl',
                  args.near_threshold, args.close_threshold)
    report = {'training_matched': len(training), 'validation_matched': len(validation),
        'close_training_matched': len(close_training), 'mid_training_matched': len(mid_training),
        'training_candidate_count': len(train_candidates),
        'training_near_candidate_fraction': float(train_candidates.near_label.mean()),
        'training_close_candidate_fraction': float(train_candidates.close_label.mean()),
        'train_segments': int(training.segment.nunique()), 'validation_segments': int(validation.segment.nunique()),
        'feature_inputs': FEATURES,
        'matching': 'project LiDAR boxes to FRONT and associate to camera annotations at IoU >= 0.1; associate predicted 2D Car boxes to visible camera annotations at IoU >= 0.25',
        'model': 'causal 2D track-motion features, near/close proposal classifiers, and separate close (vehicle-forward x <=5 m) and mid (5-10 m) 3D state heads',
        'near_probability_threshold': args.near_threshold,
        'close_probability_threshold': args.close_threshold,
        'caveat': 'matched-proposal validation metrics are diagnostic; full 3D AP must be computed from predictions.pkl'}
    (OUT / 'run.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
