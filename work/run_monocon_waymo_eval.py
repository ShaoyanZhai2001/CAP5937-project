#!/usr/bin/env python3
from __future__ import annotations

import json
import hashlib
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

MONOCON_ROOT = Path('/data2/sh224764/external_models/monocon-pytorch')
DATA_ROOT = Path(os.environ.get('WAYMO_MONOCON_DATA_ROOT',
    '/data2/sh224764/waymo_front_500/research/monocon_waymo'))
CHECKPOINT = Path(os.environ.get('MONOCON_CHECKPOINT',
    '/data2/sh224764/waymo_front_500/research/checkpoints/monocon_unofficial/best.pth'))
OUTPUT = Path(os.environ.get('MONOCON_OUTPUT',
    '/data2/sh224764/waymo_front_500/research/results/monocon_zero_shot'))
MODEL_COMMIT = '908807bdd8d4857a9fed10926f979677d8d1b4fc'


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

sys.path.insert(0, str(MONOCON_ROOT))
kitti_eval_module = types.ModuleType('engine.kitti_eval')
kitti_eval_module.kitti_eval = lambda *args, **kwargs: (_ for _ in ()).throw(
    RuntimeError('Use the project-specific evaluator for this Waymo-derived dataset.'))
sys.modules['engine.kitti_eval'] = kitti_eval_module
import dataset.base_dataset as base_dataset
from engine.monocon_engine import MonoconEngine
from utils.engine_utils import load_cfg, move_data_device
from transforms import Compose, Normalize, Pad, Resize3D, ToTensor

base_dataset.IMAGESET_DIR = str(DATA_ROOT / 'ImageSets')


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg(str(Path(__file__).with_name('monocon_waymo_config.yaml')))
    cfg.DATA.ROOT = str(DATA_ROOT)
    split = os.environ.get('MONOCON_EVAL_SPLIT', 'val')
    if split not in ('train', 'val'):
        raise ValueError('MONOCON_EVAL_SPLIT must be train or val')
    cfg.DATA.TEST_SPLIT = split
    base_dataset.IMAGESET_DIR = str(DATA_ROOT / 'ImageSets')
    engine = MonoconEngine(cfg, auto_resume=False, is_test=True)
    checkpoint = torch.load(str(CHECKPOINT), map_location='cpu')
    engine.model.load_state_dict(checkpoint['state_dict']['model'], strict=True)
    split_name = 'training' if split == 'train' else 'validation'
    engine.test_dataset.image_dir = str(DATA_ROOT / f'{split_name}/image_2')
    engine.test_dataset.calib_dir = str(DATA_ROOT / f'{split_name}/calib')
    engine.test_dataset.label_dir = str(DATA_ROOT / f'{split_name}/label_2')
    engine.test_dataset.image_files = [str(DATA_ROOT / f'{split_name}/image_2' / f'{sample_id}.png')
                                       for sample_id in engine.test_dataset.file_prefix]
    engine.test_dataset.calib_files = [str(DATA_ROOT / f'{split_name}/calib' / f'{sample_id}.txt')
                                      for sample_id in engine.test_dataset.file_prefix]
    engine.test_dataset.label_files = [str(DATA_ROOT / f'{split_name}/label_2' / f'{sample_id}.txt')
                                      for sample_id in engine.test_dataset.file_prefix]
    if (not engine.test_dataset.image_files or
            Path(engine.test_dataset.image_files[0]).parent != DATA_ROOT / f'{split_name}/image_2'):
        raise RuntimeError(f'MonoCon loader is not reading the requested {split} split.')
    engine.test_dataset.transforms = Compose([
        Resize3D((640, 960)),
        Normalize(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
        Pad(size_divisor=32),
        ToTensor(),
    ])
    detection_threshold = float(os.environ.get('MONOCON_TEST_THRESHOLD', '0.0'))
    engine.model.head.test_thres = min(detection_threshold, 0.001)
    engine.model.eval()

    partial_path = OUTPUT / 'predictions_partial.pkl'
    if partial_path.exists():
        with partial_path.open('rb') as stream:
            predictions = pickle.load(stream)
    else:
        predictions = {'img_bbox': [], 'img_bbox2d': []}
    start_index = len(predictions['img_bbox'])
    if start_index > len(engine.test_dataset):
        raise RuntimeError('Partial MonoCon predictions exceed the current validation split.')
    if start_index:
        engine.test_loader = DataLoader(
            Subset(engine.test_dataset, range(start_index, len(engine.test_dataset))),
            batch_size=cfg.DATA.BATCH_SIZE, shuffle=False, num_workers=cfg.DATA.NUM_WORKERS,
            collate_fn=engine.test_dataset.collate_fn, drop_last=False)

    with torch.inference_mode():
        for batch_index, batch in enumerate(engine.test_loader, start=start_index):
            batch = move_data_device(batch, engine.current_device)
            result = engine.model.batch_eval(batch)
            for key in predictions:
                predictions[key].extend(result[key])
            if (batch_index + 1) % 1000 == 0:
                temporary_path = partial_path.with_suffix('.tmp')
                with temporary_path.open('wb') as stream:
                    pickle.dump(predictions, stream, protocol=pickle.HIGHEST_PROTOCOL)
                temporary_path.replace(partial_path)
                print(f'processed {batch_index + 1}/{len(engine.test_dataset)} {split} frames', flush=True)

    with (OUTPUT / 'predictions.pkl').open('wb') as stream:
        for frame in predictions['img_bbox']:
            dimensions = np.asarray(frame['dimensions'])
            frame['dimensions'] = dimensions[:, [1, 2, 0]]
        pickle.dump(predictions, stream, protocol=pickle.HIGHEST_PROTOCOL)
    detection_count = sum(len(frame['name']) for frame in predictions['img_bbox'])
    manifest_split = 'training' if split == 'train' else 'validation'
    manifest_rows = [row for row in map(json.loads,
        (DATA_ROOT / 'frame_manifest.jsonl').read_text().splitlines())
        if row['split'] == manifest_split]
    split_segment_ids = sorted({row['segment'] for row in manifest_rows})
    split_segments = len(split_segment_ids)
    with (OUTPUT / 'run.json').open('w') as stream:
        json.dump({'frames': len(engine.test_dataset), 'detections': detection_count,
                   'input_resize_hw': [640, 960], 'checkpoint': str(CHECKPOINT),
                   'checkpoint_sha256': file_sha256(CHECKPOINT),
                   'data_root': str(DATA_ROOT), 'split': split, 'segments': split_segments,
                   'segment_ids': split_segment_ids,
                   'frame_manifest_sha256': file_sha256(DATA_ROOT / 'frame_manifest.jsonl'),
                   'repository_commit': MODEL_COMMIT, 'checkpoint_sha256': file_sha256(CHECKPOINT),
                   'torch_version': torch.__version__, 'device': str(engine.current_device),
                   'detection_threshold': detection_threshold,
                   'implementation': '2gunsu/monocon-pytorch (unofficial MonoCon reimplementation)',
                   'evaluation': 'Waymo FRONT subset; custom evaluator required'}, stream, indent=2)
    partial_path.unlink(missing_ok=True)
    print(json.dumps({'frames': len(engine.test_dataset), 'detections': detection_count}, indent=2))


if __name__ == '__main__':
    main()
