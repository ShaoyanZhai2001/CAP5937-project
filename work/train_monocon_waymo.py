#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get('WAYMO_MONOCON_DATA_ROOT',
    '/data2/sh224764/waymo_front_500/research/monocon_waymo'))
SOURCE_ROOT = Path(os.environ.get('WAYMO_SOURCE_ROOT', '/data2/sh224764/waymo_front_500'))
IMAGESETS = ROOT / 'ImageSets_1hz'
MONOCON_ROOT = Path('/data2/sh224764/external_models/monocon-pytorch')
CHECKPOINT = Path(os.environ.get('MONOCON_CHECKPOINT',
    '/data2/sh224764/waymo_front_500/research/checkpoints/monocon_unofficial/best.pth'))
CONFIG = Path(os.environ.get('MONOCON_TRAIN_CONFIG',
    str(Path(__file__).with_name('monocon_waymo_train_config.yaml'))))
OUTPUT_DIR = Path(os.environ.get('MONOCON_TRAIN_OUTPUT',
    '/data2/sh224764/waymo_front_500/research/results/monocon_waymo_finetune_v2'))

sys.path.insert(0, str(MONOCON_ROOT))
kitti_eval_module = types.ModuleType('engine.kitti_eval')
kitti_eval_module.kitti_eval = lambda *args, **kwargs: (_ for _ in ()).throw(
    RuntimeError('Use the project-specific evaluator for Waymo-derived data.'))
sys.modules['engine.kitti_eval'] = kitti_eval_module
import dataset.base_dataset as base_dataset
from dataset.monocon_dataset import MonoConDataset
from engine.monocon_engine import MonoconEngine
from model.detector.monocon_detector import default_head_config
from utils.engine_utils import load_cfg, tprint

base_dataset.IMAGESET_DIR = str(IMAGESETS)


def make_image_sets(filter_configs=None, max_objs: int = 128, batch_size: int = 2) -> dict:
    if os.environ.get('MONOCON_USE_PREPARED_IMAGESETS') == '1':
        train_path, val_path = IMAGESETS / 'train.txt', IMAGESETS / 'val.txt'
        if not train_path.is_file() or not val_path.is_file():
            raise RuntimeError(f'Prepared fold ImageSets are missing from {IMAGESETS}')
        dataset = MonoConDataset(base_root=str(ROOT), split='train', max_objs=max_objs,
                                 filter_configs=filter_configs)
        train_ids = []
        for index, sample_id in enumerate(dataset.file_prefix):
            labels = dataset.load_label(index)
            labels.convert_cam(src_cam=0, dst_cam=2)
            labels.convert_yaw(src_type='global', dst_type='local')
            if any(label.occlusion <= dataset.max_occlusion and
                   label.truncation <= dataset.max_truncation and
                   label.box2d[3] - label.box2d[1] >= dataset.min_height and
                   dataset.min_depth <= label.projected_center[-1] <= dataset.max_depth
                   for label in labels):
                train_ids.append(sample_id)
        train_ids = train_ids[:len(train_ids) - len(train_ids) % batch_size]
        image_set_text = '\n'.join(train_ids) + ('\n' if train_ids else '')
        train_path.write_text(image_set_text)
        val_path.write_text(image_set_text)
        return {'train_frames_1hz': len(train_ids), 'validation_frames': len(train_ids),
                'dropped_empty_target_frames': len(dataset) - len(train_ids)}
    source = ROOT / 'ImageSets'
    train_ids = (source / 'train.txt').read_text().splitlines()
    val_ids = (source / 'val.txt').read_text().splitlines()
    import pandas as pd
    subset_manifest = SOURCE_ROOT / 'segments.csv'
    if subset_manifest.is_file():
        manifest = pd.read_csv(subset_manifest)
        frame_column = 'front_frames'
    else:
        manifest = pd.read_csv(SOURCE_ROOT / 'final/manifest.csv')
        frame_column = 'frames'
    rows = manifest[manifest['split'] == 'training']
    selected, offset = [], 0
    for frame_count in rows[frame_column].astype(int):
        selected.extend(train_ids[offset:offset + frame_count:10])
        offset += frame_count
    if offset != len(train_ids):
        raise RuntimeError(f'manifest/train list mismatch: {offset} vs {len(train_ids)}')
    selected = [frame_id for frame_id in selected
                if (ROOT / 'training/label_2' / f'{frame_id}.txt').read_text().strip()]
    selected = selected[:len(selected) - len(selected) % batch_size]
    IMAGESETS.mkdir(parents=True, exist_ok=True)
    (IMAGESETS / 'train.txt').write_text('\n'.join(selected) + '\n')
    (IMAGESETS / 'val.txt').write_text('\n'.join(val_ids) + '\n')
    return {'train_frames_1hz': len(selected), 'validation_frames': len(val_ids)}


def main() -> None:
    seed = int(os.environ.get('MONOCON_SEED', '2026'))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = load_cfg(str(CONFIG))
    cfg.DATA.ROOT = str(ROOT)
    cfg.DATA.FILTER.MIN_DEPTH = 0.1
    counts = make_image_sets(
        {key.lower(): value for key, value in dict(cfg.DATA.FILTER).items()},
        cfg.MODEL.HEAD.MAX_OBJS, cfg.DATA.BATCH_SIZE)
    default_head_config['max_objs'] = cfg.MODEL.HEAD.MAX_OBJS
    cfg.OUTPUT_DIR = str(OUTPUT_DIR)
    engine = MonoconEngine(cfg, auto_resume=False, is_test=False)
    checkpoint = torch.load(str(CHECKPOINT), map_location='cpu')
    engine.model.load_state_dict(checkpoint['state_dict']['model'], strict=True)
    tprint(f"Loaded MonoCon checkpoint; train/val frames: {counts}")
    losses = []
    for epoch in range(cfg.SOLVER.OPTIM.NUM_EPOCHS):
        mean_loss, seconds = engine.train_one_epoch()
        losses.append({'epoch': epoch + 1, 'mean_loss': mean_loss, 'seconds': seconds})
        engine.save_checkpoint(post_fix='waymo_finetune')
        tprint(json.dumps(losses[-1]))
    engine.writer.close()
    result_path = Path(cfg.OUTPUT_DIR) / 'training_summary.json'
    result_path.write_text(json.dumps({'seed': seed, 'counts': counts, 'epochs': losses}, indent=2))


if __name__ == '__main__':
    main()
