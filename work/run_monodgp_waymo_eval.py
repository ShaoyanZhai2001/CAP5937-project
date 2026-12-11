#!/usr/bin/env python3
from __future__ import annotations

import json
import argparse
import pickle
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.modules.linear as linear
import numpy as np
import yaml

MODEL_ROOT = Path('/data2/sh224764/external_models/MonoDGP')
DATA_ROOT = Path(os.environ.get('WAYMO_MONODGP_DATA_ROOT',
    '/data2/sh224764/waymo_perception_v2/derived/front_near/research/monocon_waymo'))
CHECKPOINT = Path('/data2/sh224764/waymo_perception_v2/derived/front_near/research/checkpoints/monodgp/monodgp_kitti_best.pth')
OUTPUT = Path(os.environ.get('MONODGP_OUTPUT',
    '/data2/sh224764/waymo_perception_v2/derived/front_near/research/results/monodgp_zero_shot'))
CLASS_NAMES = ('Pedestrian', 'Car', 'Cyclist')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('train', 'val'), default='val')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError('--batch-size must be positive')
    split = args.split
    split_dir = 'training' if split == 'train' else 'validation'
    output = args.output or (OUTPUT if split == 'val' else OUTPUT.with_name(OUTPUT.name + '_train'))
    output.mkdir(parents=True, exist_ok=True)
    linear._LinearWithBias = linear.NonDynamicallyQuantizableLinear
    sys.modules['torch._overrides'] = torch.overrides
    legacy_eval_package = types.ModuleType('lib.datasets.kitti.kitti_eval_python')
    legacy_eval_package.__path__ = []
    sys.modules[legacy_eval_package.__name__] = legacy_eval_package
    legacy_eval = types.ModuleType('lib.datasets.kitti.kitti_eval_python.eval')
    legacy_eval.get_official_eval_result = lambda *args, **kwargs: None
    legacy_eval.get_distance_eval_result = lambda *args, **kwargs: None
    sys.modules[legacy_eval.__name__] = legacy_eval
    sys.modules['lib.datasets.kitti.kitti_eval_python.kitti_common'] = types.ModuleType(
        'lib.datasets.kitti.kitti_eval_python.kitti_common')
    sys.path[:0] = [str(MODEL_ROOT), str(MODEL_ROOT / 'lib/models/monodgp/ops'),
                    '/data2/sh224764/external_models/MonoDETR/lib/models/monodetr/ops']

    from lib.datasets.kitti.kitti_dataset import KITTI_Dataset
    from lib.helpers.decode_helper import decode_detections, extract_dets_from_outputs
    from lib.helpers.model_helper import build_model
    from lib.models.monodgp import backbone as backbone_module
    from torch.utils.data import DataLoader, Subset

    backbone_module.is_main_process = lambda: False
    cfg = yaml.safe_load((MODEL_ROOT / 'configs/monodgp.yaml').read_text())
    dataset_cfg = dict(cfg['dataset'])
    dataset_cfg.update(root_dir=str(DATA_ROOT), writelist=list(CLASS_NAMES), batch_size=args.batch_size,
                       test_split=split, train_split='train', aug_pd=False, aug_crop=False)
    dataset = KITTI_Dataset(split=split, cfg=dataset_cfg)
    dataset.data_augmentation = False
    dataset.resolution = np.array([960, 640])
    dataset.image_dir = str(DATA_ROOT / f'{split_dir}/image_2')
    dataset.calib_dir = str(DATA_ROOT / f'{split_dir}/calib')
    dataset.label_dir = str(DATA_ROOT / f'{split_dir}/label_2')
    if not dataset.idx_list or not (Path(dataset.image_dir) / f'{int(dataset.idx_list[0]):06d}.png').is_file():
        raise RuntimeError(f'MonoDGP {split} dataset is not reading the requested images.')

    partial_path = output / 'predictions_partial.pkl'
    results = []
    if partial_path.exists():
        with partial_path.open('rb') as stream:
            results = pickle.load(stream)['img_bbox']
    if len(results) > len(dataset):
        raise RuntimeError(f'Partial MonoDGP predictions exceed {split} split.')
    last_saved_count = len(results)
    loader = DataLoader(Subset(dataset, range(len(results), len(dataset))), batch_size=args.batch_size,
                        shuffle=False, num_workers=0, pin_memory=False)
    model, _ = build_model(cfg['model'])
    checkpoint = torch.load(str(CHECKPOINT), map_location='cpu')
    model.load_state_dict(checkpoint['model_state'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    print(f'MonoDGP loaded on {device}; {len(dataset)} {split} frames', flush=True)

    with torch.inference_mode():
        for images, calibs, _targets, info in loader:
            images, calibs = images.to(device), calibs.to(device)
            img_sizes = info['img_size'].to(device)
            outputs = model(images, calibs, None, img_sizes, dn_args=0)
            dets = extract_dets_from_outputs(outputs, K=50, topk=50).cpu().numpy()
            calibs_np = [dataset.get_calib(int(sample_id)) for sample_id in info['img_id']]
            info_np = {key: value.cpu().numpy() for key, value in info.items()}
            decoded = decode_detections(dets, info_np, calibs_np, dataset.cls_mean_size,
                                        threshold=0.05)
            for sample_id in info_np['img_id']:
                rows = decoded.get(int(sample_id), [])
                frame = {'name': [], 'dimensions': [], 'location': [], 'rotation_y': [], 'score': []}
                for row in rows:
                    frame['name'].append(CLASS_NAMES[int(row[0])])
                    frame['dimensions'].append(row[6:9])
                    frame['location'].append(row[9:12])
                    frame['rotation_y'].append(row[12])
                    frame['score'].append(row[13])
                frame['dimensions'] = np.asarray(frame['dimensions'], dtype=np.float32).reshape(-1, 3)
                frame['location'] = np.asarray(frame['location'], dtype=np.float32).reshape(-1, 3)
                frame['rotation_y'] = np.asarray(frame['rotation_y'], dtype=np.float32)
                frame['score'] = np.asarray(frame['score'], dtype=np.float32)
                results.append(frame)
            if len(results) - last_saved_count >= 1000:
                temp = partial_path.with_suffix('.tmp')
                with temp.open('wb') as stream:
                    pickle.dump({'img_bbox': results}, stream, protocol=pickle.HIGHEST_PROTOCOL)
                temp.replace(partial_path)
                last_saved_count = len(results)
                print(f'processed {len(results)}/{len(dataset)} {split} frames', flush=True)

    with (output / 'predictions.pkl').open('wb') as stream:
        pickle.dump({'img_bbox': results}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    segments = {row['segment'] for row in map(json.loads,
        (DATA_ROOT / 'frame_manifest.jsonl').read_text().splitlines())
        if row['split'] == ('training' if split == 'train' else 'validation')}
    (output / 'run.json').write_text(json.dumps({
        'frames': len(results), 'detections': sum(len(frame['name']) for frame in results),
        'checkpoint': str(CHECKPOINT), 'implementation': 'official MonoDGP repository',
        'data_root': str(DATA_ROOT), 'segments': len(segments),
        'torch_version': torch.__version__, 'device': str(device),
        'input_resolution_wh': [960, 640], 'prediction_dimensions': 'KITTI H-W-L',
        'threshold': 0.05, 'classes': list(CLASS_NAMES),
        'split': split}, indent=2) + '\n')
    partial_path.unlink(missing_ok=True)
    print(json.dumps({'frames': len(results), 'detections': sum(len(frame['name']) for frame in results)}))


if __name__ == '__main__':
    main()
