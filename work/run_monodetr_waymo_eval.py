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

MODEL_ROOT = Path('/data2/sh224764/external_models/MonoDETR')
DATA_ROOT = Path(os.environ.get('WAYMO_MONOCON_DATA_ROOT',
    '/data2/sh224764/waymo_perception_v2/derived/front_near/research/monocon_waymo'))
CHECKPOINT = Path('/data2/sh224764/waymo_front_500/research/checkpoints/monodetr/monodetr_kitti.pth')
OUTPUT = Path(os.environ.get('MONODETR_OUTPUT',
    '/data2/sh224764/waymo_perception_v2/derived/front_near/research/results/monodetr_zero_shot_aspect'))
MODEL_COMMIT = '6994b9f512400b258c6edb75f77423beb9c126f2'
CHECKPOINT_SHA256 = 'b618f6da895c1aabafb6a155ab22c312de374133044cc80dfe751280de441ea6'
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
    print('Initializing MonoDETR compatibility layer', flush=True)
    linear._LinearWithBias = linear.NonDynamicallyQuantizableLinear
    sys.modules['torch._overrides'] = torch.overrides
    legacy_eval_package = types.ModuleType('lib.datasets.kitti.kitti_eval_python')
    legacy_eval_package.__path__ = []
    sys.modules[legacy_eval_package.__name__] = legacy_eval_package
    legacy_eval = types.ModuleType('lib.datasets.kitti.kitti_eval_python.eval')
    legacy_eval.get_official_eval_result = lambda *args, **kwargs: None
    legacy_eval.get_distance_eval_result = lambda *args, **kwargs: None
    sys.modules[legacy_eval.__name__] = legacy_eval
    legacy_kitti = types.ModuleType('lib.datasets.kitti.kitti_eval_python.kitti_common')
    sys.modules[legacy_kitti.__name__] = legacy_kitti
    sys.path[:0] = [str(MODEL_ROOT), str(MODEL_ROOT / 'lib/models/monodetr/ops')]

    from lib.datasets.kitti.kitti_dataset import KITTI_Dataset
    from lib.helpers.decode_helper import decode_detections, extract_dets_from_outputs
    from lib.helpers.model_helper import build_model
    from lib.models.monodetr import backbone as backbone_module
    from torch.utils.data import DataLoader, Subset

    backbone_module.is_main_process = lambda: False
    cfg = yaml.safe_load((MODEL_ROOT / 'configs/monodetr.yaml').read_text())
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
        raise RuntimeError(f'MonoDETR {split} dataset is not reading the requested images.')
    partial_path = output / 'predictions_partial.pkl'
    results = []
    if partial_path.exists():
        with partial_path.open('rb') as stream:
            results = pickle.load(stream)['img_bbox']
    start_index = len(results)
    last_saved_count = start_index
    if start_index > len(dataset):
        raise RuntimeError(f'Partial MonoDETR predictions exceed {split} split.')
    remaining = Subset(dataset, range(start_index, len(dataset)))
    loader = DataLoader(remaining, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    print(f'Building MonoDETR for {len(dataset)} {split} frames', flush=True)
    model, _ = build_model(cfg['model'])
    checkpoint = torch.load(str(CHECKPOINT), map_location='cpu')
    model.load_state_dict(checkpoint['model_state'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    print(f'Loaded checkpoint on {device}; starting inference for {split}', flush=True)
    cls_mean_size = dataset.cls_mean_size
    with torch.inference_mode():
        for images, calibs, _targets, info in loader:
            images, calibs = images.to(device), calibs.to(device)
            img_sizes = info['img_size'].to(device)
            outputs = model(images, calibs, [], img_sizes, dn_args=0)
            dets = extract_dets_from_outputs(outputs, K=50, topk=50).cpu().numpy()
            calibs_np = [dataset.get_calib(int(sample_id)) for sample_id in info['img_id']]
            info_np = {key: value.cpu().numpy() for key, value in info.items()}
            decoded = decode_detections(dets, info_np, calibs_np, cls_mean_size, threshold=0.05)
            for sample_id in info_np['img_id']:
                rows = decoded.get(int(sample_id), [])
                frame = {'name': [], 'dimensions': [], 'location': [], 'rotation_y': [], 'score': []}
                for row in rows:
                    frame['name'].append(CLASS_NAMES[int(row[0])])
                    frame['dimensions'].append(row[6:9])
                    frame['location'].append(row[9:12])
                    frame['rotation_y'].append(row[12])
                    frame['score'].append(row[13])
                for key in ('dimensions', 'location'):
                    frame[key] = torch.tensor(frame[key], dtype=torch.float32).numpy().reshape(-1, 3)
                for key in ('rotation_y', 'score'):
                    frame[key] = torch.tensor(frame[key], dtype=torch.float32).numpy()
                results.append(frame)
            if len(results) - last_saved_count >= 1000:
                temporary_path = partial_path.with_suffix('.tmp')
                with temporary_path.open('wb') as stream:
                    pickle.dump({'img_bbox': results}, stream, protocol=pickle.HIGHEST_PROTOCOL)
                temporary_path.replace(partial_path)
                last_saved_count = len(results)
                print(f'processed {len(results)}/{len(dataset)} {split} frames', flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with (output / 'predictions.pkl').open('wb') as stream:
        pickle.dump({'img_bbox': results}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    validation_segments = len({row['segment'] for row in map(json.loads,
        (DATA_ROOT / 'frame_manifest.jsonl').read_text().splitlines())
        if row['split'] == ('training' if split == 'train' else 'validation')})
    (output / 'run.json').write_text(json.dumps({
        'frames': len(results), 'detections': sum(len(frame['name']) for frame in results),
        'checkpoint': str(CHECKPOINT), 'implementation': 'official MonoDETR repository',
        'data_root': str(DATA_ROOT), 'segments': validation_segments,
        'repository_commit': MODEL_COMMIT, 'checkpoint_sha256': CHECKPOINT_SHA256,
        'runtime_compatibility': 'temporary aliases for legacy torch internal imports; upstream checkout unchanged',
        'torch_version': torch.__version__, 'device': str(device),
        'input_resolution_wh': [960, 640], 'prediction_dimensions': 'KITTI H-W-L',
        'threshold': 0.05, 'classes': list(CLASS_NAMES),
        'split': split}, indent=2) + '\n')
    partial_path.unlink(missing_ok=True)
    print(json.dumps({'frames': len(results), 'detections': sum(len(frame['name']) for frame in results)}))


if __name__ == '__main__':
    main()
