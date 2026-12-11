#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from collections import defaultdict, deque
from pathlib import Path

import numpy as np


def load(path: Path) -> dict:
    with path.open('rb') as stream:
        return pickle.load(stream)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--monocon', type=Path, required=True)
    parser.add_argument('--depth-predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    monocon = load(args.monocon)
    depth = load(args.depth_predictions)['img_bbox']
    boxes_3d = monocon['img_bbox']
    boxes_2d = monocon['img_bbox2d']
    if not (len(boxes_3d) == len(boxes_2d) == len(depth)):
        raise RuntimeError('MonoCon 2D, 3D, and depth prediction frame counts differ')

    output = []
    matched = 0
    for frame_3d, frame_2d, frame_depth in zip(boxes_3d, boxes_2d, depth):
        priors = defaultdict(deque)
        for index, (name, score) in enumerate(zip(frame_3d['name'], frame_3d['score'])):
            priors[(str(name), float(score))].append(index)
        dimensions = []
        yaw = []
        for name, score in zip(frame_depth['name'], frame_depth['score']):
            key = (str(name), float(score))
            candidates = priors.get(key)
            if not candidates:
                raise RuntimeError(f'No matching MonoCon 3D box for proposal {key}')
            index = candidates.popleft()
            dimensions.append(frame_3d['dimensions'][index])
            yaw.append(frame_3d['rotation_y'][index])
            matched += 1
        output.append({**frame_depth,
                       'dimensions': np.asarray(dimensions, dtype=np.float32).reshape(-1, 3),
                       'rotation_y': np.asarray(yaw, dtype=np.float32)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        pickle.dump({'img_bbox': output}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print({'frames': len(output), 'boxes_with_monocon_priors': matched,
           'output': str(args.output)})


if __name__ == '__main__':
    main()
