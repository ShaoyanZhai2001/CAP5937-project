#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd

from train_waymo_camera_trajectory_repair import ROOT, extract_tracks


def main() -> None:
    manifest = pd.read_csv(ROOT / 'segments.csv')
    segments = set(manifest.segment)
    tracks = extract_tracks(selected_segments=segments, class_ids={1})
    output = ROOT / 'research/trajectory_repair_camera_cv/car_tracks.pkl'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(pickle.dumps(tracks, protocol=pickle.HIGHEST_PROTOCOL))
    report = {'segments_in_manifest': len(segments),
              'segments_with_car_tracks': len({track['segment'] for track in tracks}),
              'tracks': len(tracks), 'object_type': 1,
              'source': 'Waymo LiDAR GT; training folds select only their own segments',
              'cache': str(output)}
    (output.parent / 'cache_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
