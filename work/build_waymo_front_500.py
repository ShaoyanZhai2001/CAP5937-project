import csv
import shutil
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path('/data2/sh224764/waymo_front_500')
RAW = ROOT / 'raw'
META = ROOT / 'metadata'
FINAL = ROOT / 'final'
VIDEOS = FINAL / 'videos'
PERCEPTION = FINAL / 'perception'
SELECTED = ROOT / 'selected_segments.csv'

VIDEOS.mkdir(parents=True, exist_ok=True)
for table in ('camera_box', 'lidar_box', 'camera_calibration', 'vehicle_pose'):
    (PERCEPTION / table).mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(SELECTED.open()))
manifest = []

for number, row in enumerate(rows, 1):
    segment = row['segment']
    split = row['split']
    source = RAW / split / 'camera_image' / f'{segment}.parquet'
    video = VIDEOS / f'{segment}.mp4'
    if not source.exists():
        continue

    table = pd.read_parquet(source, filters=[('key.camera_name', '=', 1)],
                            columns=['key.frame_timestamp_micros',
                                     '[CameraImageComponent].image'])
    table = table.sort_values('key.frame_timestamp_micros')
    writer = None
    frame_count = 0
    first_ts = None
    last_ts = None
    try:
        for timestamp, encoded in table.itertuples(index=False, name=None):
            image = cv2.imdecode(__import__('numpy').frombuffer(encoded, dtype='uint8'), cv2.IMREAD_COLOR)
            if image is None:
                continue
            if writer is None:
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10.0,
                                         (width, height))
            writer.write(image)
            frame_count += 1
            first_ts = timestamp if first_ts is None else first_ts
            last_ts = timestamp
    finally:
        if writer is not None:
            writer.release()

    for table_name in ('camera_box', 'lidar_box', 'camera_calibration', 'vehicle_pose'):
        source_meta = META / split / table_name / f'{segment}.parquet'
        target_meta = PERCEPTION / table_name / f'{segment}.parquet'
        if source_meta.exists() and not target_meta.exists():
            target_meta.hardlink_to(source_meta)

    if frame_count:
        duration = (last_ts - first_ts) / 1_000_000 if last_ts is not None else 0
        manifest.append({**row, 'frames': frame_count, 'timestamp_duration_s': duration,
                         'video': str(video.relative_to(FINAL))})
    if number % 10 == 0:
        print(f'{number}/{len(rows)} processed, videos={len(manifest)}', flush=True)

with (FINAL / 'manifest.csv').open('w', newline='') as handle:
    fields = list(rows[0]) + ['frames', 'timestamp_duration_s', 'video']
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(manifest)
print(f'finished videos={len(manifest)}')
