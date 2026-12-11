import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google.cloud import storage

BUCKET = "waymo_open_dataset_v_2_0_1"
ROOT = Path("/data2/sh224764/waymo_front_500/raw")
SELECTED = Path("/data2/sh224764/waymo_front_500/selected_segments.csv")
TABLES = ("camera_image", "lidar")

client = storage.Client(project="waymo-open-dataset")
bucket = client.bucket(BUCKET)
rows = list(csv.DictReader(SELECTED.open()))
blobs = []
for row in rows:
    for table in TABLES:
        name = f"{row['split']}/{table}/{row['segment']}.parquet"
        blob = bucket.blob(name)
        blob.reload()
        blobs.append(blob)


def download(blob):
    target = ROOT / blob.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != blob.size:
        blob.download_to_filename(str(target))
    return blob.name, blob.size


total = 0
with ThreadPoolExecutor(max_workers=8) as pool:
    for index, result in enumerate(pool.map(download, blobs), 1):
        total += result[1]
        if index % 25 == 0 or index == len(blobs):
            print(f"{index}/{len(blobs)} {result[0]} downloaded={total / 1e9:.1f}GB", flush=True)
print(f"downloaded {len(blobs)} files, {total / 1e9:.1f}GB")
