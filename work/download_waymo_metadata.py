from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from google.cloud import storage

BUCKET = "waymo_open_dataset_v_2_0_1"
ROOT = Path("/data2/sh224764/waymo_front_500/metadata")
TABLES = ("camera_box", "lidar_box", "camera_calibration", "vehicle_pose")

client = storage.Client(project="waymo-open-dataset")
bucket = client.bucket(BUCKET)
blobs = []
for split in ("training", "validation"):
    for table in TABLES:
        prefix = f"{split}/{table}/"
        for blob in client.list_blobs(bucket, prefix=prefix):
            if not blob.name.endswith("/"):
                blobs.append(blob)


def download(blob):
    target = ROOT / blob.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != blob.size:
        blob.download_to_filename(str(target))
    return blob.name


with ThreadPoolExecutor(max_workers=8) as pool:
    for index, name in enumerate(pool.map(download, blobs), 1):
        if index % 100 == 0 or index == len(blobs):
            print(f"{index}/{len(blobs)} {name}", flush=True)
print(f"downloaded metadata files: {len(blobs)}")
