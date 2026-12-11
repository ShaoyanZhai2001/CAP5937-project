import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path("/data2/sh224764/waymo_front_500/metadata")
OUT = Path("/data2/sh224764/waymo_front_500/selected_segments.csv")

front_timestamps = defaultdict(set)
camera_files = list((ROOT / "training/camera_box").glob("*.parquet")) + list((ROOT / "validation/camera_box").glob("*.parquet"))
for path in camera_files:
    frame = pd.read_parquet(path, columns=["key.segment_context_name", "key.frame_timestamp_micros", "key.camera_name"])
    frame = frame[frame["key.camera_name"] == 1]
    for segment, group in frame.groupby("key.segment_context_name"):
        front_timestamps[segment].update(group["key.frame_timestamp_micros"].astype("int64"))

scores = []
lidar_files = list((ROOT / "training/lidar_box").glob("*.parquet")) + list((ROOT / "validation/lidar_box").glob("*.parquet"))
for path in lidar_files:
    frame = pd.read_parquet(path, columns=[
        "key.segment_context_name", "key.frame_timestamp_micros",
        "[LiDARBoxComponent].box.center.x", "[LiDARBoxComponent].type",
    ])
    frame = frame[(frame["[LiDARBoxComponent].type"] == 1) &
                  (frame["[LiDARBoxComponent].box.center.x"] > 0) &
                  (frame["[LiDARBoxComponent].box.center.x"] <= 10)]
    for segment, group in frame.groupby("key.segment_context_name"):
        timestamps = front_timestamps.get(segment, set())
        near = group[group["key.frame_timestamp_micros"].isin(timestamps)]
        if len(near):
            scores.append({
                "segment": segment,
                "split": "validation" if "/validation/" in str(path) else "training",
                "near_front_frames": int(near["key.frame_timestamp_micros"].nunique()),
                "near_front_boxes": int(len(near)),
            })

scores.sort(key=lambda row: (-row["near_front_frames"], -row["near_front_boxes"], row["segment"]))
selected = scores[:500]
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(selected[0]) if selected else ["segment"])
    writer.writeheader()
    writer.writerows(selected)
print({"eligible_segments": len(scores), "selected": len(selected), "output": str(OUT)})
