import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("/data2/sh224764/waymo_perception_v2/derived/front_near")
CLASSES = {1, 2, 4}
BOX = "[LiDARBoxComponent]."
CAMERA_BOX = "[CameraBoxComponent]."
CALIBRATION = "[CameraCalibrationComponent]."
AXIS = np.array([[0, -1, 0, 0], [0, 0, -1, 0],
                 [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)


def project_box(box, transform, intrinsics, width, height):
    dimensions = np.array([float(box[BOX + f"box.size.{axis}"]) for axis in "xyz"])
    center = np.array([float(box[BOX + f"box.center.{axis}"]) for axis in "xyz"])
    heading = float(box[BOX + "box.heading"])
    signs = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                      [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]])
    local = signs * dimensions / 2
    cosine, sine = math.cos(heading), math.sin(heading)
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    corners = local @ rotation.T + center
    camera = (transform @ np.column_stack([corners, np.ones(8)]).T).T[:, :3]
    camera = camera[camera[:, 2] > 0.1]
    if not len(camera):
        return None
    fu, fv, cu, cv = intrinsics
    pixels = np.column_stack([fu * camera[:, 0] / camera[:, 2] + cu,
                              fv * camera[:, 1] / camera[:, 2] + cv])
    return np.array([max(0, pixels[:, 0].min()), max(0, pixels[:, 1].min()),
                     min(width, pixels[:, 0].max()), min(height, pixels[:, 1].max())])


def box_iou(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area_b = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def matched_near_objects(split, segment):
    filename = f"{segment}.parquet"
    lidar = pd.read_parquet(OUT / "lidar_box" / split / filename).reset_index(drop=True)
    camera = pd.read_parquet(OUT / "camera_box" / split / filename)
    camera = camera[camera["key.camera_name"] == 1]
    calibration = pd.read_parquet(OUT / "camera_calibration" / split / filename)
    calibration = calibration[calibration["key.camera_name"] == 1]
    if len(calibration) != 1:
        raise RuntimeError(f"Expected one FRONT calibration in {segment}, got {len(calibration)}")
    calibration = calibration.iloc[0]
    transform = AXIS @ np.linalg.inv(np.asarray(
        calibration[CALIBRATION + "extrinsic.transform"], dtype=float).reshape(4, 4))
    intrinsics = tuple(float(calibration[CALIBRATION + f"intrinsic.{name}"])
                       for name in ("f_u", "f_v", "c_u", "c_v"))
    width, height = (int(calibration[CALIBRATION + name]) for name in ("width", "height"))
    camera_by_time = {int(ts): group.to_dict("records") for ts, group in
                      camera.groupby("key.frame_timestamp_micros", sort=False)}
    near = lidar[lidar[BOX + "type"].isin(CLASSES)
                 & (lidar[BOX + "box.center.x"] > 0)
                 & (lidar[BOX + "box.center.x"] <= 10)]
    matched_indices = []
    for timestamp, group in near.groupby("key.frame_timestamp_micros", sort=False):
        candidates = []
        camera_rows = camera_by_time.get(int(timestamp), [])
        for index, box in group.iterrows():
            kind = int(box[BOX + "type"])
            projection = project_box(box, transform, intrinsics, width, height)
            if projection is None:
                continue
            for camera_index, label in enumerate(camera_rows):
                if int(label[CAMERA_BOX + "type"]) != kind:
                    continue
                cx, cy = float(label[CAMERA_BOX + "box.center.x"]), float(label[CAMERA_BOX + "box.center.y"])
                sx, sy = float(label[CAMERA_BOX + "box.size.x"]), float(label[CAMERA_BOX + "box.size.y"])
                overlap = box_iou(projection, np.array([cx - sx / 2, cy - sy / 2,
                                                        cx + sx / 2, cy + sy / 2]))
                if overlap >= 0.1:
                    candidates.append((overlap, index, camera_index))
        used_lidar, used_camera = set(), set()
        for _, lidar_index, camera_index in sorted(candidates, reverse=True):
            if lidar_index not in used_lidar and camera_index not in used_camera:
                matched_indices.append(lidar_index)
                used_lidar.add(lidar_index)
                used_camera.add(camera_index)
    return lidar.loc[matched_indices].copy()


with (OUT / "segments.csv").open(newline="") as stream:
    segments = list(csv.DictReader(stream))
with (OUT / "frames.csv").open(newline="") as stream:
    frames = list(csv.DictReader(stream))
if len(segments) != 500 or len({(r["split"], r["segment"]) for r in segments}) != 500:
    raise RuntimeError(f"Expected 500 unique segments, found {len(segments)}")

frame_objects = Counter()
frame_bins = Counter()
for number, segment_row in enumerate(segments, start=1):
    split, segment = segment_row["split"], segment_row["segment"]
    near = matched_near_objects(split, segment)
    if near.empty:
        raise RuntimeError(f"Selected segment no longer has a verified near FRONT match: {segment}")
    timestamps = near["key.frame_timestamp_micros"].astype(int)
    ranges = near[BOX + "box.center.x"].astype(float)
    counts = {
        "near_front_frames": int(timestamps.nunique()),
        "near_front_objects": int(len(near)),
        "vehicle_boxes": int((near[BOX + "type"] == 1).sum()),
        "pedestrian_boxes": int((near[BOX + "type"] == 2).sum()),
        "cyclist_boxes": int((near[BOX + "type"] == 4).sum()),
        "near_0_2m": int(((ranges > 0) & (ranges <= 2)).sum()),
        "near_2_5m": int(((ranges > 2) & (ranges <= 5)).sum()),
        "near_5_10m": int(((ranges > 5) & (ranges <= 10)).sum()),
    }
    if counts["near_front_objects"] != sum(counts[key] for key in
            ("vehicle_boxes", "pedestrian_boxes", "cyclist_boxes")):
        raise AssertionError(f"Class counts do not sum for {segment}")
    if counts["near_front_objects"] != sum(counts[key] for key in
            ("near_0_2m", "near_2_5m", "near_5_10m")):
        raise AssertionError(f"Range counts do not sum for {segment}")
    segment_row.update(counts)
    segment_row["source_lidar"] = str(Path("derived/front_near/lidar") / split / f"{segment}.parquet")
    grouped = near.assign(_range=ranges).groupby("key.frame_timestamp_micros", sort=False)
    for timestamp, group in grouped:
        key = (split, segment, int(timestamp))
        frame_objects[key] = len(group)
        frame_bins[key] = (
            int(((group["_range"] > 0) & (group["_range"] <= 2)).sum()),
            int(((group["_range"] > 2) & (group["_range"] <= 5)).sum()),
            int(((group["_range"] > 5) & (group["_range"] <= 10)).sum()),
        )
    if number % 50 == 0:
        print(f"Recomputed {number}/500 segments", flush=True)

seen_frames = set()
for row in frames:
    key = (row["split"], row["segment"], int(row["timestamp_micros"]))
    if key in seen_frames:
        raise RuntimeError(f"Duplicate frame manifest key: {key}")
    seen_frames.add(key)
    row["near_object_count"] = frame_objects.get(key, 0)
    row["near_0_2m"], row["near_2_5m"], row["near_5_10m"] = frame_bins.get(key, (0, 0, 0))
if set(frame_objects) - seen_frames:
    raise RuntimeError("Matched near objects reference timestamps absent from frames.csv")

for name, rows in (("segments.csv", segments), ("frames.csv", frames)):
    target = OUT / name
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)

summary = {
    "segments": len(segments),
    "front_frames": len(frames),
    "near_frames": sum(int(row["near_front_frames"]) for row in segments),
    "near_objects": sum(int(row["near_front_objects"]) for row in segments),
    "class_counts": {
        key: sum(int(row[key]) for row in segments)
        for key in ("vehicle_boxes", "pedestrian_boxes", "cyclist_boxes")
    },
    "near_0_2m": sum(int(row["near_0_2m"]) for row in segments),
    "near_2_5m": sum(int(row["near_2_5m"]) for row in segments),
    "near_5_10m": sum(int(row["near_5_10m"]) for row in segments),
    "split_counts": {split: sum(row["split"] == split for row in segments)
                     for split in ("training", "validation", "testing")},
    "split_summaries": {
        split: {
            "segments": sum(row["split"] == split for row in segments),
            "front_frames": sum(int(row["front_frames"]) for row in segments if row["split"] == split),
            "near_frames": sum(int(row["near_front_frames"]) for row in segments if row["split"] == split),
            "near_objects": sum(int(row["near_front_objects"]) for row in segments if row["split"] == split),
            "near_0_2m": sum(int(row["near_0_2m"]) for row in segments if row["split"] == split),
            "near_2_5m": sum(int(row["near_2_5m"]) for row in segments if row["split"] == split),
            "near_5_10m": sum(int(row["near_5_10m"]) for row in segments if row["split"] == split),
        }
        for split in ("training", "validation", "testing")
    },
}
summary_path = OUT / "RECOMPUTED_NEAR_COUNTS.json"
summary_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
