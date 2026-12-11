import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("--root", default="/data2/sh224764/waymo_perception_v2")
parser.add_argument("--max-segments", type=int, default=500)
parser.add_argument("--seed", type=int, default=2026)
args = parser.parse_args()
if args.max_segments < 1:
    raise ValueError("--max-segments must be positive")
root = Path(args.root)
out = root / "derived/front_near"
classes = {1: "vehicle", 2: "pedestrian", 4: "cyclist"}


def projected_box(box, camera_from_vehicle, intrinsics, width, height):
    component = "[LiDARBoxComponent].box."
    length = float(box[component + "size.x"])
    box_width = float(box[component + "size.y"])
    box_height = float(box[component + "size.z"])
    heading = float(box[component + "heading"])
    signs = np.array([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    ], dtype=np.float64)
    local = signs * np.array([length, box_width, box_height]) / 2
    cosine, sine = math.cos(heading), math.sin(heading)
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    center = np.array([
        float(box[component + "center.x"]),
        float(box[component + "center.y"]),
        float(box[component + "center.z"]),
    ])
    vehicle_corners = local @ rotation.T + center
    camera_corners = (camera_from_vehicle @ np.column_stack(
        [vehicle_corners, np.ones(len(vehicle_corners))]
    ).T).T[:, :3]
    visible = camera_corners[:, 2] > 0.1
    if not visible.any():
        return None
    points = camera_corners[visible]
    fu, fv, cu, cv = intrinsics
    pixels = np.column_stack([fu * points[:, 0] / points[:, 2] + cu,
                              fv * points[:, 1] / points[:, 2] + cv])
    return np.array([max(0.0, pixels[:, 0].min()), max(0.0, pixels[:, 1].min()),
                     min(width, pixels[:, 0].max()), min(height, pixels[:, 1].max())])


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    return intersection / max(area_first + area_second - intersection, 1e-9)


all_segments = []
for split in ("training", "validation", "testing"):
    lidar_dir = root / "metadata" / split / "lidar_box"
    for lidar_path in sorted(lidar_dir.glob("*.parquet")):
        segment = lidar_path.stem
        camera_path = root / "metadata" / split / "camera_box" / lidar_path.name
        if not camera_path.exists():
            continue
        camera = pd.read_parquet(camera_path)
        camera = camera[camera["key.camera_name"] == 1]
        lidar = pd.read_parquet(lidar_path).reset_index(drop=True)
        calibration_path = root / "metadata" / split / "camera_calibration" / lidar_path.name
        calibration = pd.read_parquet(calibration_path)
        calibration = calibration[calibration["key.camera_name"] == 1].iloc[0]
        camera_from_vehicle = np.array([
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]) @ np.linalg.inv(np.asarray(
            calibration["[CameraCalibrationComponent].extrinsic.transform"], dtype=np.float64
        ).reshape(4, 4))
        intrinsics = (float(calibration["[CameraCalibrationComponent].intrinsic.f_u"]),
                      float(calibration["[CameraCalibrationComponent].intrinsic.f_v"]),
                      float(calibration["[CameraCalibrationComponent].intrinsic.c_u"]),
                      float(calibration["[CameraCalibrationComponent].intrinsic.c_v"]))
        width = int(calibration["[CameraCalibrationComponent].width"])
        height = int(calibration["[CameraCalibrationComponent].height"])
        camera_by_timestamp = {
            int(timestamp): group.to_dict("records")
            for timestamp, group in camera.groupby("key.frame_timestamp_micros", sort=False)
        }
        near_lidar = lidar[
            lidar["[LiDARBoxComponent].type"].isin(classes)
            & (lidar["[LiDARBoxComponent].box.center.x"] > 0)
            & (lidar["[LiDARBoxComponent].box.center.x"] <= 10)
        ]
        matched_rows = []
        for timestamp, group in near_lidar.groupby("key.frame_timestamp_micros", sort=False):
            camera_rows = camera_by_timestamp.get(int(timestamp), [])
            candidates = []
            for lidar_index, box in group.iterrows():
                kind = int(box["[LiDARBoxComponent].type"])
                projection = projected_box(box, camera_from_vehicle, intrinsics, width, height)
                if projection is None:
                    continue
                for camera_index, label in enumerate(camera_rows):
                    if int(label["[CameraBoxComponent].type"]) != kind:
                        continue
                    center_x = float(label["[CameraBoxComponent].box.center.x"])
                    center_y = float(label["[CameraBoxComponent].box.center.y"])
                    size_x = float(label["[CameraBoxComponent].box.size.x"])
                    size_y = float(label["[CameraBoxComponent].box.size.y"])
                    overlap = box_iou(projection, np.array([
                        center_x - size_x / 2, center_y - size_y / 2,
                        center_x + size_x / 2, center_y + size_y / 2,
                    ]))
                    if overlap >= 0.1:
                        candidates.append((overlap, lidar_index, camera_index))
            used_lidar, used_camera = set(), set()
            for _, lidar_index, camera_index in sorted(candidates, reverse=True):
                if lidar_index not in used_lidar and camera_index not in used_camera:
                    matched_rows.append(lidar_index)
                    used_lidar.add(lidar_index)
                    used_camera.add(camera_index)
        near = lidar.loc[matched_rows].copy()
        if near.empty:
            continue
        near["_range_bin"] = pd.cut(
            near["[LiDARBoxComponent].box.center.x"],
            bins=[0, 2, 5, 10],
            labels=["0_2m", "2_5m", "5_10m"],
            include_lowest=False,
        )
        split_near = {
            "split": split,
            "segment": segment,
            "near_front_frames": int(near["key.frame_timestamp_micros"].nunique()),
            "near_front_objects": int(len(near)),
            "vehicle_boxes": int((near["[LiDARBoxComponent].type"] == 1).sum()),
            "pedestrian_boxes": int((near["[LiDARBoxComponent].type"] == 2).sum()),
            "cyclist_boxes": int((near["[LiDARBoxComponent].type"] == 4).sum()),
            "near_0_2m": int((near["_range_bin"] == "0_2m").sum()),
            "near_2_5m": int((near["_range_bin"] == "2_5m").sum()),
            "near_5_10m": int((near["_range_bin"] == "5_10m").sum()),
            "source_lidar": str((root / "raw" / split / "lidar" / lidar_path.name)),
        }
        all_segments.append((split_near, camera_path, lidar_path, near))

all_segments.sort(key=lambda item: (item[0]["split"], item[0]["segment"]))
if not all_segments:
    raise RuntimeError("No FRONT-visible near objects matched between camera_box and lidar_box")
if len(all_segments) > args.max_segments:
    rng = random.Random(args.seed)
    by_split = {split: [item for item in all_segments if item[0]["split"] == split]
                for split in ("training", "validation", "testing")}
    eligible_count = len(all_segments)
    quotas = {split: int(args.max_segments * len(items) / eligible_count)
              for split, items in by_split.items()}
    for split in sorted(
        by_split,
        key=lambda key: (args.max_segments * len(by_split[key])) % eligible_count,
        reverse=True,
    )[:args.max_segments - sum(quotas.values())]:
        quotas[split] += 1
    selected = []
    remaining = []
    for split, items in by_split.items():
        rng.shuffle(items)
        selected.extend(items[:quotas[split]])
        remaining.extend(items[quotas[split]:])
    if len(selected) < args.max_segments:
        rng.shuffle(remaining)
        selected.extend(remaining[:args.max_segments - len(selected)])
    all_segments = sorted(selected, key=lambda item: (item[0]["split"], item[0]["segment"]))

for leaf in ("camera_image", "camera_box", "lidar", "lidar_box", "camera_calibration", "vehicle_pose", "videos"):
    (out / leaf).mkdir(parents=True, exist_ok=True)
manifest = []
frame_manifest = []
for index, (row, camera_path, lidar_path, near) in enumerate(all_segments, 1):
    split, segment = row["split"], row["segment"]
    image_path = root / "raw" / split / "camera_image" / f"{segment}.parquet"
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    front_image = pd.read_parquet(image_path)
    front_image = front_image[front_image["key.camera_name"] == 1].sort_values(
        "key.frame_timestamp_micros"
    )
    if front_image.empty:
        raise RuntimeError(f"No FRONT images in {segment}")

    front_parquet = out / "camera_image" / split / f"{segment}.parquet"
    front_parquet.parent.mkdir(parents=True, exist_ok=True)
    front_image.to_parquet(front_parquet, index=False)
    front_box = pd.read_parquet(camera_path)
    front_box = front_box[front_box["key.camera_name"] == 1]
    box_path = out / "camera_box" / split / f"{segment}.parquet"
    box_path.parent.mkdir(parents=True, exist_ok=True)
    front_box.to_parquet(box_path, index=False)

    video_path = out / "videos" / split / f"{segment}.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_video = video_path.with_name(video_path.stem + ".tmp.mp4")
    writer = None
    frame_rows = []
    counts_by_timestamp = near.groupby("key.frame_timestamp_micros").agg(
        near_count=("key.laser_object_id", "size"),
        near_0_2=("_range_bin", lambda x: int((x == "0_2m").sum())),
        near_2_5=("_range_bin", lambda x: int((x == "2_5m").sum())),
        near_5_10=("_range_bin", lambda x: int((x == "5_10m").sum())),
    )
    try:
        for frame_index, (timestamp, encoded) in enumerate(
            front_image[["key.frame_timestamp_micros", "[CameraImageComponent].image"]].itertuples(index=False, name=None)
        ):
            image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            if writer is None:
                height, width = image.shape[:2]
                writer = cv2.VideoWriter(
                    str(temporary_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height)
                )
            writer.write(image)
            timestamp = int(timestamp)
            counts = counts_by_timestamp.loc[timestamp] if timestamp in counts_by_timestamp.index else None
            frame_row = {
                "split": split,
                "segment": segment,
                "frame_index": frame_index,
                "timestamp_micros": timestamp,
                "near_object_count": int(counts["near_count"]) if counts is not None else 0,
                "near_0_2m": int(counts["near_0_2"]) if counts is not None else 0,
                "near_2_5m": int(counts["near_2_5"]) if counts is not None else 0,
                "near_5_10m": int(counts["near_5_10"]) if counts is not None else 0,
            }
            frame_rows.append(frame_row)
    finally:
        if writer is not None:
            writer.release()
    if writer is None:
        raise RuntimeError(f"Could not decode FRONT video for {segment}")
    os.replace(temporary_video, video_path)

    linked = {}
    for table, source in (
        ("lidar", root / "raw" / split / "lidar" / lidar_path.name),
        ("lidar_box", lidar_path),
        ("camera_calibration", root / "metadata" / split / "camera_calibration" / lidar_path.name),
        ("vehicle_pose", root / "metadata" / split / "vehicle_pose" / lidar_path.name),
    ):
        target = out / table / split / lidar_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            raise FileNotFoundError(source)
        if not target.exists():
            os.link(source, target)
        linked[table] = str(target.relative_to(out))
    row.update({
        "front_frames": len(frame_rows),
        "camera_image_front": str(front_parquet.relative_to(out)),
        "camera_box_front": str(box_path.relative_to(out)),
        "video": str(video_path.relative_to(out)),
        **{f"{table}_source": path for table, path in linked.items()},
    })
    manifest.append(row)
    frame_manifest.extend(frame_rows)
    if index % 25 == 0 or index == len(all_segments):
        print(f"{index}/{len(all_segments)} segments extracted", flush=True)

for filename, rows in (("segments.csv", manifest), ("frames.csv", frame_manifest)):
    with (out / filename).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
(out / "README.md").write_text(
    "# Waymo v2 FRONT near-object subset\n\n"
    "One segment is included when a FRONT camera_box object ID matches a same-frame "
    "LiDAR 3D box of type vehicle/pedestrian/cyclist whose vehicle-frame longitudinal "
    "center x is in (0, 10] m. Full segment context is retained for temporal modeling. "
    "Front-only camera image Parquet, MP4, and FRONT 2D labels are materialized here. "
    "Selected LiDAR and supporting metadata are hard links to the source download. After "
    "this subset passes validation, unselected source segments and redundant multi-camera "
    "images are removed; SOURCE_MANIFEST.csv and SUBSET_PRUNE_MANIFEST.csv preserve provenance. "
    "The LiDAR Parquet stores Waymo sensor/range-image data, not pre-expanded XYZ point clouds. "
    "Official train/validation/test splits are preserved. When more segments qualify "
    "than the requested cap, segments are sampled reproducibly with the saved seed and "
    f"proportional split quotas (seed={args.seed}; cap={args.max_segments}).\n"
)
print(json.dumps({"segments": len(manifest), "front_frames": len(frame_manifest),
                  "near_frames": sum(1 for row in frame_manifest if row["near_object_count"]),
                  "near_objects": sum(row["near_front_objects"] for row in manifest),
                  "split_counts": {split: sum(row["split"] == split for row in manifest)
                                   for split in ("training", "validation", "testing")},
                  "sampling_seed": args.seed, "segment_cap": args.max_segments,
                  "output": str(out)}, indent=2))
