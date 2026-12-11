#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from waymo_open_dataset import dataset_pb2


def value_list(values):
    return [float(value) for value in values]


def calibration(frame):
    for item in frame.context.camera_calibrations:
        if item.name == dataset_pb2.CameraName.FRONT:
            return {
                "name": "FRONT",
                "intrinsic": value_list(item.intrinsic),
                "extrinsic": value_list(item.extrinsic.transform),
                "width": int(item.width),
                "height": int(item.height),
                "rolling_shutter_direction": int(item.rolling_shutter_direction),
            }
    return None


def labels(frame):
    result = []
    for camera_label in frame.camera_labels:
        if camera_label.name != dataset_pb2.CameraName.FRONT:
            continue
        for item in camera_label.labels:
            box = item.box
            result.append({
                "id": item.id,
                "type": int(item.type),
                "box_2d": [float(box.center_x), float(box.center_y), float(box.width), float(box.length)],
                "difficulty": int(item.detection_difficulty_level),
                "tracking_difficulty": int(item.tracking_difficulty_level),
            })
    for item in frame.laser_labels:
        box = item.box
        result_item = next((entry for entry in result if entry["id"] == item.id), None)
        if result_item is not None:
            result_item["box_3d_vehicle"] = {
                "center": [float(box.center_x), float(box.center_y), float(box.center_z)],
                "size": [float(box.length), float(box.width), float(box.height)],
                "heading": float(box.heading),
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input)
    output = Path(args.output)
    (output / "images" / "FRONT").mkdir(parents=True, exist_ok=True)
    (output / "labels").mkdir(parents=True, exist_ok=True)
    (output / "calibration").mkdir(parents=True, exist_ok=True)
    rows = []
    calibration_written = set()
    files = sorted(source.glob("*.tfrecord"))
    for file_index, path in enumerate(files):
        for frame_index, raw in enumerate(tf.data.TFRecordDataset(str(path))):
            frame = dataset_pb2.Frame()
            frame.ParseFromString(bytes(raw.numpy()))
            image = next((item for item in frame.images if item.name == dataset_pb2.CameraName.FRONT), None)
            if image is None:
                continue
            segment = path.stem.replace("_with_camera_labels", "")
            frame_id = f"{segment}_{frame_index:06d}"
            image_path = output / "images" / "FRONT" / f"{frame_id}.jpg"
            image_path.write_bytes(image.image)
            calib = calibration(frame)
            if segment not in calibration_written and calib is not None:
                (output / "calibration" / f"{segment}.json").write_text(json.dumps(calib, indent=2) + "\n")
                calibration_written.add(segment)
            label_path = output / "labels" / f"{frame_id}.json"
            label_path.write_text(json.dumps({
                "segment": segment,
                "frame_index": frame_index,
                "timestamp_micros": int(frame.timestamp_micros),
                "camera": "FRONT",
                "labels": labels(frame),
                "source_tfrecord": str(path),
            }) + "\n")
            rows.append({
                "frame_id": frame_id,
                "segment": segment,
                "frame_index": frame_index,
                "timestamp_micros": int(frame.timestamp_micros),
                "image": str(image_path),
                "label": str(label_path),
                "source_tfrecord": str(path),
            })
        print(f"processed {file_index + 1}/{len(files)} {path.name} frames={len(rows)}", flush=True)
    with (output / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["frame_id"])
        writer.writeheader()
        writer.writerows(rows)
    (output / "README.json").write_text(json.dumps({
        "camera": "FRONT",
        "frames": len(rows),
        "source": str(source),
        "note": "Raw TFRecords are retained as the authoritative LiDAR source; labels include vehicle-frame 3D boxes.",
    }, indent=2) + "\n")
    print(json.dumps({"frames": len(rows), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
