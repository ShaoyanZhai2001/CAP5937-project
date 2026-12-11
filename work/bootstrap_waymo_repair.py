#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_waymo_monocon import (
    DATA, RANGES, average_precision, iou3d, read_gt, validation_vehicle_transforms,
    vehicle_forward_x,
)


def collect_records(prediction_path: Path, ids: list[str], rows: list[dict],
                    transforms: dict[str, np.ndarray], ground_truth: dict[str, list[dict]]) -> dict:
    with prediction_path.open("rb") as stream:
        prediction_data = pickle.load(stream)
    frames = prediction_data["img_bbox"]
    if len(frames) != len(ids):
        raise RuntimeError(f"{prediction_path}: {len(frames)} frames; expected {len(ids)}")
    segment_by_frame = {row["sample_id"]: row["segment"] for row in rows}
    records = defaultdict(lambda: defaultdict(lambda: {"score": [], "tp": [], "fp": [], "gt": 0}))
    for frame_id, frame in zip(ids, frames):
        segment = segment_by_frame[frame_id]
        gt_frame = [box for box in ground_truth[frame_id] if box["name"] == "Car"]
        boxes_by_range = {}
        for range_index, (low, high) in enumerate(RANGES[:3]):
            boxes_by_range[range_index] = [box for box in gt_frame
                                           if low < box["vehicle_x"] <= high]
        pred_by_range = defaultdict(list)
        for index, name in enumerate(frame["name"]):
            if str(name) != "Car":
                continue
            box = {
                "name": "Car",
                "dimensions": np.asarray(frame["dimensions"][index]).tolist(),
                "location": np.asarray(frame["location"][index]).tolist(),
                "rotation_y": float(frame["rotation_y"][index]),
                "score": float(frame["score"][index]),
            }
            box["vehicle_x"] = vehicle_forward_x(
                np.asarray(box["location"]), transforms[frame_id])
            for range_index, (low, high) in enumerate(RANGES[:3]):
                if low < box["vehicle_x"] <= high:
                    pred_by_range[range_index].append(box)
        for range_index in range(3):
            gt_boxes = boxes_by_range[range_index]
            predictions = sorted(pred_by_range[range_index],
                                 key=lambda item: item["score"], reverse=True)
            matched = set()
            frame_tp, frame_fp = [], []
            for prediction in predictions:
                candidates = [(iou3d(prediction, gt), index)
                              for index, gt in enumerate(gt_boxes) if index not in matched]
                best_iou, best_index = max(candidates, default=(0.0, -1))
                is_tp = best_iou >= 0.25
                if is_tp:
                    matched.add(best_index)
                frame_tp.append(int(is_tp))
                frame_fp.append(int(not is_tp))
            entry = records[range_index][segment]
            entry["score"].extend(box["score"] for box in predictions)
            entry["tp"].extend(frame_tp)
            entry["fp"].extend(frame_fp)
            entry["gt"] += len(gt_boxes)
    return records


def pooled_metric(records: dict, segments: list[str], sample: np.ndarray | None = None) -> dict:
    selected = segments if sample is None else [segments[index] for index in sample]
    scores, true_positive, false_positive = [], [], []
    total_gt = 0
    for segment in selected:
        entry = records[segment]
        scores.extend(entry["score"])
        true_positive.extend(entry["tp"])
        false_positive.extend(entry["fp"])
        total_gt += entry["gt"]
    if scores:
        order = np.argsort(-np.asarray(scores))
        tp = np.asarray(true_positive, dtype=np.int8)[order]
        fp = np.asarray(false_positive, dtype=np.int8)[order]
    else:
        tp = fp = np.array([], dtype=np.int8)
    return {
        "gt": int(total_gt),
        "predictions": len(scores),
        "ap3d_iou25": average_precision(tp, fp, total_gt),
        "recall_iou25": float(tp.sum() / total_gt) if total_gt else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", action="append", required=True,
                        help="Name=prediction.pkl; repeat for every system")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    ids = (DATA / "ImageSets/val.txt").read_text().splitlines()
    rows = []
    for line in (DATA / "frame_manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] == "validation":
            rows.append(row)
    transforms = validation_vehicle_transforms()
    ground_truth = {frame_id: read_gt(frame_id, transforms[frame_id]) for frame_id in ids}
    systems = {}
    for specification in args.system:
        name, path = specification.split("=", 1)
        systems[name] = collect_records(Path(path), ids, rows, transforms, ground_truth)
        print(f"loaded {name}: {path}", flush=True)
    segments = sorted({row["segment"] for row in rows})
    rng = np.random.default_rng(args.seed)
    output = {"bootstrap_unit": "validation segment", "iterations": args.iterations,
              "seed": args.seed, "metrics": {}}
    point = {}
    bootstrap = {name: {index: [] for index in range(3)} for name in systems}
    for range_index, (low, high) in enumerate(RANGES[:3]):
        range_name = f"Car_{low:g}_{high:g}m_iou25"
        point[range_name] = {
            name: pooled_metric(records[range_index], segments)
            for name, records in systems.items()
        }
        for _ in range(args.iterations):
            sample = rng.integers(0, len(segments), len(segments))
            for name, records in systems.items():
                bootstrap[name][range_index].append(
                    pooled_metric(records[range_index], segments, sample))
        output["metrics"][range_name] = {}
        for name in systems:
            reps = bootstrap[name][range_index]
            output["metrics"][range_name][name] = {
                "point": point[range_name][name],
                "ap3d_iou25_ci95": np.quantile(
                    [item["ap3d_iou25"] or 0.0 for item in reps], [0.025, 0.975]
                ).tolist(),
                "recall_iou25_ci95": np.quantile(
                    [item["recall_iou25"] or 0.0 for item in reps], [0.025, 0.975]
                ).tolist(),
            }
        names = list(systems)
        output["metrics"][range_name]["paired_differences"] = {}
        for first_index, first_name in enumerate(names):
            for second_name in names[first_index + 1:]:
                differences = [
                    (bootstrap[second_name][range_index][iteration]["ap3d_iou25"] or 0.0)
                    - (bootstrap[first_name][range_index][iteration]["ap3d_iou25"] or 0.0)
                    for iteration in range(args.iterations)
                ]
                output["metrics"][range_name]["paired_differences"][
                    f"{second_name} - {first_name}"] = {
                        "point_delta_ap3d_iou25": (
                            (point[range_name][second_name]["ap3d_iou25"] or 0.0)
                            - (point[range_name][first_name]["ap3d_iou25"] or 0.0)
                        ),
                        "delta_ci95": np.quantile(differences, [0.025, 0.975]).tolist(),
                    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
