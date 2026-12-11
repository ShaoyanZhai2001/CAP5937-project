#!/usr/bin/env python3
"""Create a stable, segment-grouped five-fold manifest for the FRONT subset."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def make_folds(source: Path, output: Path, seed: int = 20261204) -> None:
    segments = pd.read_csv(source)
    if len(segments) != 500 or segments.segment.nunique() != 500:
        raise ValueError(f"Expected 500 unique segments, found {len(segments)} rows / "
                         f"{segments.segment.nunique()} unique")
    if set(segments.split) != {"training", "validation"}:
        raise ValueError(f"Unexpected source splits: {sorted(segments.split.unique())}")

    required = {'near_2_5m', 'near_5_10m'}
    if not required.issubset(segments.columns):
        raise ValueError(f'Missing distance-bin columns: {required - set(segments.columns)}')
    folds = np.full(len(segments), -1, dtype=np.int8)
    rng = np.random.default_rng(seed)
    for split in ("training", "validation"):
        indices = np.flatnonzero(segments.split.to_numpy() == split)
        if len(indices) % 5:
            raise ValueError(f'{split} has {len(indices)} segments, not divisible by 5')
        counts_by_segment = segments.loc[indices, ['near_2_5m', 'near_5_10m']].to_numpy(float)
        tie_break = rng.random(len(indices))
        order = sorted(range(len(indices)), key=lambda index: (
            -counts_by_segment[index, 0], -counts_by_segment[index, 1], tie_break[index]))
        target = counts_by_segment.sum(axis=0) / 5
        fold_sums = np.zeros((5, 2), dtype=float)
        fold_counts = np.zeros(5, dtype=int)
        target_count = len(indices) // 5
        for index in order:
            costs = []
            for fold in range(5):
                if fold_counts[fold] == target_count:
                    continue
                candidate_sums = fold_sums.copy()
                candidate_sums[fold] += counts_by_segment[index]
                candidate_counts = fold_counts.copy()
                candidate_counts[fold] += 1
                imbalance = np.sum(((candidate_sums - target) / np.maximum(target, 1)) ** 2)
                size_penalty = 0.02 * np.sum(((candidate_counts - target_count) / target_count) ** 2)
                costs.append((imbalance + size_penalty, fold))
            best_cost = min(cost for cost, _ in costs)
            best_folds = [fold for cost, fold in costs if abs(cost - best_cost) < 1e-12]
            fold = int(rng.choice(best_folds))
            folds[indices[index]] = fold
            fold_sums[fold] += counts_by_segment[index]
            fold_counts[fold] += 1
    result = segments[["segment", "split"]].copy()
    result.insert(0, "fold", folds)
    result = result.sort_values(["fold", "segment"], kind="stable").reset_index(drop=True)
    counts = result.groupby(["fold", "split"]).size().unstack(fill_value=0)
    if not (counts.get("training", pd.Series(dtype=int)) == 80).all():
        raise AssertionError(f"Training segments per fold are not 80: {counts}")
    if not (counts.get("validation", pd.Series(dtype=int)) == 20).all():
        raise AssertionError(f"Validation segments per fold are not 20: {counts}")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(counts.to_string())
    print(result.merge(segments[['segment', 'near_2_5m', 'near_5_10m']], on='segment')
          .groupby('fold')[['near_2_5m', 'near_5_10m']].sum().to_string())
    print(f"Wrote {len(result)} segments to {output}\nSHA256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=Path("/data2/sh224764/waymo_perception_v2/derived/front_near/segments.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("/data2/sh224764/waymo_perception_v2/derived/front_near/research/folds_5.csv"))
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    make_folds(args.source, args.output, args.seed)
