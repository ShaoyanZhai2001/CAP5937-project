# CAP5937 Project: Near-Range 3D Detection

This course project uses one front camera to detect nearby cars in 3D. When a car is very close or partly outside the image, its 3D box can disappear for a few frames. The code compares linear gap repair with a learned GRU on 500 Waymo FRONT clips. This is a research snapshot, not a turnkey training package.

## Data access

Obtain the data separately from the [Waymo Open Dataset](https://waymo.com/open/) using your own authorized account and follow the applicable dataset terms. This repository does not include images, video, point clouds, labels, predictions, or checkpoints. Do not commit those files here.

`metadata/waymo_front_subset.json` lists the 500 original segment IDs, source splits, zero-based held-out test folds, and FRONT frame ranges. Each range includes both endpoints and uses the source frame index and original timestamp in microseconds. `clip_interval` covers the full retained FRONT clip; `near_object_intervals` lists contiguous runs marked as containing a qualifying nearby object in the project's frame metadata. These are scene-level selection intervals, not car-only track intervals.

## Code map

- Dataset selection and preprocessing: `work/select_waymo_front_near.py`, `work/extract_waymo_front_near_full.py`, and `work/prepare_waymo_monocon_view.py`.
- Training and evaluation: `work/run_waymo_nested_cv.py`; threshold and causal comparisons: `work/retune_waymo_generator_thresholds.py` and `work/run_waymo_causal_forecast_cv.py`.
- Track repair: `work/repair_monocon_tracks.py` and `work/train_waymo_camera_trajectory_repair.py`.

The scripts retain paths and assumptions from the original experiment. Set paths to your own dataset and model installations before running. Training also expects locally prepared candidate/match tables, fold CSV, and external detector repositories or checkpoints; none are bundled. To reconstruct the fold table, write columns `fold,segment,split` using `test_fold,segment_id,source_split` from the JSON, respectively. Do not assume that a reconstructed CSV will match an original cache checksum. Full training was not re-run as part of packaging.
