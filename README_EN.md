# People Flow Analytics with YOLO26 and Multi-Object Tracking

[中文](README.md) | English | [Deutsch](README_DE.md)

A fixed-camera people-flow analysis project. This is the V2 default branch, not the original YOLOv8 Rock–Paper–Scissors webcam demo. For that project, use the [V1 release](https://github.com/roclee2692/my_yoloV8/releases/tag/v1.0.0-rps-yolov8) (`v1.0.0-rps-yolov8`) and [legacy source notes](legacy/rps_yolov8/README.md). V1 data, weights and outputs are not in the V2 working tree; their own license terms still apply.

## Status: V2 Phase 11

- Installable Python package, strict YAML configuration and `people-flow` CLI.
- Verified downloading of YOLOv8n/YOLO26n weights, person-class filtering and ByteTrack/BoT-SORT tracking. Track IDs can fragment or switch; they are not real-world person identities.
- Annotated MP4, per-frame tracks, effective configuration, logs and runtime metrics.
- Directional finite-line crossing counts with track-age, displacement, cooldown and short-gap rules; event CSV and evidence JPEGs.
- Polygon ROI occupancy, entries, exits and dwell estimates. Only observed footpoints count toward current-frame occupancy.
- MOT17 sequence/ground-truth validation, MP4 conversion with full frame-count readback, and shared counting/ROI algorithms for GT and predictions. Error metrics and one-to-one IoU-based ID switches require suitable labels.
- YAML-driven A/B/C model–tracker experiment matrix, per-run records and `comparison.csv`.
- Phase 9 evidence-based training-readiness decision; Phase 10 local Streamlit dashboard; Phase 11 structured report pipeline.

## Installation

Python ≥ 3.10 is declared in [pyproject.toml](pyproject.toml); CI uses Python 3.11. Install the dependencies in a fresh environment. Network access is required for first-time installation and asset downloads.

Linux/macOS and Windows PowerShell, respectively:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,dashboard]"
```

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,dashboard]"
```

## Quick start and outputs

The Ultralytics sample video is downloaded, not bundled with Git. The script verifies pinned sizes and SHA-256 digests. Run it before the demo:

```bash
people-flow validate-config --config configs/base.yaml
python scripts/download_phase3_assets.py
people-flow run --source data/samples/People-counting-compressed.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device cpu --output-dir runs/demo
people-flow run --source data/samples/People-counting-compressed.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device 0 --output-dir runs/counting_demo --counting-line 100 500 1100 500 --enter-side positive
people-flow run --source data/samples/People-counting-compressed.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device 0 --output-dir runs/roi_demo --roi-name entrance_area --roi-point 100 100 --roi-point 1100 100 --roi-point 1100 650 --roi-point 100 650
```

The first run uses CPU; the following `--device 0` examples require CUDA (use `--device cpu` when appropriate). You may select `yolov8n.pt` or `botsort.yaml`. Unsupported model names do not silently fall back; custom weights must exist. Use `--overwrite` explicitly for existing CLI output directories.

Line direction defines positive/negative sides; reverse `--enter-side` to swap entry and exit. A counted trajectory must actually cross the finite line and satisfy configured thresholds. ROI vertices must form a polygon of at least three points; the boundary is included. Short track gaps may extend a dwell episode but do not add an unobserved person to occupancy.

Outputs include `annotated.mp4`, `tracks.csv`, `run_config.yaml`, `runtime_metrics.json` and `run.log`. Line counting adds `events.csv` and evidence images; ROI adds `occupancy.csv`, `dwell_times.csv` and `summary.json`.

## MOT17 and evaluation

Obtain the official dataset separately, subject to its license, extract to `data/raw/MOT17/`, and convert the sequence. See [data policy](data/README.md) for the official source and directory layout. Run inference on the converted video to produce `tracks.csv` before invoking evaluation:

```bash
python scripts/prepare_mot17.py --root data/raw/MOT17 --split train
python scripts/mot_sequence_to_video.py --sequence data/raw/MOT17/train/MOT17-04-SDP --output data/interim/MOT17-04-SDP.mp4
people-flow run --source data/interim/MOT17-04-SDP.mp4 --model yolo26n.pt --tracker bytetrack.yaml --classes 0 --device cpu --output-dir runs/MOT17-04-SDP
python scripts/evaluate_experiment.py --mot-sequence data/raw/MOT17/train/MOT17-04-SDP --predicted-tracks runs/MOT17-04-SDP/tracks.csv --output-dir runs/MOT17-04-SDP/evaluation --counting-line 100 500 1100 500 --roi-point 100 100 --roi-point 1100 100 --roi-point 1100 650 --roi-point 100 650
```

Ground truth and predictions use the same event and ROI code; eligibility filters apply to annotated pedestrians. Error fields stay unavailable without GT, and `count_mape` is null if its GT denominator is zero. See [Phase 7](docs/architecture/PHASE7_GROUND_TRUTH_EVALUATION.md).

## Historical baseline and training decision (Phases 8–9)

The recorded RTX 4060 Laptop GPU A/B/C experiment used a checksum-verified **downloaded** Ultralytics sample, which has no labeled ground truth. All GT-dependent error metrics and ID switches were null, not zero. The sequential trial included a cold start and used Ultralytics 8.4.37, whereas the current dependency pins 8.4.114. It cannot establish an accuracy ranking or a general speed advantage. See [experiment matrix](docs/architecture/PHASE8_EXPERIMENT_MATRIX.md) and [baseline results](docs/experiments/BASELINE_RESULTS.md).

With the downloaded inputs and a suitable CUDA environment:

```bash
python scripts/run_baseline.py --config configs/experiments/baseline.yaml --project-root .
python scripts/assess_training_readiness.py --comparison runs/experiments/comparison.csv --output runs/training/phase9_readiness.json
```

The documented readiness decision is `deferred` with `training_allowed: false`. No training claim follows from the unlabeled sample. See [Phase 9 decision](docs/experiments/PHASE9_TRAINING_DECISION.md).

## Dashboard and reports (Phases 10–11)

```bash
python -m streamlit run dashboard/app.py
people-flow report --run-dir runs/experiments/C_yolo26n_botsort --provider deterministic
```

The local dashboard at `http://localhost:8501` supports video input, geometry configuration, progress, visualization and artifact downloads, and warns if GT is missing. Device availability depends on the Python/Torch environment. With overwrite disabled, duplicate dashboard run IDs produce new suffixed directories. See [Phase 10](docs/architecture/PHASE10_DASHBOARD.md).

The report command reads only `summary.json`, `runtime_metrics.json` and `evaluation.json`; it writes `report.md` and `report_metadata.json`. The deterministic provider records `llm_used: false`. An explicitly configured OpenAI-compatible endpoint can supply narrative accepted only after schema and no-digit validation; exact numeric metrics are inserted from validated JSON, but narrative interpretation still needs review. The historical validation used the deterministic provider; external adapter tests use mocks, not a live LLM. See [Phase 11](docs/architecture/PHASE11_LLM_REPORT.md).

## Quality checks

```bash
ruff check .
pytest -q
python -m mypy src tests scripts
```

The [CI run for the pre-audit V2 revision](https://github.com/roclee2692/my_yoloV8/actions/runs/31258265238) succeeded. CI runs Ruff, pytest and mypy on `src tests`; the local command above also checks scripts. CI uses synthetic/small tests without a GPU, model weights or the official sample download. It is not a labeled accuracy evaluation.

## Data and license

Source datasets, input videos and model files are intentionally excluded from the V2 tree; generated outputs are local under `runs/`. The project retains its [MIT license](LICENSE), which does not override the terms of data, dependencies or models. Ultralytics uses applicable AGPL-3.0 or Enterprise terms; consult the [official licensing page](https://www.ultralytics.com/license), [data policy](data/README.md) and [V1 audit](docs/audit/V1_REPOSITORY_AUDIT.md). Use footage only with authorization, restrict access to identifiable footage and outputs, and do not use this project for identity recognition.
