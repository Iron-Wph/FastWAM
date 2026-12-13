# RBench Single-Arm and Dual-Arm FastWAM Evaluation & Training

This repository integrates both **RBench single-arm (`panda_gripper`, 8-DoF)** and **dual-arm (`arx5_bimanual`, 14-DoF)** training configurations, RLinf DCP checkpoint export, offline inference parity verification, and the decoupled HTTP evaluation server (`fastwam.eval.server`).

## Checkpoints & Precomputed Assets (`EDuoLong/fastwam`)

Ready-to-evaluate checkpoints, dataset statistics, precomputed Wan2.2 T5 text embeddings, and the shared frozen `Wan2.2_VAE.pth` are hosted at [`EDuoLong/fastwam`](https://huggingface.co/EDuoLong/fastwam):

```bash
huggingface-cli download EDuoLong/fastwam --local-dir ./fastwam-eval
```

| Variant | Path in `EDuoLong/fastwam` | Embodiment / DoF | Chunk / Hz | Video Size / Cameras | Action Shift | Denoise Steps |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| Single-arm Panda | `single_arm/global_step_65877` | `panda_gripper` (8D `joint_abs`) | `32` / `20 Hz` | `192 x 512` horizontal (`image`, `wrist_image`) | `1.0` | `10` |
| Dual-arm ARX5 | `dual_arm/global_step_17500` | `arx5_bimanual` (14D `joint_abs`) | `32` / `20 Hz` | `384 x 320` mosaic (`cam_high`, `cam_left_wrist`, `cam_right_wrist`) | `5.0` | `10` |

## 1. Closed-Loop RBench Evaluation (Decoupled HTTP Server + Simulator)

Start the FastWAM HTTP server on GPU 0 using `fastwam.eval.server` (or `scripts/rbench_eval_server.py`). Set `DIFFSYNTH_MODEL_BASE_PATH` to the parent directory containing `Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth` and `DIFFSYNTH_SKIP_DOWNLOAD=true`. When `--config`, `--stats`, and `--text-cache` are omitted, `fastwam.eval.server` automatically locates sibling `resolved-*.yaml`, `dataset_stats.json`, and `text_cache/` in the checkpoint directory (and automatically picks `single_arm` vs `dual_arm` by reading `model.proprio_dim`).

### Single-Arm Panda (`global_step_65877`)

Terminal 1 (model GPU 0):

```bash
CUDA_VISIBLE_DEVICES=0 \
DIFFSYNTH_MODEL_BASE_PATH=./fastwam-eval/wan \
DIFFSYNTH_SKIP_DOWNLOAD=true \
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python -u -m fastwam.eval.server \
  --checkpoint ./fastwam-eval/single_arm/global_step_65877/fastwam_65877.pt \
  --port 8781 --device cuda:0 --denoise-steps 10 --seed 42
```

Terminal 2 (RBench environment on GPU 1, using unified `policy/wam/fastwam` in `RBench`):

```bash
cd /path/to/RBench
RBENCH_FASTWAM_ENDPOINT=http://127.0.0.1:8781 \
python -u -m rbench.runner \
  --layout /path/to/RBench-Layouts/embodiments/panda_gripper/layouts/<task>/<scene>/0.json \
  --difficulty realtime \
  --physics-profile frozen \
  --control-hz 20 \
  --gpu-id 1 \
  --policy-factory policy.wam.fastwam.client:build_single_arm_policy \
  --evaluation-method-kind wam \
  --evaluation-method fastwam \
  --evaluation-checkpoint global_step_65877 \
  --save-replay \
  --output ./eval_single_out
```

### Dual-Arm ARX5 (`global_step_17500`)

Terminal 1 (model GPU 0):

```bash
CUDA_VISIBLE_DEVICES=0 \
DIFFSYNTH_MODEL_BASE_PATH=./fastwam-eval/wan \
DIFFSYNTH_SKIP_DOWNLOAD=true \
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python -u -m fastwam.eval.server \
  --checkpoint ./fastwam-eval/dual_arm/global_step_17500/fastwam_17500.pt \
  --port 8781 --device cuda:0 --denoise-steps 10 --seed 42
```

*(Pass `--legacy-bimanual-metadata` if connecting to an older pre-clean-code PR #285 RBench client that expects `contract.arm_order == "physical_left_right"`.)*

Terminal 2 (RBench environment on GPU 1, unified runner or legacy batch CLI):

```bash
# Option A: unified RBench runner (`policy/wam/fastwam`)
cd /path/to/RBench
RBENCH_FASTWAM_ENDPOINT=http://127.0.0.1:8781 \
python -u -m rbench.runner \
  --layout /path/to/RBench-Layouts/embodiments/dual_arx5_gripper/layouts/<task>/<scene>/0.json \
  --difficulty realtime \
  --physics-profile frozen \
  --control-hz 20 \
  --gpu-id 1 \
  --policy-factory policy.wam.fastwam.client:build_bimanual_policy \
  --evaluation-method-kind wam \
  --evaluation-method fastwam \
  --evaluation-checkpoint global_step_17500 \
  --save-replay \
  --output ./eval_dual_out

# Option B: batch evaluation CLI (`--policy fastwam-bimanual`)
cd /path/to/RBench
RBENCH_FASTWAM_ENDPOINT=http://127.0.0.1:8781 \
python -u -m rbench.evaluation.vla \
  --run \
  --policy fastwam-bimanual \
  --checkpoint arx5-dual-13tasks-shift5-step17500 \
  --tier realtime \
  --endpoint http://127.0.0.1:8781 \
  --gpu 1 \
  --local-layouts /path/to/layouts \
  --asset-root /path/to/assets \
  --task B-ROT-INSERT-01 \
  --scene warehouse \
  --batch-size 1 \
  --results ./eval_dual_out \
  --save-replay
```

## 2. RLinf DCP Export & Offline Inference Parity (`scripts/rbench_infer.py`)

Both single-arm and dual-arm RLinf FSDP2 checkpoints share the same export and offline verification tool (`scripts/rbench_dual_infer.py` is retained for backwards compatibility):

```bash
# Export RLinf distributed checkpoint (mot + proprio_encoder)
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python scripts/rbench_infer.py export \
  --dcp /path/to/global_step_65877/actor/dcp_checkpoint \
  --checkpoint /path/to/fastwam_65877.pt

# Run offline inference from an NPZ observation (with optional zero-tolerance --dcp check)
DIFFSYNTH_MODEL_BASE_PATH=./fastwam-eval/wan DIFFSYNTH_SKIP_DOWNLOAD=true \
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python scripts/rbench_infer.py infer \
  --checkpoint ./fastwam-eval/dual_arm/global_step_17500/fastwam_17500.pt \
  --observation ./fastwam-eval/dual_arm/global_step_17500/parity_obs.npz \
  --output actions.npy
```

For LeRobot Parquet episodes, replace `--observation` with `--episode <episode.parquet> --tasks <meta/tasks.jsonl> --frame 0`.

## 3. Data Preparation & Training Configurations

Distributed multi-node FSDP2 SFT training for both RBench single-arm and dual-arm FastWAM runs in [`Iron-Wph/RLinf_v0.4`](https://github.com/Iron-Wph/RLinf_v0.4), consuming the LeRobot v2.1 datasets, prepared statistics/text caches, and `fastwam` dataset package (including optional `RBENCH_SMOKE_EPISODES` episode filtering for `--smoke` runs) from this repository.

### Preparing Dataset Statistics & T5 Text Cache

```bash
# Single-arm Panda (32 tasks)
RBENCH_DATA_ROOT=/path/to/rbench_single \
RBENCH_FASTWAM_ARTIFACTS=/path/to/single_artifacts \
RBENCH_ACTION_DIT_PATH=/path/to/ActionDiT_8d.pt \
DIFFSYNTH_MODEL_BASE_PATH=/path/to/wan \
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python scripts/prepare_rbench.py --task rbench_official

# Dual-arm ARX5 (13 tasks)
RBENCH_DUAL_DATA_ROOT=/path/to/rbench_dual \
RBENCH_DUAL_FASTWAM_ARTIFACTS=/path/to/dual_artifacts \
DIFFSYNTH_MODEL_BASE_PATH=/path/to/wan \
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python scripts/prepare_rbench.py --task rbench_dual_arx5

# Optional: verify dual-arm loader parity against raw LeRobot parquet rows
RBENCH_DUAL_DATA_ROOT=/path/to/rbench_dual \
RBENCH_DUAL_FASTWAM_ARTIFACTS=/path/to/dual_artifacts \
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python scripts/check_rbench_dual_batch.py
```

### Configurations

- **Single-arm Panda (32 tasks, 8-DoF, `action_scheduler.infer_shift=1.0`, `context_len=128`)**:
  - Data config: `configs/data/rbench_mixed_32.yaml`
  - Task & RLinf configs: `configs/task/rbench_official.yaml`, `configs/rbench_fsdp2_probe.yaml`, `scripts/train_rbench_16gpu.sh`
- **Dual-arm ARX5 (13 tasks, 14-DoF, `action_scheduler.infer_shift=5.0`, `context_len=160`)**:
  - Data config: `configs/data/rbench_dual_13.yaml`
  - Task config (for `prepare_rbench.py` / `check_rbench_dual_batch.py` / `train.py`): `configs/task/rbench_dual_arx5.yaml` (uses `RBENCH_DUAL_DATA_ROOT`, `RBENCH_DUAL_FASTWAM_ARTIFACTS`, and optional `RBENCH_DUAL_ACTION_DIT_PATH`)
  - Standalone config: `configs/rbench_dual_arx5.yaml` (uses `RBENCH_DUAL_DATA_ROOT`, `RBENCH_DUAL_STATS_PATH`, `RBENCH_DUAL_TEXT_CACHE`, and optional `RBENCH_ACTION_DIT_PATH`)
