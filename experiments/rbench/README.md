# RBench ARX5 dual-arm checkpoint inference

Use `scripts/rbench_dual_infer.py` with the FastWAM Python environment and the
Wan2.2-TI2V-5B VAE used for training. Set `DIFFSYNTH_MODEL_BASE_PATH` to the
directory containing the Wan assets. The script calls FastWAM's
`load_checkpoint()` and `infer_action()`.

## Run inference from a FastWAM `.pt`

From the FastWAM repository root:

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python scripts/rbench_dual_infer.py infer \
  --checkpoint /path/to/fastwam_4050.pt \
  --config /path/to/resolved-config.yaml \
  --stats /path/to/dataset_stats.json \
  --text-cache /path/to/text_cache \
  --episode /path/to/B-ROT-INSERT-01/data/chunk-000/episode_000097.parquet \
  --tasks /path/to/B-ROT-INSERT-01/meta/tasks.jsonl \
  --frame 0 \
  --output actions.npy
```

Pass the **resolved FastWAM training configuration**, the statistics from the same
run, and the text cache covering the episode instruction. The ARX5 configuration
uses three cameras, 14-dimensional state and action, and a 32-step action chunk.
The inference scheduler uses the action shift in the configuration. This command
defaults to CUDA, BF16, 10 denoising steps and inference seed 42.

To supply a captured observation, replace `--episode`, `--tasks` and `--frame`
with `--observation observation.npz`. The NPZ contains `cam_high`,
`cam_left_wrist` and `cam_right_wrist` as 480 × 640 × 3 RGB uint8 arrays,
`state` as a 14-element joint-state vector and `instruction` as a scalar
Unicode string matching a cached instruction.

The output is a float32 NumPy array of shape `[32, 14]` in the dataset's units
and order. Each row contains the left arm's six absolute joint targets and
finger gap in metres, followed by the same fields for the right arm. The command
performs offline inference on one observation. Running a closed-loop evaluation
requires supplying successive observations and applying action chunks inside
the RBench environment.

## Export and verify an RLinf DCP

If the checkpoint is still in RLinf's distributed format:

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python scripts/rbench_dual_infer.py export \
  --dcp /path/to/global_step_4050/actor/dcp_checkpoint \
  --checkpoint /path/to/fastwam_4050.pt
```

The exported file contains the MoT and proprioception encoder weights in
FastWAM's native format. The runtime loads the frozen VAE from the Wan assets
and uses cached text embeddings.

Add `--dcp /path/to/global_step_4050/actor/dcp_checkpoint` to the inference
command for a one-time conversion check. It loads the source expert tensors
separately, verifies the frozen VAE and all exported tensors, and requires the
same action chunk before and after denormalization on the same observation and
with the same inference seed.
