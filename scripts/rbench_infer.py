#!/usr/bin/env python3
"""Export RLinf FastWAM DCP weights and run offline single-arm (8D) or dual-arm (14D) inference."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from hydra.utils import instantiate
from PIL import Image

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastwam.eval.server import (  # noqa: E402
    BIMANUAL_ACTION_DIM,
    BIMANUAL_TRAINING_CAMERAS,
    BIMANUAL_VIEW_KEYS,
    HORIZON,
    SINGLE_TRAINING_CAMERAS,
    SINGLE_VIEW_KEYS,
    load_fastwam_weights,
    load_inputs,
    resolve_model_files,
    skip_linear_init,
)


def read_dcp(path: Path, sections: tuple[str, ...]) -> dict:
    """Read specified module namespaces from an RLinf FSDP2 distributed checkpoint."""
    from torch.distributed.checkpoint import FileSystemReader, load
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = FileSystemReader(path)
    metadata = reader.read_metadata().state_dict_metadata
    state = {"fsdp_checkpoint": {"model": {name: {} for name in sections}}}
    for name, tensors in state["fsdp_checkpoint"]["model"].items():
        prefix = f"fsdp_checkpoint.model.{name}."
        for key, spec in metadata.items():
            if key.startswith(prefix):
                if not isinstance(spec, TensorStorageMetadata):
                    raise ValueError(f"Expected tensor metadata for {key}")
                tensors[key.removeprefix(prefix)] = torch.empty(spec.size, dtype=spec.properties.dtype)
        if not tensors:
            raise ValueError(f"DCP has no weights under {prefix}")
    load(state, storage_reader=reader)
    return state["fsdp_checkpoint"]["model"]


def export_checkpoint(dcp: Path, checkpoint: Path):
    """Export RLinf DCP MoT + proprio_encoder weights atomically to FastWAM .pt format."""
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    weights = read_dcp(dcp, ("mot", "proprio_encoder"))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=checkpoint.parent, prefix=f".{checkpoint.name}.", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            torch.save(weights, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp_path, checkpoint)
        finally:
            tmp_path.unlink(missing_ok=True)
    print(json.dumps({name: len(tensors) for name, tensors in weights.items()}), flush=True)


def check_tensors(actual: dict, expected: dict, name: str, *, allow_cast: bool = False):
    """Verify exact dictionary key and tensor value equality."""
    if actual.keys() != expected.keys():
        missing = sorted(expected.keys() - actual.keys())[:5]
        extra = sorted(actual.keys() - expected.keys())[:5]
        raise ValueError(f"{name}: key mismatch; missing={missing}, extra={extra}")
    for key, value in actual.items():
        source = expected[key].to(dtype=value.dtype) if allow_cast else expected[key]
        if value.dtype != source.dtype or not torch.equal(value.cpu(), source):
            raise ValueError(f"{name}.{key}: tensor mismatch")


def make_model(cfg, device: str):
    """Instantiate FastWAM eval model on target device without redundant CPU Linear random init."""
    with skip_linear_init():
        model = instantiate(
            cfg.model,
            model_dtype=torch.bfloat16,
            device=device,
            load_text_encoder=False,
            skip_dit_load_from_pretrain=True,
            action_dit_pretrained_path=None,
        )
    return model.eval()


def _extract_instruction(data) -> str:
    for field in ("prompt", "instruction"):
        if field in data:
            val = data[field]
            return str(val.item() if getattr(val, "ndim", -1) == 0 else val)
    raise KeyError("Observation NPZ must contain 'prompt' or 'instruction'")


def _resolve_camera_map(data_keys, is_bimanual: bool) -> tuple[str, ...]:
    if is_bimanual:
        if all(k in data_keys for k in BIMANUAL_VIEW_KEYS):
            return BIMANUAL_VIEW_KEYS
        if all(k in data_keys for k in BIMANUAL_TRAINING_CAMERAS):
            return BIMANUAL_TRAINING_CAMERAS
        raise KeyError(f"Expected {BIMANUAL_TRAINING_CAMERAS} or {BIMANUAL_VIEW_KEYS} in NPZ")
    if all(k in data_keys for k in SINGLE_VIEW_KEYS):
        return SINGLE_VIEW_KEYS
    if all(k in data_keys for k in SINGLE_TRAINING_CAMERAS):
        return SINGLE_TRAINING_CAMERAS
    raise KeyError(f"Expected {SINGLE_TRAINING_CAMERAS} or {SINGLE_VIEW_KEYS} in NPZ")


def read_observation(args, *, is_bimanual: bool) -> dict:
    """Load one single-arm or dual-arm observation from NPZ or LeRobot Parquet + tasks.jsonl."""
    if args.observation is not None:
        with np.load(args.observation, allow_pickle=False) as data:
            cam_keys = _resolve_camera_map(set(data.files), is_bimanual)
            obs = {k: np.array(data[k]) for k in cam_keys}
            obs["state"] = np.array(data["state"])
            obs["prompt"] = _extract_instruction(data)
            return obs

    import io
    import pyarrow.parquet as pq

    cam_cols = list(BIMANUAL_TRAINING_CAMERAS if is_bimanual else SINGLE_TRAINING_CAMERAS)
    columns = [*cam_cols, "state", "task_index"]
    with pq.ParquetFile(args.episode) as episode:
        offset = args.frame
        for batch in episode.iter_batches(batch_size=64, columns=columns):
            if offset < batch.num_rows:
                row = batch.slice(offset, 1).to_pylist()[0]
                break
            offset -= batch.num_rows
        else:
            raise IndexError(f"Frame {args.frame} is outside {args.episode}")

    tasks = (json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip())
    task = next(item["task"] for item in tasks if item["task_index"] == row["task_index"])
    obs = {"state": np.asarray(row["state"], dtype=np.float32), "prompt": task}
    for key in cam_cols:
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            obs[key] = np.array(image.convert("RGB"))
    return obs


@torch.inference_mode()
def predict(model, prepared: dict, action_normalizer, *, denoise_steps: int, seed: int, action_dim: int):
    """Run one deterministic FastWAM denoising rollout and return normalized and physical chunks."""
    normalized = model.infer_action(
        **prepared,
        prompt=None,
        action_horizon=HORIZON,
        num_inference_steps=denoise_steps,
        seed=seed,
        rand_device="cpu",
    )["action"]
    actions = action_normalizer.backward(normalized).float().cpu()
    if actions.shape != (HORIZON, action_dim) or not torch.isfinite(actions).all():
        raise ValueError(f"Model did not return a finite {HORIZON} x {action_dim} action chunk")
    return normalized.cpu(), actions


def _verify_native_against_dcp(model, checkpoint: Path, reference: dict):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for branch in ("video", "action"):
        prefix = f"mixtures.{branch}."
        exported = {k.removeprefix(prefix): v for k, v in payload["mot"].items() if k.startswith(prefix)}
        check_tensors(exported, reference[f"{branch}_expert"], branch)
    check_tensors(payload["proprio_encoder"], reference["proprio_encoder"], "proprio_encoder")
    for name in ("mot", "proprio_encoder"):
        check_tensors(getattr(model, name).state_dict(), payload[name], name, allow_cast=True)


def run_infer(args):
    """Run offline inference on a single observation with optional DCP parity validation."""
    _, _, stats_path, text_cache, _, cfg = resolve_model_files(
        args.checkpoint, config=args.config, stats=args.stats, text_cache=args.text_cache
    )
    inputs = load_inputs(cfg, stats_path, text_cache)
    is_bimanual = inputs.action_dim == BIMANUAL_ACTION_DIM
    observation = read_observation(args, is_bimanual=is_bimanual)
    prepared = inputs.prepare(observation)
    report = {
        "embodiment": "arx5_bimanual" if is_bimanual else "panda_gripper",
        "action_dim": inputs.action_dim,
        "instruction": observation["prompt"],
        "seed": args.seed,
        "denoise_steps": args.denoise_steps,
        "action_infer_shift": float(cfg.model.action_scheduler.infer_shift),
    }

    reference = None
    before_norm = before_actions = counts = None
    if args.dcp:
        dcp_model = make_model(cfg, args.device)
        sections = ("video_expert", "action_expert", "proprio_encoder", "vae")
        reference = read_dcp(args.dcp, sections)
        check_tensors(dcp_model.vae.state_dict(), reference.pop("vae"), "vae", allow_cast=True)
        for name, weights in reference.items():
            getattr(dcp_model, name).load_state_dict(weights, strict=True)
        before_norm, before_actions = predict(
            dcp_model,
            prepared,
            inputs.action_normalizer,
            denoise_steps=args.denoise_steps,
            seed=args.seed,
            action_dim=inputs.action_dim,
        )
        counts = {name: len(weights) for name, weights in reference.items()}
        del dcp_model

    model = make_model(cfg, args.device)
    report["loaded_tensors"] = load_fastwam_weights(model, args.checkpoint)
    if reference is not None:
        _verify_native_against_dcp(model, args.checkpoint, reference)
    del reference

    after_norm, actions = predict(
        model,
        prepared,
        inputs.action_normalizer,
        denoise_steps=args.denoise_steps,
        seed=args.seed,
        action_dim=inputs.action_dim,
    )
    if before_norm is not None:
        torch.testing.assert_close(after_norm, before_norm, rtol=0, atol=0)
        torch.testing.assert_close(actions, before_actions, rtol=0, atol=0)
        report["reference_dcp_tensors"] = counts
        report["exported_weights_match_dcp"] = True
        report["normalized_max_abs_error"] = (after_norm - before_norm).abs().max().item()
        report["action_max_abs_error"] = (actions - before_actions).abs().max().item()
        report["frozen_vae_matches_dcp"] = True

    report["action_shape"] = list(actions.shape)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, actions.numpy())
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    exp = commands.add_parser("export", help="Export RLinf DCP checkpoint to FastWAM .pt")
    exp.add_argument("--dcp", type=Path, required=True)
    exp.add_argument("--checkpoint", type=Path, required=True)

    run = commands.add_parser("infer", help="Run offline single-arm or dual-arm inference")
    run.add_argument("--dcp", type=Path, help="Optional source DCP for zero-tolerance parity verification")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--config", type=Path, default=None)
    run.add_argument("--stats", type=Path, default=None)
    run.add_argument("--text-cache", type=Path, default=None)
    run.add_argument("--output", type=Path, required=True)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--observation", type=Path, help="NPZ observation file")
    source.add_argument("--episode", type=Path, help="LeRobot episode Parquet file")
    run.add_argument("--tasks", type=Path, help="LeRobot meta/tasks.jsonl for --episode")
    run.add_argument("--frame", type=int, default=0)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--denoise-steps", type=int, default=10)
    run.add_argument("--device", default="cuda:0")

    args = parser.parse_args(argv)
    if args.command == "export":
        export_checkpoint(args.dcp, args.checkpoint)
    else:
        if (args.episode and not args.tasks) or args.frame < 0 or args.denoise_steps < 1:
            parser.error("--episode requires --tasks; use a nonnegative frame and positive denoise steps")
        run_infer(args)


if __name__ == "__main__":
    main()
