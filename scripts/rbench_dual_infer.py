"""Export an RLinf FastWAM DCP and run RBench dual-arm inference with FastWAM."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms import functional as TF

from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ACTION_DIM = 14
HORIZON = 32


def read_dcp(path, sections):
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


def export_checkpoint(dcp, checkpoint):
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    weights = read_dcp(dcp, ("mot", "proprio_encoder"))
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=checkpoint.parent, prefix=f".{checkpoint.name}.") as temporary:
        torch.save(weights, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        # Hard-link the finished file. A simultaneous export cannot overwrite it.
        os.link(temporary.name, checkpoint)
    print(json.dumps({name: len(tensors) for name, tensors in weights.items()}), flush=True)


def make_model(cfg, device):
    model = instantiate(
        cfg.model,
        model_dtype=torch.bfloat16,
        device=device,
        load_text_encoder=False,
        skip_dit_load_from_pretrain=True,
        action_dit_pretrained_path=None,
    )
    return model.eval()


def load_native(model, checkpoint, reference=None):
    payload = model.load_checkpoint(str(checkpoint))
    # The upstream MoT loader uses strict=False. Verify every key and tensor here.
    for name in ("mot", "proprio_encoder"):
        check_weights(getattr(model, name), payload[name], name)
    if reference is not None:
        for branch in ("video", "action"):
            prefix = f"mixtures.{branch}."
            exported = {key.removeprefix(prefix): value for key, value in payload["mot"].items()
                        if key.startswith(prefix)}
            check_tensors(exported, reference[f"{branch}_expert"], branch)
        check_tensors(payload["proprio_encoder"], reference["proprio_encoder"], "proprio_encoder")
    return {name: len(payload[name]) for name in ("mot", "proprio_encoder")}


def check_weights(module, expected, name):
    actual = module.state_dict()
    check_tensors(actual, expected, name, allow_cast=True)


def check_tensors(actual, expected, name, *, allow_cast=False):
    if actual.keys() != expected.keys():
        missing = sorted(expected.keys() - actual.keys())[:5]
        extra = sorted(actual.keys() - expected.keys())[:5]
        raise ValueError(f"{name}: key mismatch; missing={missing}, extra={extra}")
    for key, value in actual.items():
        source = expected[key]
        if allow_cast:
            source = source.to(dtype=value.dtype)
        if value.dtype != source.dtype or not torch.equal(value.cpu(), source):
            raise ValueError(f"{name}.{key}: tensor mismatch")


def read_observation(args):
    if args.observation:
        with np.load(args.observation, allow_pickle=False) as data:
            return {key: data[key] for key in CAMERAS}, data["state"], str(data["instruction"].item())
    import pyarrow.parquet as pq

    columns = [*CAMERAS, "state", "task_index"]
    with pq.ParquetFile(args.episode) as episode:
        offset = args.frame
        for batch in episode.iter_batches(batch_size=64, columns=columns):
            if offset < batch.num_rows:
                row = batch.slice(offset, 1).to_pylist()[0]
                break
            offset -= batch.num_rows
        else:
            raise IndexError(f"Frame {args.frame} is outside {args.episode}")
    tasks = (json.loads(line) for line in args.tasks.read_text().splitlines())
    task = next(item["task"] for item in tasks if item["task_index"] == row["task_index"])
    cameras = {}
    for key in CAMERAS:
        with Image.open(io.BytesIO(row[key]["bytes"])) as image:
            cameras[key] = np.array(image.convert("RGB"))
    return cameras, row["state"], task


def prepare_inputs(cfg, args):
    dataset = cfg.data.val
    if (
        tuple(item.source_key for item in dataset.shape_meta.images) != CAMERAS
        or tuple(dataset.video_size) != (384, 320)
        or dataset.concat_multi_camera != "robotwin"
        or dataset.num_frames != HORIZON + 1
        or cfg.model.proprio_dim != ACTION_DIM
        or cfg.model.action_dit_config.action_dim != ACTION_DIM
    ):
        raise ValueError("Expected the RBench ARX5 dual-arm RoboTwin configuration")
    cameras, state, instruction = read_observation(args)
    processor = instantiate(dataset.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(args.stats)))

    views = []
    resize = ((256, 320), (128, 160), (128, 160))
    for key, meta, size in zip(CAMERAS, dataset.shape_meta.images, resize):
        image = torch.from_numpy(cameras[key]).permute(2, 0, 1)
        if image.dtype != torch.uint8 or tuple(image.shape) != tuple(meta.raw_shape):
            raise ValueError(f"{key}: expected RGB uint8 with CHW shape {tuple(meta.raw_shape)}")
        for transform in processor.val_transforms:
            image = transform(image)
        views.append(TF.resize(image, list(size), antialias=True))
    mosaic = torch.cat((views[0], torch.cat(views[1:], dim=-1)), dim=-2)
    state = torch.as_tensor(state, dtype=torch.float32)
    if state.shape != (ACTION_DIM,) or not torch.isfinite(state).all():
        raise ValueError("Expected one finite 14-dimensional absolute joint state")
    state_key = dataset.shape_meta.state[0].key
    state_batch = processor.action_state_transform({"state": {state_key: state.unsqueeze(0)}})
    proprio = processor.normalizer.forward(state_batch)["state"][state_key]
    action_key = dataset.shape_meta.action[0].key
    action_normalizer = processor.normalizer.normalizers["action"][action_key]

    prompt = DEFAULT_PROMPT.format(task=instruction)
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    cache_file = args.text_cache / f"{prompt_hash}.t5_len{dataset.context_len}.wan22ti2v5b.pt"
    cached = torch.load(cache_file, map_location="cpu", weights_only=True)
    mask = cached["mask"].bool()
    context = cached["context"].clone()
    if context.shape != (dataset.context_len, cfg.model.video_dit_config.text_dim):
        raise ValueError(f"Invalid embedding shape in {cache_file}")
    if mask.shape != (dataset.context_len,) or not torch.isfinite(context).all():
        raise ValueError(f"Invalid embedding or mask in {cache_file}")
    context[~mask] = 0
    inputs = dict(
        prompt=None, context=context, context_mask=torch.ones_like(mask),
        input_image=mosaic.mul(2).sub(1), proprio=proprio,
        action_horizon=HORIZON, num_inference_steps=args.denoise_steps,
        seed=args.seed, rand_device="cpu",
    )
    return inputs, action_normalizer, instruction


@torch.inference_mode()
def predict(model, inputs, normalizer):
    normalized = model.infer_action(**inputs)["action"]
    actions = normalizer.backward(normalized).float()
    if actions.shape != (HORIZON, ACTION_DIM) or not torch.isfinite(actions).all():
        raise ValueError("Model did not return a finite 32 × 14 action chunk")
    return normalized, actions


def infer(args):
    cfg = OmegaConf.load(args.config)
    inputs, normalizer, instruction = prepare_inputs(cfg, args)
    report = {"instruction": instruction, "seed": args.seed, "denoise_steps": args.denoise_steps,
              "action_infer_shift": float(cfg.model.action_scheduler.infer_shift)}
    reference = None
    if args.dcp:
        model = make_model(cfg, args.device)
        # Load independent DCP expert namespaces as the reference, before using
        # the native file or its export mapping. Verify the frozen VAE as well.
        sections = ("video_expert", "action_expert", "proprio_encoder", "vae")
        reference = read_dcp(args.dcp, sections)
        check_weights(model.vae, reference.pop("vae"), "vae")
        for name, weights in reference.items():
            getattr(model, name).load_state_dict(weights, strict=True)
        before, before_actions = predict(model, inputs, normalizer)
        counts = {name: len(weights) for name, weights in reference.items()}
        del model, weights

    model = make_model(cfg, args.device)
    report["loaded_tensors"] = load_native(model, args.checkpoint, reference)
    del reference
    after, actions = predict(model, inputs, normalizer)
    if args.dcp:
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        torch.testing.assert_close(actions, before_actions, rtol=0, atol=0)
        report["reference_dcp_tensors"] = counts
        report["exported_weights_match_dcp"] = True
        report["normalized_max_abs_error"] = (after - before).abs().max().item()
        report["action_max_abs_error"] = (actions - before_actions).abs().max().item()
        report["frozen_vae_matches_dcp"] = True
    report["action_shape"] = list(actions.shape)
    np.save(args.output, actions.numpy())
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--dcp", type=Path, required=True)
    export.add_argument("--checkpoint", type=Path, required=True)
    run = commands.add_parser("infer")
    run.add_argument("--dcp", type=Path, help="Also load the source DCP and compare predictions")
    for name in ("config", "checkpoint", "stats", "text-cache", "output"):
        run.add_argument(f"--{name}", type=Path, required=True)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--observation", type=Path, help="NPZ with three RGB cameras, state and instruction")
    source.add_argument("--episode", type=Path, help="RBench LeRobot episode Parquet file")
    run.add_argument("--tasks", type=Path, help="LeRobot meta/tasks.jsonl for --episode")
    run.add_argument("--frame", type=int, default=0)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--denoise-steps", type=int, default=10)
    run.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "export":
        export_checkpoint(args.dcp, args.checkpoint)
    else:
        if (args.episode and not args.tasks) or args.frame < 0 or args.denoise_steps < 1:
            parser.error("--episode requires --tasks; use a nonnegative frame and positive denoise steps")
        infer(args)


if __name__ == "__main__":
    main()
