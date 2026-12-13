"""Prepare RBench LeRobot v2.1 artifacts with the FastWAM training pipeline."""
import argparse
import hashlib
from inspect import signature
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import (
    LeRobotDatasetMetadata,
    MultiLeRobotDataset,
    get_episode_data_index,
)
from fastwam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json
from fastwam.utils.config_resolvers import register_default_resolvers

ROOT = Path(__file__).resolve().parents[1]


def write_text(path, content):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        temp.write(content)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2) + "\n")


def project_numeric_dataset(dataset_dirs, episodes, **_):
    # Keep the official split and episode indexing. Only the statistics pass
    # skips materializing the training image columns in Arrow.
    multi = MultiLeRobotDataset.__new__(MultiLeRobotDataset)
    multi._datasets = []
    for dataset_dir in dataset_dirs:
        root = Path(dataset_dir)
        meta = LeRobotDatasetMetadata(repo_id=dataset_dir, root=root)
        indices = episodes[dataset_dir]
        offsets = get_episode_data_index(meta.episodes, indices)
        multi._datasets.append(SimpleNamespace(
            root=root,
            meta=meta,
            episodes=indices,
            episode_data_index=offsets,
            num_episodes=len(indices),
            num_frames=int(offsets["to"][-1]),
        ))
    return multi


def open_numeric_split(cfg):
    with patch.object(BaseLerobotDataset, "multi_dataset_cls", staticmethod(project_numeric_dataset)):
        return BaseLerobotDataset(
            dataset_dirs=list(cfg.dataset_dirs),
            shape_meta=OmegaConf.to_container(cfg.shape_meta, resolve=True),
            action_size=cfg.num_frames - 1,
            obs_size=cfg.num_frames,
            val_set_proportion=cfg.val_set_proportion,
            is_training_set=cfg.is_training_set,
            global_sample_stride=cfg.global_sample_stride,
        )


def prepare_stats(cfg):
    stats_path = Path(cfg.data.train.pretrained_norm_stats)
    if stats_path != Path(cfg.data.val.pretrained_norm_stats):
        raise ValueError("The two splits must load the same training statistics.")
    output_dir = stats_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    train = open_numeric_split(cfg.data.train)
    val = open_numeric_split(cfg.data.val)
    task_splits = []
    expected_rows = {}
    shape_meta = cfg.data.train.shape_meta
    features = [
        (m.source_key, "image", (m.raw_shape[1], m.raw_shape[2], m.raw_shape[0]))
        for m in shape_meta.images
    ]
    numeric_dims = {
        m.source_key: m.raw_shape
        for field in (shape_meta.action, shape_meta.state)
        for m in field
    }
    features.extend((key, "float32", (dim,)) for key, dim in numeric_dims.items())
    for train_task, val_task in zip(train.multi_dataset._datasets, val.multi_dataset._datasets, strict=True):
        meta = train_task.meta
        train_ids = set(train_task.episodes)
        val_ids = set(val_task.episodes)
        if meta.fps != 20 or train_task.root != val_task.root or train_ids & val_ids:
            raise ValueError(f"Invalid frame rate or overlapping splits for {train_task.root}")
        if train_ids | val_ids != set(meta.episodes):
            raise ValueError(f"Splits do not cover all episodes for {train_task.root}")
        for key, dtype, shape in features:
            feature = meta.features.get(key, {})
            if feature.get("dtype") != dtype or tuple(feature.get("shape", ())) != shape:
                raise ValueError(f"Unexpected {key} schema in {train_task.root}: {feature}")
        task_splits.append({
            "task": train_task.root.name,
            "dataset_dir": str(train_task.root),
            "train": train_task.episodes,
            "val": val_task.episodes,
        })
        for episode in train_task.episodes:
            path = train_task.root / meta.get_data_file_path(episode)
            expected_rows[str(path)] = meta.episodes[episode]["length"]

    read_table = pq.read_table
    verified_paths = set()

    def read_numeric_columns(path):
        table = read_table(path, columns=list(numeric_dims), use_threads=False)
        if table.num_rows != expected_rows[str(path)]:
            raise ValueError(f"Parquet row count differs from the training manifest: {path}")
        for column, dim in numeric_dims.items():
            values = table[column].combine_chunks()
            if not pa.types.is_fixed_size_list(values.type):
                if not (np.diff(values.offsets.to_numpy()) == dim).all():
                    raise ValueError(f"Unexpected {column} lengths in {path}")
            elif values.type.list_size != dim:
                raise ValueError(f"Unexpected {column} width in {path}")
            if values.null_count or not np.isfinite(values.flatten().to_numpy()).all():
                raise ValueError(f"Invalid {column} values in {path}")
        verified_paths.add(str(path))
        return table

    processor = instantiate(cfg.data.train.processor)
    start = time.monotonic()
    with patch.object(pq, "read_table", read_numeric_columns):
        stats = train.get_dataset_stats(processor)

    if verified_paths != expected_rows.keys():
        missing = sorted(expected_rows.keys() - verified_paths)
        raise ValueError(f"Stats did not read {len(missing)} training episodes: {missing[:3]}")
    train_count = train.multi_dataset.num_episodes
    val_count = val.multi_dataset.num_episodes
    if stats["num_episodes"] != train_count or stats["num_transition"] != sum(expected_rows.values()):
        raise ValueError("FastWAM reported incomplete statistics.")
    for field in ("action", "state"):
        values = stats[field]["default"]
        dim = shape_meta[field][0].raw_shape
        if any(value.shape[-1] != dim or not torch.isfinite(value).all() for value in values.values()):
            raise ValueError(f"Invalid {field} statistics.")
        if not (values["global_std"] > 0).all():
            raise ValueError(f"Degenerate {field} standard deviation.")
    processor.set_normalizer_from_stats(stats)

    with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        save_dataset_stats_to_json(stats, str(temp_path))
        temp_path.replace(stats_path)
    finally:
        temp_path.unlink(missing_ok=True)
    write_json(output_dir / "episode_split.json", {
        "seed": signature(BaseLerobotDataset).parameters["seed"].default,
        "val_set_proportion": cfg.data.train.val_set_proportion,
        "action_window": cfg.data.train.num_frames - 1,
        "tasks": task_splits,
    })
    report = {
        "tasks": len(task_splits),
        "training_episodes": train_count,
        "validation_episodes": val_count,
        "training_frames": stats["num_transition"],
        "elapsed_s": round(time.monotonic() - start, 2),
    }
    write_json(output_dir / "stats_verified.json", report)
    print("Statistics verified", report, flush=True)


def prepare_text(cfg, task, reuse_config):
    from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
    from precompute_text_embeds import _model_id_to_enc_id, _read_unique_prompts

    train = cfg.data.train
    val = cfg.data.val
    cache = Path(train.text_embedding_cache_dir)
    if cache != Path(val.text_embedding_cache_dir) or train.context_len != val.context_len:
        raise ValueError("Train and validation must use the same text cache and context length.")
    cache.mkdir(parents=True, exist_ok=True)

    prompts = _read_unique_prompts(list(dict.fromkeys([*train.dataset_dirs, *val.dataset_dirs])))
    enc_id = _model_id_to_enc_id(cfg.model.model_id)
    expected = {
        prompt: f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()}.t5_len{train.context_len}.{enc_id}.pt"
        for prompt in prompts
    }
    reused = 0
    if reuse_config:
        previous = OmegaConf.load(reuse_config)
        defaults = {"redirect_common_files": True}
        model_keys = ("model_id", "tokenizer_model_id", "redirect_common_files")
        same_encoder = all(previous.model.get(key, defaults.get(key)) == cfg.model.get(key, defaults.get(key))
                           for key in model_keys)
        if not same_encoder or previous.data.train.context_len != train.context_len:
            raise ValueError("The previous cache used a different text encoder or context length.")
        source = Path(previous.data.train.text_embedding_cache_dir)
        for filename in expected.values():
            dest = cache / filename
            prior = source / filename
            if dest.is_file() or not prior.is_file():
                continue
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
                temp_path = Path(temp.name)
            try:
                shutil.copyfile(prior, temp_path)
                temp_path.replace(dest)
            finally:
                temp_path.unlink(missing_ok=True)
            reused += 1

    to_encode = sum(not (cache / filename).is_file() for filename in expected.values())
    if to_encode:
        subprocess.run([
            sys.executable, str(ROOT / "scripts/precompute_text_embeds.py"),
            f"task={task}", "+overwrite=false", f"hydra.run.dir={cache.parent / 'text-hydra'}",
        ], cwd=ROOT, check=True)

    lookup = SimpleNamespace(text_embedding_cache_dir=str(cache), context_len=train.context_len)
    max_tokens = 0
    for prompt in prompts:
        context, mask = RobotVideoDataset._get_cached_text_context(lookup, prompt)
        used = int(mask.sum())
        if (context.shape != (train.context_len, 4096) or context.dtype != torch.bfloat16
                or not torch.isfinite(context).all() or not 0 < used < train.context_len):
            raise ValueError(f"Invalid or potentially truncated text embedding for {expected[prompt]}")
        max_tokens = max(max_tokens, used)
    report = {"verified": len(expected), "reused": reused, "encoded": to_encode, "max_tokens": max_tokens}
    write_json(cache.parent / "text_verified.json", report)
    print("Text cache verified", report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="rbench_official")
    parser.add_argument("--stage", choices=("stats", "text", "all"), default="all")
    parser.add_argument("--reuse-text-config", type=Path, help="Resolved FastWAM config for a compatible text cache.")
    args = parser.parse_args()

    register_default_resolvers()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={args.task}"])
    OmegaConf.resolve(cfg)
    torch.set_num_threads(1)
    if args.stage in ("all", "stats"):
        prepare_stats(cfg)
    if args.stage in ("all", "text"):
        prepare_text(cfg, args.task, args.reuse_text_config)

    artifact_dir = Path(cfg.data.train.pretrained_norm_stats).parent
    artifact_dir.mkdir(parents=True, exist_ok=True)
    write_text(artifact_dir / "resolved-config.yaml", OmegaConf.to_yaml(cfg, resolve=True))


if __name__ == "__main__":
    main()
