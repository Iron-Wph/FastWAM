"""Verify a real FastWAM mixed ARX-5 batch against its LeRobot episode rows."""

import argparse
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import default_collate
from torchvision.transforms.functional import resize, to_tensor

from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import MultiLeRobotDataset
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.utils import misc
from fastwam.utils.config_resolvers import register_default_resolvers
from prepare_rbench import write_json

ROOT = Path(__file__).resolve().parents[1]
CAMERA_PANELS = (
    ("cam_high", (256, 320), slice(0, 256), slice(0, 320)),
    ("cam_left_wrist", (128, 160), slice(256, 384), slice(0, 160)),
    ("cam_right_wrist", (128, 160), slice(256, 384), slice(160, 320)),
)
ARM_ORDER = [
    name
    for side in ("left", "right")
    for name in (*[f"{side}/joint{i}" for i in range(1, 7)], f"{side}/finger_gap_m")
]


def check_schema_and_holdout(sources):
    total_episodes = 0
    total_frames = 0
    task_count = 0
    for item in sources.values():
        root = Path(item["dataset_dir"])
        meta = json.loads((root / "meta/info.json").read_text())
        episodes = {
            row["episode_index"]: row
            for row in map(json.loads, (root / "meta/episodes.jsonl").read_text().splitlines())
        }
        names = meta["features"]
        assert all(names[k]["names"] == ARM_ORDER for k in ("actions", "state"))
        assert meta["codebase_version"] == "v2.1" and meta["fps"] == 20
        for episode in item["val"]:
            ep_file = root / meta["data_path"].format(
                episode_chunk=episode // meta["chunks_size"], episode_index=episode
            )
            parquet = pq.ParquetFile(ep_file)
            assert parquet.metadata.num_rows == episodes[episode]["length"]
            assert set((*[key for key, *_ in CAMERA_PANELS], "actions", "state")) <= set(
                parquet.schema_arrow.names
            )
        total_episodes += len(episodes)
        total_frames += sum(row["length"] for row in episodes.values())
        task_count += 1
    return {"tasks": task_count, "episodes": total_episodes, "frames": total_frames}


def check_numeric(sample, raw, stats, indices):
    for key, field, column in (("action", "action", "actions"), ("proprio", "state", "state")):
        expected = torch.tensor(raw[column].take(indices).to_pylist(), dtype=torch.float32)
        norm = stats[field]["default"]
        scale = 1.0 / (torch.tensor(norm["global_std"]) + 1e-8)
        bias = -torch.tensor(norm["global_mean"]) * scale
        torch.testing.assert_close(
            sample[key], (expected * scale + bias).clamp(-5, 5), rtol=2e-6, atol=2e-6
        )


def check_camera_panels(sample, parquet, source_rows):
    raw = next(parquet.iter_batches(
        batch_size=33, columns=[key for key, *_ in CAMERA_PANELS], use_threads=False
    ))
    for name, panel_size, rows, cols in CAMERA_PANELS:
        pictures = [
            to_tensor(Image.open(io.BytesIO(row["bytes"])).convert("RGB"))
            for row in raw[name].take(source_rows).to_pylist()
        ]
        images = (torch.stack(pictures) * 255).to(torch.uint8).float() / 255
        expected = resize(resize(images, [240, 320], antialias=True), panel_size, antialias=True)
        torch.testing.assert_close(
            sample["video"][:, :, rows, cols], (expected.permute(1, 0, 2, 3) - 0.5) / 0.5,
            rtol=2e-6, atol=2e-6,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="rbench_dual_arx5")
    args = parser.parse_args()

    torch.set_num_threads(1)
    out = Path(os.environ["RBENCH_DUAL_FASTWAM_ARTIFACTS"])
    loader_run = out / "native-loader-pilot"
    loader_run.mkdir(exist_ok=True)
    misc.register_work_dir(str(loader_run))
    register_default_resolvers()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={args.task}"])
    OmegaConf.resolve(cfg)
    assert cfg.model.action_dit_config.action_dim == cfg.model.proprio_dim == 14
    manifest = json.loads((out / "episode_split.json").read_text())
    sources = {task["task"]: task for task in manifest["tasks"]}
    stats = json.loads((out / "dataset_stats.json").read_text())
    coverage = check_schema_and_holdout(sources)
    checks = []

    for split in ("train", "val"):
        selected = {
            sources[t]["dataset_dir"]: sources[t][split][0]
            for t in ("B-ROT-INSERT-01", "B-CUP-SEARCH-01")
        }
        data = OmegaConf.create(OmegaConf.to_container(cfg.data[split], resolve=True))
        data.dataset_dirs = list(selected)

        def select_pilot_episodes(dataset_dirs, episodes, **kwargs):
            assert all(selected[path] in episodes[path] for path in dataset_dirs)
            narrowed = {path: [selected[path]] for path in dataset_dirs}
            return MultiLeRobotDataset(dataset_dirs=dataset_dirs, episodes=narrowed, **kwargs)

        with patch.object(BaseLerobotDataset, "multi_dataset_cls", staticmethod(select_pilot_episodes)):
            optimized = instantiate(data, presample_images=True)
            reference = instantiate(data, presample_images=False)

        batch_samples = []
        offset = 0
        for child in optimized.lerobot_dataset.multi_dataset._datasets:
            episode = selected[str(child.root)]
            source = child.meta.episodes[episode]
            path = child.root / child.meta.get_data_file_path(episode)
            parquet = pq.ParquetFile(path)
            raw_numeric = parquet.read(columns=["actions", "state"], use_threads=False)
            n = child.num_frames
            assert n == source["length"] == raw_numeric.num_rows
            for frame in (0, n // 2, n - 1):
                sample = optimized._get(offset + frame)
                baseline = reference._get(offset + frame)
                for key, value in sample.items():
                    if torch.is_tensor(value):
                        torch.testing.assert_close(value, baseline[key], rtol=0, atol=0)
                    else:
                        assert value == baseline[key]
                assert sample["prompt"] == DEFAULT_PROMPT.format(task=source["tasks"][0])
                assert sample["video"].shape == (3, 9, 384, 320)
                assert sample["action"].shape == sample["proprio"].shape == (32, 14)
                assert sample["context"].shape == (data.context_len, 4096)
                check_numeric(sample, raw_numeric, stats, [min(n - 1, frame + i) for i in range(32)])
            batch_samples.append(optimized._get(offset))
            check_camera_panels(batch_samples[-1], parquet, list(range(0, 33, 4)))
            offset += n
            checks.append({"split": split, "task": child.root.name, "episode": episode, "windows": 3})
            print("Verified", checks[-1], flush=True)

        batch = default_collate(batch_samples)
        assert batch["video"].shape == (2, 3, 9, 384, 320)
        assert batch["action"].shape == batch["proprio"].shape == (2, 32, 14)
        assert batch["context"].shape == (2, data.context_len, 4096)
    write_json(out / "native_loader_audit.json", {"source": coverage, "checks": checks})


if __name__ == "__main__":
    main()
