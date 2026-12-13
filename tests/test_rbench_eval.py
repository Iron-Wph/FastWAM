"""Unit tests for unified single-arm and dual-arm RBench FastWAM configs, contracts, and server."""

import hashlib
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fastwam.eval import (
    BIMANUAL_PROTOCOL,
    DEFAULT_BIMANUAL_CONTRACT,
    DEFAULT_PROMPT,
    DEFAULT_SINGLE_CONTRACT,
    SINGLE_ARM_PROTOCOL,
    DualArx5FastwamInputs,
    HttpPolicyClient,
    PandaFastwamInputs,
    build_server_metadata,
    load_contract,
    make_server,
    resolve_model_files,
)
from fastwam.eval.transport import WORK_FINISHED_HEADER, _decode_png, _encode_png


def _write_stats(path: Path, dim: int):
    mean = [float(i + 1) * 0.1 for i in range(dim)]
    std = [float(i + 2) * 0.25 for i in range(dim)]
    payload = {
        "action": {
            "default": {
                "global_mean": mean,
                "global_std": std,
                "global_min": [-1.0] * dim,
                "global_max": [1.0] * dim,
            }
        },
        "state": {
            "default": {
                "global_mean": mean,
                "global_std": std,
                "global_min": [-1.0] * dim,
                "global_max": [1.0] * dim,
            }
        },
    }
    path.write_text(json.dumps(payload))


def _write_text_cache(cache_dir: Path, instruction: str, context_len: int, text_dim: int = 4096):
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt = DEFAULT_PROMPT.format(task=instruction)
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    ctx = torch.ones((context_len, text_dim), dtype=torch.bfloat16)
    mask = torch.zeros((context_len,), dtype=torch.bool)
    mask[:5] = True
    torch.save({"context": ctx, "mask": mask}, cache_dir / f"{digest}.t5_len{context_len}.wan22ti2v5b.pt")


def _build_single_cfg(stats_path: Path, text_dir: Path):
    return OmegaConf.create(
        {
            "data": {
                "train": {
                    "shape_meta": {
                        "images": [
                            {"key": "image", "source_key": "image", "raw_shape": [3, 480, 640], "shape": [3, 192, 256]},
                            {"key": "wrist_image", "source_key": "wrist_image", "raw_shape": [3, 480, 640], "shape": [3, 192, 256]},
                        ],
                        "action": [{"key": "default", "source_key": "actions", "raw_shape": 8, "shape": 8}],
                        "state": [{"key": "default", "source_key": "state", "raw_shape": 8, "shape": 8}],
                    },
                    "num_frames": 33,
                    "global_sample_stride": 1,
                    "video_size": [192, 512],
                    "concat_multi_camera": "horizontal",
                    "context_len": 128,
                    "pretrained_norm_stats": str(stats_path),
                    "text_embedding_cache_dir": str(text_dir),
                    "processor": {
                        "_target_": "fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor",
                        "shape_meta": {
                            "images": [
                                {"key": "image", "source_key": "image", "raw_shape": [3, 480, 640], "shape": [3, 192, 256]},
                                {"key": "wrist_image", "source_key": "wrist_image", "raw_shape": [3, 480, 640], "shape": [3, 192, 256]},
                            ],
                            "action": [{"key": "default", "source_key": "actions", "raw_shape": 8, "shape": 8}],
                            "state": [{"key": "default", "source_key": "state", "raw_shape": 8, "shape": 8}],
                        },
                        "num_obs_steps": 33,
                        "num_output_cameras": 2,
                        "action_output_dim": 8,
                        "proprio_output_dim": 8,
                        "action_state_transforms": None,
                        "use_stepwise_action_norm": False,
                        "norm_default_mode": "z-score",
                        "norm_exception_mode": None,
                        "action_state_merger": {
                            "_target_": "fastwam.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign"
                        },
                        "train_transforms": [
                            {"_target_": "fastwam.datasets.lerobot.transforms.image.ToTensor"},
                            {"_target_": "torchvision.transforms.Resize", "size": [192, 256]},
                        ],
                        "val_transforms": [
                            {"_target_": "fastwam.datasets.lerobot.transforms.image.ToTensor"},
                            {"_target_": "torchvision.transforms.Resize", "size": [192, 256]},
                        ],
                    },
                },
                "val": None,
            },
            "model": {
                "proprio_dim": 8,
                "video_dit_config": {"text_dim": 4096},
                "action_dit_config": {"action_dim": 8},
                "action_scheduler": {"infer_shift": 1.0},
            },
        }
    )


def _build_dual_cfg(stats_path: Path, text_dir: Path):
    imgs = [
        {"key": k, "source_key": k, "raw_shape": [3, 480, 640], "shape": [3, 240, 320]}
        for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")
    ]
    dataset = {
        "shape_meta": {
            "images": imgs,
            "action": [{"key": "default", "source_key": "actions", "raw_shape": 14, "shape": 14}],
            "state": [{"key": "default", "source_key": "state", "raw_shape": 14, "shape": 14}],
        },
        "num_frames": 33,
        "global_sample_stride": 1,
        "video_size": [384, 320],
        "concat_multi_camera": "robotwin",
        "context_len": 160,
        "pretrained_norm_stats": str(stats_path),
        "text_embedding_cache_dir": str(text_dir),
        "processor": {
            "_target_": "fastwam.datasets.lerobot.processors.fastwam_processor.FastWAMProcessor",
            "shape_meta": {
                "images": imgs,
                "action": [{"key": "default", "source_key": "actions", "raw_shape": 14, "shape": 14}],
                "state": [{"key": "default", "source_key": "state", "raw_shape": 14, "shape": 14}],
            },
            "num_obs_steps": 33,
            "num_output_cameras": 3,
            "action_output_dim": 14,
            "proprio_output_dim": 14,
            "action_state_transforms": None,
            "use_stepwise_action_norm": False,
            "norm_default_mode": "z-score",
            "norm_exception_mode": None,
            "action_state_merger": {
                "_target_": "fastwam.datasets.lerobot.transforms.action_state_merger.ConcatLeftAlign"
            },
            "train_transforms": [
                {"_target_": "fastwam.datasets.lerobot.transforms.image.ToTensor"},
                {"_target_": "torchvision.transforms.Resize", "size": [240, 320]},
            ],
            "val_transforms": [
                {"_target_": "fastwam.datasets.lerobot.transforms.image.ToTensor"},
                {"_target_": "torchvision.transforms.Resize", "size": [240, 320]},
            ],
        },
    }
    return OmegaConf.create(
        {
            "data": {"train": dataset, "val": dataset},
            "model": {
                "proprio_dim": 14,
                "video_dit_config": {"text_dim": 4096},
                "action_dit_config": {"action_dim": 14},
                "action_scheduler": {"infer_shift": 5.0},
            },
        }
    )


def test_contracts_and_metadata(tmp_path):
    single_contract = load_contract(DEFAULT_SINGLE_CONTRACT)
    assert single_contract.protocol == SINGLE_ARM_PROTOCOL
    assert single_contract.total_dimension == 8
    s_meta = build_server_metadata(
        single_contract,
        checkpoint=tmp_path / "fastwam_65877.pt",
        denoise_steps=10,
        infer_shift=1.0,
        seed=42,
    )
    assert s_meta["protocol"] == SINGLE_ARM_PROTOCOL
    assert s_meta["action_dim"] == 8
    assert s_meta["action_horizon"] == 32
    assert s_meta["chunk_size"] == 32
    assert s_meta["control_hz"] == 20
    assert s_meta["contract"]["arms"][0]["arm_id"] == "panda"
    assert len(s_meta["contract"]["arms"][0]["joint_names"]) == 7

    dual_contract = load_contract(DEFAULT_BIMANUAL_CONTRACT)
    assert dual_contract.protocol == BIMANUAL_PROTOCOL
    assert dual_contract.total_dimension == 14
    d_meta = build_server_metadata(
        dual_contract,
        checkpoint=tmp_path / "fastwam_17500.pt",
        denoise_steps=10,
        infer_shift=5.0,
        seed=42,
    )
    assert "arm_order" not in d_meta["contract"]
    assert [(a["arm_id"], len(a["joint_names"]), a["wrist_view"]) for a in d_meta["contract"]["arms"]] == [
        ("left", 6, "wrist_left"),
        ("right", 6, "wrist_right"),
    ]
    d_meta_legacy = build_server_metadata(
        dual_contract,
        checkpoint=tmp_path / "fastwam_17500.pt",
        denoise_steps=10,
        infer_shift=5.0,
        seed=42,
        legacy_bimanual_metadata=True,
    )
    assert d_meta_legacy["contract"]["arm_order"] == "physical_left_right"


def test_resolve_model_files_preserves_symlink_dir(tmp_path):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob_ckpt = blobs / "deadbeef"
    blob_ckpt.write_bytes(b"placeholder")

    snap = tmp_path / "snapshots" / "single_arm" / "global_step_65877"
    snap.mkdir(parents=True)
    ckpt_link = snap / "fastwam_65877.pt"
    ckpt_link.symlink_to(blob_ckpt)

    stats = snap / "dataset_stats.json"
    _write_stats(stats, 8)
    tc = snap / "text_cache"
    _write_text_cache(tc, "Pick cube.", 128)
    cfg = _build_single_cfg(stats, tc)
    OmegaConf.save(cfg, snap / "resolved-fastwam.yaml")

    ckpt_dir, cfg_path, stats_path, tc_path, contract_path, loaded = resolve_model_files(ckpt_link)
    assert ckpt_dir == snap
    assert cfg_path == snap / "resolved-fastwam.yaml"
    assert stats_path == stats
    assert tc_path == tc
    assert contract_path == DEFAULT_SINGLE_CONTRACT
    assert int(loaded.model.proprio_dim) == 8


def test_single_and_dual_input_preprocessors(tmp_path):
    s_stats = tmp_path / "s_stats.json"
    s_tc = tmp_path / "s_tc"
    _write_stats(s_stats, 8)
    _write_text_cache(s_tc, "Pick up the block.", 128)
    s_in = PandaFastwamInputs(_build_single_cfg(s_stats, s_tc), s_stats, s_tc)
    s_obs = {
        "main_rgb": np.full((480, 640, 3), 255, dtype=np.uint8),
        "wrist_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
        "state": np.zeros((8,), dtype=np.float32),
        "prompt": "Pick up the block.",
    }
    assert f'DEFAULT_PROMPT = "{DEFAULT_PROMPT}"' in (
        REPO_ROOT / "src/fastwam/datasets/lerobot/robot_video_dataset.py"
    ).read_text()
    s_prep = s_in.prepare(s_obs)
    assert s_prep["input_image"].shape == (3, 192, 512)
    assert torch.allclose(s_prep["input_image"][:, :, :256], torch.ones(3, 192, 256))
    assert torch.allclose(s_prep["input_image"][:, :, 256:], -torch.ones(3, 192, 256))
    assert s_prep["proprio"].shape == (1, 8)
    assert s_prep["context"].shape == (128, 4096)
    assert torch.all(s_prep["context"][5:] == 0)
    assert torch.all(s_prep["context_mask"])

    d_stats = tmp_path / "d_stats.json"
    d_tc = tmp_path / "d_tc"
    _write_stats(d_stats, 14)
    _write_text_cache(d_tc, "Insert bridge.", 160)
    d_in = DualArx5FastwamInputs(_build_dual_cfg(d_stats, d_tc), d_stats, d_tc)
    d_obs = {
        "main_rgb": np.full((480, 640, 3), 255, dtype=np.uint8),
        "left_wrist_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
        "right_wrist_rgb": np.full((480, 640, 3), 127, dtype=np.uint8),
        "state": np.zeros((14,), dtype=np.float32),
        "prompt": "Insert bridge.",
    }
    d_prep = d_in.prepare(d_obs)
    assert d_prep["input_image"].shape == (3, 384, 320)
    assert d_prep["proprio"].shape == (1, 14)
    assert d_prep["context"].shape == (160, 4096)
    assert torch.all(d_prep["context"][5:] == 0)
    assert torch.all(d_prep["context_mask"])


def test_transport_png_roundtrip_pil_and_http_server(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    b64_pil = _encode_png(img, "main_rgb", use_cv2=False)
    decoded_pil = _decode_png(b64_pil, "main_rgb", use_cv2=False)
    assert np.array_equal(decoded_pil, img)

    contract = load_contract(DEFAULT_BIMANUAL_CONTRACT)
    meta = build_server_metadata(
        contract,
        checkpoint=tmp_path / "fastwam_17500.pt",
        denoise_steps=10,
        infer_shift=5.0,
        seed=42,
    )

    def fake_backend(obs):
        if obs["request_id"] == 99:
            raise ValueError("synthetic failure")
        return {
            "env_id": obs["env_id"],
            "episode_id": obs["episode_id"],
            "request_id": obs["request_id"],
            "actions": np.zeros((32, 14), dtype=np.float32),
            "model_inference_s": 0.01,
        }

    srv = make_server("127.0.0.1", 0, fake_backend, meta)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        client = HttpPolicyClient(f"http://127.0.0.1:{srv.server_port}", timeout_s=10)
        assert client.metadata()["protocol"] == BIMANUAL_PROTOCOL
        reply = client.infer(
            {
                "env_id": 0,
                "episode_id": "ep-1",
                "request_id": 1,
                "main_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
                "left_wrist_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
                "right_wrist_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
                "state": [0.0] * 14,
                "prompt": "test",
            }
        )
        assert np.asarray(reply["actions"]).shape == (32, 14)

        with pytest.raises(RuntimeError, match="Policy HTTP 500") as exc_info:
            client.infer(
                {
                    "env_id": 0,
                    "episode_id": "ep-1",
                    "request_id": 99,
                    "main_rgb": np.zeros((480, 640, 3), dtype=np.uint8),
                    "state": [0.0] * 14,
                    "prompt": "test",
                }
            )
        http_err = exc_info.value.__cause__
        assert http_err.headers.get(WORK_FINISHED_HEADER) == "1"
    finally:
        srv.shutdown()
        srv.server_close()


def test_hydra_compose_rbench_configs(monkeypatch, tmp_path):
    from hydra import compose, initialize_config_dir

    monkeypatch.setenv("RBENCH_DATA_ROOT", str(tmp_path / "single"))
    monkeypatch.setenv("RBENCH_FASTWAM_ARTIFACTS", str(tmp_path / "single_art"))
    monkeypatch.setenv("RBENCH_DUAL_DATA_ROOT", str(tmp_path / "dual"))
    monkeypatch.setenv("RBENCH_DUAL_FASTWAM_ARTIFACTS", str(tmp_path / "dual_art"))
    monkeypatch.setenv("RBENCH_DUAL_STATS_PATH", str(tmp_path / "dual_stats.json"))
    monkeypatch.setenv("RBENCH_DUAL_TEXT_CACHE", str(tmp_path / "dual_text"))
    monkeypatch.setenv("RBENCH_ACTION_DIT_PATH", str(tmp_path / "action_dit.pt"))

    with initialize_config_dir(version_base=None, config_dir=str(REPO_ROOT / "configs")):
        s_cfg = compose(config_name="rbench_fsdp2_probe")
        d_cfg = compose(config_name="rbench_dual_arx5")
        s_task = compose(config_name="train", overrides=["task=rbench_official"])
        d_task = compose(config_name="train", overrides=["task=rbench_dual_arx5"])

    assert len(s_cfg.data.train.dataset_dirs) == 32
    assert int(s_cfg.model.proprio_dim) == 8
    assert int(s_cfg.data.train.context_len) == 128
    assert float(s_cfg.model.action_scheduler.infer_shift) == 1.0

    assert len(d_cfg.data.train.dataset_dirs) == 13
    assert int(d_cfg.model.proprio_dim) == 14
    assert int(d_cfg.data.val.context_len) == 160
    assert d_cfg.data.val.concat_multi_camera == "robotwin"
    assert float(d_cfg.model.action_scheduler.infer_shift) == 5.0

    assert len(s_task.data.train.dataset_dirs) == 32
    assert int(s_task.model.proprio_dim) == 8
    assert len(d_task.data.train.dataset_dirs) == 13
    assert int(d_task.model.proprio_dim) == 14
    assert int(d_task.model.action_dit_config.action_dim) == 14
    assert float(d_task.model.action_scheduler.train_shift) == 5.0
    assert float(d_task.model.action_scheduler.infer_shift) == 5.0
    assert d_task.data.train.pretrained_norm_stats == str(tmp_path / "dual_art" / "dataset_stats.json")
    assert d_task.data.train.text_embedding_cache_dir == str(tmp_path / "dual_art" / "text")


def test_base_lerobot_dataset_smoke_episodes_hook(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset

    recorded = {}

    class FakeMeta:
        def __init__(self, repo_id, root):
            self.repo_id = repo_id
            self.root = root
            self.fps = 20
            self.total_episodes = 20

    class FakeMultiDataset:
        def __init__(self, dataset_dirs, episodes, **_):
            recorded["episodes"] = {k: list(v) for k, v in episodes.items()}
            self._datasets = [
                SimpleNamespace(
                    episode_data_index={
                        "from": torch.tensor([0]),
                        "to": torch.tensor([10]),
                    }
                )
                for _ in dataset_dirs
            ]

    shape_meta = {
        "images": [{"key": "image", "source_key": "image", "raw_shape": [3, 480, 640], "shape": [3, 192, 256]}],
        "action": [{"key": "default", "source_key": "actions", "raw_shape": 8, "shape": 8}],
        "state": [{"key": "default", "source_key": "state", "raw_shape": 8, "shape": 8}],
    }
    ds_dir = str(tmp_path / "TASK-A")
    monkeypatch.setattr(BaseLerobotDataset, "metadata_cls", FakeMeta)
    monkeypatch.setattr(BaseLerobotDataset, "multi_dataset_cls", FakeMultiDataset)

    # Unset -> strict no-op, full training split preserved
    monkeypatch.delenv("RBENCH_SMOKE_EPISODES", raising=False)
    BaseLerobotDataset(
        dataset_dirs=[ds_dir],
        shape_meta=shape_meta,
        action_size=32,
        obs_size=33,
        val_set_proportion=0.05,
        is_training_set=True,
    )
    train_eps = recorded["episodes"][ds_dir]
    assert len(train_eps) == 19

    # Valid smoke episode inside split -> narrows to single episode
    manifest = tmp_path / "smoke.json"
    manifest.write_text(json.dumps({"TASK-A": {"episode": train_eps[0]}}))
    monkeypatch.setenv("RBENCH_SMOKE_EPISODES", str(manifest))
    BaseLerobotDataset(
        dataset_dirs=[ds_dir],
        shape_meta=shape_meta,
        action_size=32,
        obs_size=33,
        val_set_proportion=0.05,
        is_training_set=True,
    )
    assert recorded["episodes"][ds_dir] == [train_eps[0]]

    # Smoke episode outside split -> raises ValueError
    outside_ep = next(i for i in range(20) if i not in train_eps)
    manifest.write_text(json.dumps({"TASK-A": {"episode": outside_ep}}))
    with pytest.raises(ValueError, match="outside the configured split"):
        BaseLerobotDataset(
            dataset_dirs=[ds_dir],
            shape_meta=shape_meta,
            action_size=32,
            obs_size=33,
            val_set_proportion=0.05,
            is_training_set=True,
        )


def test_rbench_infer_npz_helpers(tmp_path):
    import rbench_infer

    s_npz = tmp_path / "single.npz"
    np.savez(
        s_npz,
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        wrist_image=np.zeros((480, 640, 3), dtype=np.uint8),
        state=np.zeros((8,), dtype=np.float32),
        instruction=np.array("Place object."),
    )
    s_args = type("Args", (), {"observation": s_npz, "episode": None})()
    s_obs = rbench_infer.read_observation(s_args, is_bimanual=False)
    assert s_obs["prompt"] == "Place object." and "image" in s_obs

    d_npz = tmp_path / "dual.npz"
    np.savez(
        d_npz,
        cam_high=np.zeros((480, 640, 3), dtype=np.uint8),
        cam_left_wrist=np.zeros((480, 640, 3), dtype=np.uint8),
        cam_right_wrist=np.zeros((480, 640, 3), dtype=np.uint8),
        state=np.zeros((14,), dtype=np.float32),
        instruction=np.array("Lift bridge."),
    )
    d_args = type("Args", (), {"observation": d_npz, "episode": None})()
    d_obs = rbench_infer.read_observation(d_args, is_bimanual=True)
    assert d_obs["prompt"] == "Lift bridge." and "cam_high" in d_obs
