"""Unified HTTP evaluation server for single-arm Panda (8-DoF) and dual-arm ARX5 (14-DoF) FastWAM."""

import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchvision.transforms.functional import resize

from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

from .transport import make_server

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

SINGLE_ARM_PROTOCOL = "rbench.fastwam.panda.v1"
BIMANUAL_PROTOCOL = "rbench.fastwam.bimanual.v1"
HORIZON = 32
SINGLE_ARM_ACTION_DIM = 8
BIMANUAL_ACTION_DIM = 14
SINGLE_VIEW_KEYS = ("main_rgb", "wrist_rgb")
SINGLE_TRAINING_CAMERAS = ("image", "wrist_image")
BIMANUAL_VIEW_KEYS = ("main_rgb", "left_wrist_rgb", "right_wrist_rgb")
BIMANUAL_TRAINING_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
RAW_IMAGE_SHAPE = (3, 480, 640)
BIMANUAL_MOSAIC_SIZES = ((256, 320), (128, 160), (128, 160))

CONTRACTS_DIR = Path(__file__).with_name("contracts")
DEFAULT_SINGLE_CONTRACT = CONTRACTS_DIR / "panda_8dof.yaml"
DEFAULT_BIMANUAL_CONTRACT = CONTRACTS_DIR / "arx5_dual_14dof.yaml"


@contextmanager
def skip_linear_init():
    """Skip redundant CPU Linear random initialization when full checkpoint weights follow."""
    orig = torch.nn.Linear.reset_parameters
    torch.nn.Linear.reset_parameters = lambda self: None
    try:
        yield
    finally:
        torch.nn.Linear.reset_parameters = orig


def _ensure_runtime_env(ckpt_dir: Path | None = None):
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(4)
    if os.environ.get("DIFFSYNTH_MODEL_BASE_PATH"):
        return
    candidates = []
    if ckpt_dir is not None:
        candidates.extend([ckpt_dir / "wan", ckpt_dir.parent / "wan", ckpt_dir.parent.parent / "wan"])
    candidates.extend([Path.cwd() / "wan", Path(__file__).resolve().parents[3] / "wan"])
    for wan_root in candidates:
        if (wan_root / "Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth").is_file():
            os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(wan_root))
            os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
            return


@dataclass(frozen=True)
class FastwamContractSpec:
    """Validated 1-arm or 2-arm embodiment contract for FastWAM metadata and runtime checks."""

    arms: tuple[dict, ...]
    control_hz: int
    execute_steps: int
    clip_gripper_width: bool

    @property
    def total_dimension(self) -> int:
        return sum(
            len(arm["joint_names"]) + (len(arm["hand_joint_names"]) or 1)
            for arm in self.arms
        )

    @property
    def protocol(self) -> str:
        return SINGLE_ARM_PROTOCOL if len(self.arms) == 1 else BIMANUAL_PROTOCOL

    def metadata(self, *, legacy_bimanual_metadata: bool = False) -> dict:
        contract_dict = {
            "control_hz": self.control_hz,
            "execute_steps": self.execute_steps,
            "clip_gripper_width": self.clip_gripper_width,
            "arms": [dict(arm) for arm in self.arms],
        }
        if legacy_bimanual_metadata and len(self.arms) == 2:
            contract_dict["arm_order"] = "physical_left_right"
        return {"protocol": self.protocol, "contract": contract_dict}


def load_contract(path: Path) -> FastwamContractSpec:
    """Parse and validate a single-arm Panda or dual-arm ARX5 contract YAML."""
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True, throw_on_missing=True)
    if not isinstance(raw, dict):
        raise ValueError("Contract YAML must resolve to a mapping")
    cfg = raw.get("contract", raw)
    control_hz = int(cfg.get("control_hz", 20))
    execute_steps = int(cfg.get("execute_steps", HORIZON))
    clip_gripper_width = cfg.get("clip_gripper_width", True)
    if control_hz != 20 or execute_steps != HORIZON:
        raise ValueError("FastWAM requires control_hz=20 and execute_steps=32")
    if type(clip_gripper_width) is not bool:
        raise ValueError("clip_gripper_width must be boolean")

    arms_raw = cfg.get("arms")
    if not isinstance(arms_raw, list) or len(arms_raw) not in (1, 2):
        raise ValueError("FastWAM contract requires 1 or 2 arms")
    arms = []
    for row in arms_raw:
        arm_id = row["arm_id"]
        joints = list(row["joint_names"])
        hand_joints = list(row.get("hand_joint_names", []))
        wrist_view = row.get("wrist_view")
        gripper_encoding = row.get("gripper_encoding", "width_m")
        if (
            not isinstance(arm_id, str)
            or not arm_id.isidentifier()
            or not joints
            or gripper_encoding != "width_m"
            or not isinstance(wrist_view, str)
            or not wrist_view.startswith("wrist")
        ):
            raise ValueError(f"Invalid FastWAM arm contract entry: {row!r}")
        arms.append(
            {
                "arm_id": arm_id,
                "joint_names": joints,
                "hand_joint_names": hand_joints,
                "wrist_view": wrist_view,
                "gripper_encoding": gripper_encoding,
            }
        )
    spec = FastwamContractSpec(
        arms=tuple(arms),
        control_hz=control_hz,
        execute_steps=execute_steps,
        clip_gripper_width=clip_gripper_width,
    )
    if len(spec.arms) == 1 and spec.total_dimension != SINGLE_ARM_ACTION_DIM:
        raise ValueError("Single-arm Panda contract must have 8 dimensions")
    if len(spec.arms) == 2:
        if [(a["arm_id"], len(a["joint_names"]) + 1) for a in spec.arms] != [("left", 7), ("right", 7)]:
            raise ValueError("Dual-arm ARX5 contract must specify left/right 7-DoF arms")
    return spec


@lru_cache(maxsize=64)
def _cached_text_embedding(text_cache: Path, context_len: int, text_dim: int, instruction: str):
    prompt = DEFAULT_PROMPT.format(task=instruction)
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    path = text_cache / f"{digest}.t5_len{context_len}.wan22ti2v5b.pt"
    if not path.is_file():
        raise ValueError(f"No cached FastWAM embedding for instruction {instruction!r}")
    cached = torch.load(path, map_location="cpu", weights_only=True)
    context, mask = cached["context"].clone(), cached["mask"].bool()
    if (
        context.shape != (context_len, text_dim)
        or mask.shape != (context_len,)
        or not torch.isfinite(context).all()
    ):
        raise ValueError(f"Invalid FastWAM text embedding: {path}")
    context[~mask] = 0
    return context, torch.ones_like(mask)


class _BaseFastwamInputs:
    """Shared stats normalizer, proprio encoding, and cached text-embedding lookup."""

    def __init__(self, dataset, cfg, stats: Path, text_cache: Path, action_dim: int):
        self.processor = instantiate(dataset.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
        self.state_key = dataset.shape_meta.state[0].key
        action_key = dataset.shape_meta.action[0].key
        self.action_normalizer = self.processor.normalizer.normalizers["action"][action_key]
        self.context_len = int(dataset.context_len)
        self.text_dim = int(cfg.model.video_dit_config.text_dim)
        self.text_cache = Path(text_cache)
        self.action_dim = action_dim

    def context(self, instruction: str):
        context, mask = _cached_text_embedding(
            self.text_cache.resolve(), self.context_len, self.text_dim, instruction
        )
        return context.clone(), mask.clone()

    def _prepare_proprio_and_context(self, observation: dict):
        state_vec = torch.as_tensor(observation["state"], dtype=torch.float32)
        if state_vec.shape != (self.action_dim,) or not torch.isfinite(state_vec).all():
            raise ValueError(f"FastWAM requires a finite {self.action_dim}D joint-position state")
        transformed = self.processor.action_state_transform({"state": {self.state_key: state_vec[None]}})
        proprio = self.processor.normalizer.forward(transformed)["state"][self.state_key]
        instruction = observation.get("prompt")
        if instruction is None:
            instruction = observation.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("FastWAM requires a nonempty episode instruction")
        context, mask = self.context(instruction)
        return proprio, context, mask


class PandaFastwamInputs(_BaseFastwamInputs):
    """Two-camera horizontal concat (192x512) preprocessor for single-arm 8-DoF Panda."""

    def __init__(self, cfg, stats: Path, text_cache: Path):
        dataset = cfg.data.train
        cameras = dataset.shape_meta.images
        if (
            tuple(camera.source_key for camera in cameras) != SINGLE_TRAINING_CAMERAS
            or any(tuple(camera.shape) != (3, 192, 256) for camera in cameras)
            or tuple(dataset.video_size) != (192, 512)
            or dataset.concat_multi_camera != "horizontal"
            or dataset.global_sample_stride != 1
            or dataset.num_frames != HORIZON + 1
            or int(cfg.model.proprio_dim) != SINGLE_ARM_ACTION_DIM
            or int(cfg.model.action_dit_config.action_dim) != SINGLE_ARM_ACTION_DIM
            or dataset.processor.action_state_transforms
            or dataset.processor.get("delta_action_dim_mask")
        ):
            raise ValueError("Config does not match the trained FastWAM single-arm Panda contract")
        self.cameras = cameras
        super().__init__(dataset, cfg, stats, text_cache, SINGLE_ARM_ACTION_DIM)

    def prepare(self, observation: dict) -> dict:
        views = []
        for key, camera in zip(SINGLE_VIEW_KEYS, self.cameras, strict=True):
            raw_key = key if key in observation else ("image" if key == "main_rgb" else "wrist_image")
            rgb = np.asarray(observation[raw_key])
            height, width = camera.raw_shape[1:]
            if rgb.dtype != np.uint8 or rgb.shape != (height, width, 3):
                raise ValueError(f"{raw_key} must be {width}x{height} uint8 RGB")
            view = torch.from_numpy(rgb).permute(2, 0, 1)
            for transform in self.processor.val_transforms:
                view = transform(view)
            views.append(view)
        proprio, context, mask = self._prepare_proprio_and_context(observation)
        return {
            "input_image": torch.cat(views, dim=-1).mul(2).sub(1),
            "proprio": proprio,
            "context": context,
            "context_mask": mask,
        }


class DualArx5FastwamInputs(_BaseFastwamInputs):
    """Three-camera robotwin mosaic (384x320) preprocessor for dual-arm 14-DoF ARX5."""

    def __init__(self, cfg, stats: Path, text_cache: Path):
        dataset = cfg.data.get("val") or cfg.data.train
        if (
            tuple(meta.source_key for meta in dataset.shape_meta.images) != BIMANUAL_TRAINING_CAMERAS
            or any(tuple(meta.raw_shape) != RAW_IMAGE_SHAPE for meta in dataset.shape_meta.images)
            or tuple(dataset.video_size) != (384, 320)
            or dataset.concat_multi_camera != "robotwin"
            or dataset.num_frames != HORIZON + 1
            or dataset.global_sample_stride != 1
            or int(cfg.model.proprio_dim) != BIMANUAL_ACTION_DIM
            or int(cfg.model.action_dit_config.action_dim) != BIMANUAL_ACTION_DIM
            or any(
                len(fields) != 1 or int(fields[0].raw_shape) != BIMANUAL_ACTION_DIM
                for fields in (dataset.shape_meta.state, dataset.shape_meta.action)
            )
            or dataset.processor.action_state_transforms
            or dataset.processor.use_stepwise_action_norm
        ):
            raise ValueError("Config does not match the trained FastWAM dual-arm ARX5 contract")
        super().__init__(dataset, cfg, stats, text_cache, BIMANUAL_ACTION_DIM)

    def prepare(self, observation: dict) -> dict:
        views = []
        aliases = zip(BIMANUAL_VIEW_KEYS, BIMANUAL_TRAINING_CAMERAS, BIMANUAL_MOSAIC_SIZES, strict=True)
        for http_key, train_key, size in aliases:
            raw_key = http_key if http_key in observation else train_key
            rgb = np.asarray(observation[raw_key])
            if rgb.dtype != np.uint8 or rgb.shape != (RAW_IMAGE_SHAPE[1], RAW_IMAGE_SHAPE[2], 3):
                raise ValueError(f"{raw_key} must be 640x480 uint8 RGB")
            image = torch.from_numpy(rgb).permute(2, 0, 1)
            for transform in self.processor.val_transforms:
                image = transform(image)
            views.append(resize(image, list(size), antialias=True))
        mosaic = torch.cat((views[0], torch.cat(views[1:], dim=-1)), dim=-2)
        proprio, context, mask = self._prepare_proprio_and_context(observation)
        return {
            "input_image": mosaic.mul(2).sub(1),
            "proprio": proprio,
            "context": context,
            "context_mask": mask,
        }


def resolve_model_files(
    checkpoint: Path,
    config: Path | None = None,
    stats: Path | None = None,
    text_cache: Path | None = None,
    contract: Path | None = None,
) -> tuple[Path, Path, Path, Path, Path, object]:
    """Resolve config, stats, text-cache, and embodiment contract without dereferencing symlinks."""
    ckpt_dir = Path(os.path.abspath(checkpoint)).parent
    config_path = config
    if config_path is None:
        for name in ("resolved-fastwam.yaml", "resolved-config.yaml"):
            candidate = ckpt_dir / name
            if candidate.is_file():
                config_path = candidate
                break
    if config_path is None:
        raise FileNotFoundError(f"Could not find --config or resolved-*.yaml in {ckpt_dir}")

    cfg = OmegaConf.load(config_path)
    proprio_dim = int(cfg.model.proprio_dim)
    if proprio_dim not in (SINGLE_ARM_ACTION_DIM, BIMANUAL_ACTION_DIM):
        raise ValueError(f"Unsupported FastWAM proprio_dim={proprio_dim}; expected 8 or 14")

    stats_path = stats or (ckpt_dir / "dataset_stats.json")
    tc_path = text_cache
    if tc_path is None:
        tc_path = ckpt_dir / "text_cache" if (ckpt_dir / "text_cache").is_dir() else ckpt_dir / "text"

    contract_path = contract
    if contract_path is None:
        local_name = "panda_8dof.yaml" if proprio_dim == SINGLE_ARM_ACTION_DIM else "arx5_dual_14dof.yaml"
        sibling = ckpt_dir / local_name
        default_pkg = DEFAULT_SINGLE_CONTRACT if proprio_dim == SINGLE_ARM_ACTION_DIM else DEFAULT_BIMANUAL_CONTRACT
        contract_path = sibling if sibling.is_file() else default_pkg

    return ckpt_dir, config_path, stats_path, tc_path, contract_path, cfg


def load_inputs(cfg, stats: Path, text_cache: Path):
    """Instantiate the single-arm or dual-arm input preprocessor for a resolved config."""
    proprio_dim = int(cfg.model.proprio_dim)
    if proprio_dim == SINGLE_ARM_ACTION_DIM:
        return PandaFastwamInputs(cfg, stats, text_cache)
    if proprio_dim == BIMANUAL_ACTION_DIM:
        return DualArx5FastwamInputs(cfg, stats, text_cache)
    raise ValueError(f"Unsupported FastWAM proprio_dim={proprio_dim}; expected 8 or 14")


def load_fastwam_weights(model, checkpoint: Path) -> dict[str, int]:
    """Load and verify FastWAM MoT and proprio_encoder weights against exact module keys."""
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(weights, dict) and "mot" in weights and "proprio_encoder" in weights:
        model.mot.load_state_dict(weights["mot"], strict=True)
        model.proprio_encoder.load_state_dict(weights["proprio_encoder"], strict=True)
        counts = {name: len(weights[name]) for name in ("mot", "proprio_encoder")}
    else:
        del weights
        weights = model.load_checkpoint(str(checkpoint))
        for name in ("mot", "proprio_encoder"):
            if weights[name].keys() != getattr(model, name).state_dict().keys():
                raise ValueError(f"FastWAM checkpoint keys do not match {name}")
        counts = {name: len(weights[name]) for name in ("mot", "proprio_encoder")}
    del weights
    return counts


class FastwamBackend:
    """Inference callable returning denormalized 32-step joint targets and timing."""

    def __init__(self, model, inputs: _BaseFastwamInputs, *, seed: int, denoise_steps: int):
        self.model = model
        self.inputs = inputs
        self.seed = seed
        self.denoise_steps = denoise_steps

    @torch.inference_mode()
    def __call__(self, observation: dict) -> dict:
        ids = {key: observation[key] for key in ("env_id", "episode_id", "request_id")}
        prepared = self.inputs.prepare(observation)
        start = time.perf_counter()
        normalized = self.model.infer_action(
            **prepared,
            prompt=None,
            action_horizon=HORIZON,
            num_inference_steps=self.denoise_steps,
            seed=self.seed,
            rand_device="cpu",
        )["action"]
        actions = self.inputs.action_normalizer.backward(normalized).float().cpu().numpy()
        inference_s = time.perf_counter() - start
        expected_shape = (HORIZON, self.inputs.action_dim)
        if actions.shape != expected_shape or not np.isfinite(actions).all():
            raise ValueError(
                f"FastWAM did not return a finite {HORIZON} x {self.inputs.action_dim} action chunk"
            )
        return {**ids, "actions": actions, "model_inference_s": inference_s}


def build_server_metadata(
    contract: FastwamContractSpec,
    *,
    checkpoint: Path,
    denoise_steps: int,
    infer_shift: float,
    seed: int,
    legacy_bimanual_metadata: bool = False,
) -> dict:
    """Build /metadata JSON matching both unified RBench and legacy adapters."""
    return {
        **contract.metadata(legacy_bimanual_metadata=legacy_bimanual_metadata),
        "backend": "fastwam",
        "checkpoint": str(checkpoint.resolve()),
        "action_dim": contract.total_dimension,
        "control_hz": contract.control_hz,
        "chunk_size": HORIZON,
        "action_horizon": HORIZON,
        "denoise_steps": denoise_steps,
        "action_infer_shift": float(infer_shift),
        "seed": seed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--stats", type=Path, default=None)
    parser.add_argument("--text-cache", type=Path, default=None)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8781)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--legacy-bimanual-metadata", action="store_true")
    args = parser.parse_args(argv)
    if args.denoise_steps < 1:
        parser.error("--denoise-steps must be positive")

    ckpt_dir, _, stats_path, text_cache, contract_path, cfg = resolve_model_files(
        args.checkpoint,
        config=args.config,
        stats=args.stats,
        text_cache=args.text_cache,
        contract=args.contract,
    )
    _ensure_runtime_env(ckpt_dir)

    contract = load_contract(contract_path)
    proprio_dim = int(cfg.model.proprio_dim)
    if contract.total_dimension != proprio_dim:
        raise ValueError(
            f"Contract dimension {contract.total_dimension} disagrees with model proprio_dim {proprio_dim}"
        )

    inputs = load_inputs(cfg, stats_path, text_cache)
    with skip_linear_init():
        model = instantiate(
            cfg.model,
            model_dtype=torch.bfloat16,
            device=args.device,
            load_text_encoder=False,
            skip_dit_load_from_pretrain=True,
            action_dit_pretrained_path=None,
        ).eval()
    load_fastwam_weights(model, args.checkpoint)
    backend = FastwamBackend(model, inputs, seed=args.seed, denoise_steps=args.denoise_steps)
    metadata = build_server_metadata(
        contract,
        checkpoint=args.checkpoint,
        denoise_steps=args.denoise_steps,
        infer_shift=float(cfg.model.action_scheduler.infer_shift),
        seed=args.seed,
        legacy_bimanual_metadata=args.legacy_bimanual_metadata,
    )
    with make_server(args.host, args.port, backend, metadata) as server:
        print(json.dumps({**metadata, "port": server.server_port}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
