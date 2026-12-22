"""CPU smoke tests: the installed dependency set still imports, trains and exports.

These exist so Dependabot updates can be merged on green CI. They build the
repo's real teacher and student networks (tensordict/torchrl modules) with
random weights and tiny observation sizes, run the PPO and multi-expert DAgger
updates on synthetic rollouts, round-trip a checkpoint, export the deploy
policy to ONNX and check onnxruntime against torch, and run the Warp depth
ray-casting kernel on the CPU. No checkpoints, datasets or downloads are used,
and Isaac Sim / Isaac Lab are not installed: they need an RTX GPU.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from torchrl.data import Composite, Unbounded
from torchrl.envs.utils import ExplorationType, set_exploration_type

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "active_adaptation"

# Modules that import Isaac Sim / Isaac Lab (isaacsim, isaaclab, pxr) at import
# time. They need the Isaac Sim install, which needs an NVIDIA RTX GPU, so they
# can't run on GitHub-hosted runners. The Warp kernels in
# envs/mdp/observations/warp_kernels.py only need warp; they are loaded by
# path in test_warp_depth_kernel_cpu because the envs package imports isaacsim.
ISAAC_MODULES = {
    # active_adaptation/envs/__init__.py imports ladder_env, which imports
    # isaacsim and isaaclab; every envs.* module goes through that __init__.
    "active_adaptation.envs": "envs/__init__.py -> ladder_env imports isaacsim/isaaclab",
    # Robot articulation configs built from isaaclab.assets/actuators/sim.
    "active_adaptation.assets": "imports isaaclab.assets / isaaclab.sim",
    # Motion loading resolves joint names with isaaclab.utils.string.
    "active_adaptation.utils.motion": "imports isaaclab.utils.string",
    # Entry points: start the Isaac Sim app (isaaclab.app.AppLauncher).
    "scripts.train": "imports isaaclab.app.AppLauncher",
    "scripts.play": "imports isaaclab.app.AppLauncher",
}


def _is_isaac_module(name: str) -> bool:
    return any(name == m or name.startswith(m + ".") for m in ISAAC_MODULES)


def _all_modules() -> list[str]:
    names = []
    for path in sorted((REPO_ROOT / PACKAGE).rglob("*.py")):
        parts = path.relative_to(REPO_ROOT).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    names += ["scripts.helpers", "scripts.train", "scripts.play"]
    return names


@pytest.mark.parametrize("name", [n for n in _all_modules() if not _is_isaac_module(n)])
def test_module_imports(name):
    importlib.import_module(name)


@pytest.mark.parametrize("name", [n for n in _all_modules() if _is_isaac_module(n)])
def test_excluded_modules_really_need_isaac(name):
    """Keeps ISAAC_MODULES honest: drop an entry once it imports without Isaac."""
    with pytest.raises(ModuleNotFoundError) as excinfo:
        importlib.import_module(name)
    assert excinfo.value.name.split(".")[0] in {
        "isaacsim",
        "isaaclab",
        "omni",
        "pxr",
        "carb",
    }


# ---------------------------------------------------------------------------
# Synthetic env: the observation groups the task YAMLs define, at tiny sizes.
# ---------------------------------------------------------------------------

NUM_ENVS = 4
NUM_STEPS = 8
ACTION_DIM = 5
REWARD_GROUPS = ("tracking", "ladder")
DEPTH_SHAPE = (1, 16, 16)


def _observation_spec(depth: bool) -> Composite:
    from active_adaptation.learning.ppo.common import (
        CMD_KEY,
        DEPTH_KEY,
        OBJECT_KEY,
        OBS_KEY,
        OBS_PRIV_KEY,
        REF_JPOS_KEY,
    )

    dims = {
        CMD_KEY: 9,
        OBS_KEY: 11,
        OBS_PRIV_KEY: 6,
        OBJECT_KEY: 7,
        REF_JPOS_KEY: ACTION_DIM,
    }
    specs = {k: Unbounded(shape=(NUM_ENVS, d)) for k, d in dims.items()}
    if depth:
        specs[DEPTH_KEY] = Unbounded(shape=(NUM_ENVS, *DEPTH_SHAPE))
    return Composite(specs, shape=(NUM_ENVS,))


def _env(current_iter: int = 0):
    env = SimpleNamespace(
        cfg=SimpleNamespace(reward={g: {} for g in REWARD_GROUPS}),
        action_manager=SimpleNamespace(
            joint_names=[f"joint_{i}" for i in range(ACTION_DIM)]
        ),
        current_iter=current_iter,
        termination_funcs={},
        ladder_inclination_rad=torch.deg2rad(
            torch.tensor([[60.0], [75.0], [60.0], [75.0]])
        ),
        ladder_spacing=torch.tensor([[0.25], [0.30], [0.30], [0.25]]),
    )
    env.set_progress = lambda it: setattr(env, "current_iter", it)
    return env


def _action_spec():
    return Unbounded(shape=(NUM_ENVS, ACTION_DIM))


def _rollout(policy, obs_spec: Composite) -> TensorDict:
    """A [NUM_ENVS, NUM_STEPS] rollout buffer laid out like scripts/train.py collects it."""
    steps = []
    for t in range(NUM_STEPS):
        td = obs_spec.rand()
        with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
            policy(td)
        nxt = obs_spec.rand()
        nxt["reward"] = torch.randn(NUM_ENVS, len(REWARD_GROUPS))
        nxt["terminated"] = torch.rand(NUM_ENVS, 1) < 0.1
        nxt["done"] = nxt["terminated"] | (torch.rand(NUM_ENVS, 1) < 0.1)
        nxt["discount"] = torch.ones(NUM_ENVS, 1)
        td["next"] = nxt
        td["step_count"] = torch.full((NUM_ENVS, 1), t + 10)
        td["stats"] = TensorDict({"return": torch.zeros(NUM_ENVS, 1)}, [NUM_ENVS])
        steps.append(td)
    return torch.stack(steps, dim=1)


def _params(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten().clone() for p in module.parameters()])


def _assert_finite_info(info: dict):
    for key, value in info.items():
        assert math.isfinite(float(value)), f"{key} = {value}"


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _teacher():
    from active_adaptation.learning.ppo.ppo_teacher import PPOTeacher, TeacherConfig

    cfg = TeacherConfig(latent_dim=16, ppo_epochs=2, num_minibatches=4)
    obs_spec = _observation_spec(depth=False)
    env = _env()
    return PPOTeacher(cfg, obs_spec, _action_spec(), None, "cpu", env), obs_spec


def test_teacher_ppo_update_and_checkpoint_roundtrip(tmp_path):
    from active_adaptation.learning.ppo.common import ACTION_KEY, REF_JPOS_KEY
    from active_adaptation.utils.checkpoint import load_checkpoint

    torch.manual_seed(0)
    teacher, obs_spec = _teacher()
    policy = teacher.get_rollout_policy("train")
    data = _rollout(policy, obs_spec)
    assert data[ACTION_KEY].shape == (NUM_ENVS, NUM_STEPS, ACTION_DIM)
    assert data["sample_log_prob"].shape == (NUM_ENVS, NUM_STEPS)

    # Residual action: the distribution mean sits on top of the reference joint positions.
    td = obs_spec.zero()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        policy(td)
    torch.testing.assert_close(td["loc"], td[REF_JPOS_KEY], atol=0.05, rtol=0)

    before = {
        name: _params(getattr(teacher, name))
        for name in ("actor", "critic", "encoder_priv")
    }
    info = teacher.train_op(data)
    _assert_finite_info(info)
    assert {
        "actor/policy_loss",
        "actor/kl",
        "critic/tracking.value_loss",
        "actor_std/joint_0",
    } <= info.keys()
    for name, params in before.items():
        assert not torch.equal(params, _params(getattr(teacher, name))), (
            f"{name} did not update"
        )

    path = tmp_path / "checkpoint_1.pt"
    torch.save({"policy": teacher.state_dict()}, path)
    restored, _ = _teacher()
    restored.load_state_dict(load_checkpoint(str(path))["policy"])
    td = obs_spec.rand()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        expected = teacher.get_rollout_policy("eval")(td.clone())
        actual = restored.get_rollout_policy("eval")(td.clone())
    torch.testing.assert_close(actual[ACTION_KEY], expected[ACTION_KEY])
    assert restored.env.current_iter == teacher.env.current_iter


def _student(current_iter: int):
    from active_adaptation.learning.ppo.ppo_me_dagger import MEDaggerConfig, PPOMEDagger

    cfg = MEDaggerConfig(bc_epochs=1, ppo_epochs=1, num_minibatches=4)
    cfg.teacher.latent_dim = 16
    obs_spec = _observation_spec(depth=True)
    student = PPOMEDagger(
        cfg, obs_spec, _action_spec(), None, "cpu", _env(current_iter)
    )
    return student, obs_spec


def _random_teachers(student, incl_deg, spacing):
    """Randomly initialised experts in place of the released teacher checkpoints."""
    from active_adaptation.learning.ppo.ppo_me_dagger import MultiExpertLabeler
    from active_adaptation.learning.ppo.ppo_teacher import build_teacher_networks

    encoders, actors = torch.nn.ModuleList(), torch.nn.ModuleList()
    fake = student.observation_spec.zero()
    for _ in incl_deg:
        encoder, actor = build_teacher_networks(
            student.cfg.teacher, student.observation_spec, ACTION_DIM, "cpu"
        )
        encoder(fake)
        actor(fake)
        encoders.append(encoder.requires_grad_(False).eval())
        actors.append(actor.requires_grad_(False).eval())
    return MultiExpertLabeler(
        student.env, encoders, actors, incl_deg, spacing, ACTION_DIM
    )


def test_student_me_dagger_routing_and_bc_update():
    from active_adaptation.learning.ppo.ppo_me_dagger import EXPERT_ACTION_KEY

    torch.manual_seed(0)
    student, obs_spec = _student(current_iter=0)
    assert student.bc_weight(0) == 1.0
    assert student.exploration_type() == ExplorationType.MODE
    student.labeler = _random_teachers(
        student, [60.0, 60.0, 75.0, 75.0], [0.25, 0.30, 0.25, 0.30]
    )

    # Each env is labelled by the teacher with the nearest (inclination, spacing).
    td = obs_spec.rand()
    student.labeler(td)
    for env_id, expert_id in enumerate([0, 3, 1, 2]):
        encoder, actor = (
            student.labeler.teacher_encoders[expert_id],
            student.labeler.teacher_actors[expert_id],
        )
        ref = encoder(td.clone())
        torch.testing.assert_close(
            td[EXPERT_ACTION_KEY][env_id], actor.get_dist(ref).mean[env_id]
        )

    data = _rollout(student.get_rollout_policy("train"), obs_spec)
    assert data[EXPERT_ACTION_KEY].shape == (NUM_ENVS, NUM_STEPS, ACTION_DIM)
    before = _params(student.dagger_policy)
    student.begin_iteration()
    info = student.train_op(data)
    _assert_finite_info(info)
    assert info["dagger/bc_weight"] == 1.0
    assert info["dagger/bc_loss"] > 0
    assert not torch.equal(before, _params(student.dagger_policy))


def test_student_pure_ppo_update_releases_teachers():
    torch.manual_seed(0)
    cfg_iters = 7500 + 2500
    student, obs_spec = _student(current_iter=cfg_iters)
    assert student.bc_weight(cfg_iters) == 0.0
    assert student.exploration_type() == ExplorationType.RANDOM
    student.labeler = _random_teachers(student, [60.0], [0.25])

    data = _rollout(student.get_rollout_policy("train"), obs_spec)
    before = {
        n: _params(getattr(student, n))
        for n in ("dagger_policy", "dagger_depth_encoder", "critic")
    }
    info = student.train_op(data)
    _assert_finite_info(info)
    assert info["dagger/bc_loss"] == 0.0
    assert not student.labeler.active
    for name, params in before.items():
        assert not torch.equal(params, _params(getattr(student, name))), (
            f"{name} did not update"
        )


# ---------------------------------------------------------------------------
# Deployment export (scripts/play.py export_policy=true)
# ---------------------------------------------------------------------------


def test_export_student_policy_onnx_matches_torch(tmp_path):
    import copy

    import onnxruntime as ort
    from tensordict.nn import TensorDictSequential
    from torchrl.envs.transforms import VecNorm

    from active_adaptation.utils.export import export_onnx
    from scripts.helpers import ObsNorm, ObsOODDetector

    torch.manual_seed(0)
    student, obs_spec = _student(current_iter=0)
    deploy_policy = copy.deepcopy(student.get_rollout_policy("deploy"))

    # Observation normalisation statistics come from torchrl's VecNorm, as in training.
    vecnorm = VecNorm(list(deploy_policy.in_keys), decay=0.9999)
    for _ in range(3):
        vecnorm(obs_spec.rand())
    obs_norm = ObsNorm.from_vecnorm(vecnorm, deploy_policy.in_keys)
    ood_detector = ObsOODDetector(deploy_policy.in_keys, sigma=5.0)
    policy = TensorDictSequential(obs_norm, ood_detector, deploy_policy).cpu()

    fake_input = obs_spec[0].rand()
    fake_input["is_init"] = torch.tensor(1, dtype=bool)
    fake_input = fake_input.unsqueeze(0)

    path = tmp_path / "policy.onnx"
    with set_exploration_type(ExplorationType.DETERMINISTIC):
        export_onnx(policy, fake_input, str(path), meta={})
        assert path.is_file() and path.with_suffix(".json").is_file()

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        sample = obs_spec[0].rand().unsqueeze(0)
        feeds = {
            arg.name: sample[k].numpy()
            for arg, k in zip(session.get_inputs(), policy.in_keys, strict=True)
        }
        outputs = dict(zip(policy.out_keys, session.run(None, feeds), strict=True))
        with torch.inference_mode():
            expected = policy(sample.select(*policy.in_keys).clone())

    for key in ("action", "loc"):
        np.testing.assert_allclose(
            outputs[key], expected[key].numpy(), rtol=1e-4, atol=1e-5
        )
    np.testing.assert_allclose(outputs["action"], outputs["loc"])


# ---------------------------------------------------------------------------
# Warp depth camera kernel (envs/mdp/observations/warp_kernels.py)
# ---------------------------------------------------------------------------


def _load_warp_kernels():
    path = REPO_ROOT / PACKAGE / "envs" / "mdp" / "observations" / "warp_kernels.py"
    spec = importlib.util.spec_from_file_location("ladderman_warp_kernels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_warp_depth_kernel_cpu():
    import trimesh
    import warp as wp

    kernels = _load_warp_kernels()
    wp.init()
    device = "cpu"

    # A wall 2 m in front of a pinhole camera that looks along +z.
    box = trimesh.creation.box(extents=(20.0, 20.0, 1.0))
    box.apply_translation((0.0, 0.0, 2.5))
    mesh = wp.Mesh(
        points=wp.array(
            np.asarray(box.vertices, dtype=np.float32), dtype=wp.vec3, device=device
        ),
        indices=wp.array(
            np.asarray(box.faces, dtype=np.int32).flatten(),
            dtype=wp.int32,
            device=device,
        ),
    )

    num_envs, num_cams, width, height = 2, 1, 8, 6
    fx = fy = 4.0
    c_x, c_y = width // 2, height // 2
    K = np.eye(4, dtype=np.float32)
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = fx, fy, c_x, c_y
    K_inv = wp.mat44(*np.linalg.inv(K).flatten().tolist())

    cam_pos = wp.array(
        np.zeros((num_envs, num_cams, 3), np.float32), dtype=wp.vec3, device=device
    )
    quat = np.tile(
        np.array([0.0, 0.0, 0.0, 1.0], np.float32), (num_envs, num_cams, 1)
    )  # warp is xyzw
    cam_quat = wp.array(quat, dtype=wp.quat, device=device)
    pixels = wp.zeros((num_envs, num_cams, height, width), dtype=float, device=device)
    seg = wp.zeros((num_envs, num_cams, height, width), dtype=wp.int32, device=device)
    face_labels = wp.array(
        np.arange(len(box.faces), dtype=np.int32), dtype=wp.int32, device=device
    )

    for calculate_depth in (True, False):
        wp.launch(
            kernel=kernels.depth_range_kernel,
            dim=(num_envs, num_cams, width, height),
            inputs=[
                mesh.id,
                cam_pos,
                cam_quat,
                K_inv,
                10.0,
                pixels,
                c_x,
                c_y,
                calculate_depth,
                face_labels,
                seg,
            ],
            device=device,
        )
        wp.synchronize_device(device)
        out = pixels.numpy()
        if calculate_depth:
            np.testing.assert_allclose(out, 2.0, rtol=1e-5)
        else:
            xs, ys = np.meshgrid(
                (np.arange(width) - c_x) / fx, (np.arange(height) - c_y) / fy
            )
            np.testing.assert_allclose(
                out[0, 0], 2.0 * np.sqrt(1 + xs**2 + ys**2), rtol=1e-5
            )

    # Nothing within the far plane: every ray reports NO_HIT_RAY_VAL.
    wp.launch(
        kernel=kernels.depth_range_kernel,
        dim=(num_envs, num_cams, width, height),
        inputs=[
            mesh.id,
            cam_pos,
            cam_quat,
            K_inv,
            1.0,
            pixels,
            c_x,
            c_y,
            True,
            face_labels,
            seg,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    np.testing.assert_allclose(pixels.numpy(), 1000.0)


# ---------------------------------------------------------------------------
# Small helpers the env and training code rely on
# ---------------------------------------------------------------------------


def test_math_symmetry_and_value_norm():
    from active_adaptation.learning.utils.valuenorm import ValueNorm1
    from active_adaptation.utils.math import quat_rotate
    from active_adaptation.utils.symmetry import SymmetryTransform

    # 90 degrees about z maps x to y (quaternions are wxyz here).
    q = torch.tensor([[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]])
    torch.testing.assert_close(
        quat_rotate(q, torch.tensor([[1.0, 0.0, 0.0]])), torch.tensor([[0.0, 1.0, 0.0]])
    )

    t = SymmetryTransform([1, 0, 2], [1.0, 1.0, -1.0]).repeat(2)
    x = torch.arange(6.0)
    torch.testing.assert_close(t(x), torch.tensor([1.0, 0.0, -2.0, 4.0, 3.0, -5.0]))

    norm = ValueNorm1(input_shape=2)
    values = torch.randn(64, 2) * 3 + 1
    for _ in range(50):
        norm.update(values)
    torch.testing.assert_close(
        norm.denormalize(norm.normalize(values)), values, rtol=1e-4, atol=1e-4
    )
