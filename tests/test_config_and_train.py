"""Hydra configs (presets, schema validation) and a short end-to-end training run on Pendulum."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import ConfigCompositionException
from omegaconf import open_dict

from dexhand_ppo.config import num_iterations, register_configs

register_configs()

PRESET_UPDATES_PER_ITERATION = {"baseline": 4 * 5, "default": 16 * 5, "reppo_budget": 256 * 4}


def _compose(overrides):
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dexhand_ppo.configs", version_base="1.3"):
        cfg = compose(config_name="config", overrides=overrides)
    with open_dict(cfg):
        cfg.run_dir = "unused"  # ${hydra:...} is only resolvable inside a Hydra run
    return cfg


@pytest.mark.parametrize("preset", PRESET_UPDATES_PER_ITERATION)
def test_presets_compose_with_dexmachina(preset):
    cfg = _compose([f"preset={preset}"])
    assert cfg.preset_name == preset
    assert cfg.ppo.num_minibatches * cfg.ppo.num_epochs == PRESET_UPDATES_PER_ITERATION[preset]
    assert cfg.ppo.kl_stop == 0, "a KL stop would cut the preset's updates short"
    batch = cfg.env.num_envs * cfg.ppo.num_steps
    assert batch % cfg.ppo.num_minibatches == 0
    assert batch == 4096 * 32
    # rounded up: 382 x 131072 = 50,069,504 >= 50M (the lab's 381 iterations were the round-down)
    assert num_iterations(cfg) == 382, "a run trains the smallest iteration count whose env steps reach total_steps"


@pytest.mark.parametrize("override", ["env.dexmachina.rand_init_ratio=0.02", "env.dexmachina.args=[-act]",
                                      "env.dexmachina.curriculum_max_epochs=5000"])
def test_task_settings_cannot_be_chosen_per_run(override):
    # dexmachina's benchmark task fixes them for every method; a run may choose only hand and clip
    with pytest.raises(ConfigCompositionException):
        _compose([override])


def test_env_and_preset_files_override_base_values():
    cfg = _compose(["env=pendulum"])
    assert cfg.device == "cpu" and cfg.total_steps == 400_000 and cfg.ppo.num_steps == 256
    assert num_iterations(cfg) == 98, "400,000 / 4,096 = 97.66 rounds up to 98"
    assert _compose(["preset=baseline"]).net.shared is True


def _steps_cfg(total_steps, num_envs=4, num_steps=8):
    return SimpleNamespace(total_steps=total_steps, env=SimpleNamespace(num_envs=num_envs),
                           ppo=SimpleNamespace(num_steps=num_steps))


@pytest.mark.parametrize("total_steps, expected", [(32, 1), (64, 2), (96, 3), (33, 2), (65, 3), (1, 1), (31, 1)])
def test_num_iterations_rounds_up_to_reach_total_steps(total_steps, expected):
    # batch = 32; floor division would give 1 for 33 and 65 -> 2, and raise for 1 and 31
    assert num_iterations(_steps_cfg(total_steps)) == expected


def test_num_iterations_is_exact_for_totals_beyond_float_precision():
    batch = 4 * 8
    k = 2**60
    assert num_iterations(_steps_cfg(k * batch)) == k
    assert num_iterations(_steps_cfg(k * batch + 1)) == k + 1  # float ceil would lose the +1


@pytest.mark.parametrize("total_steps", [0, -32])
def test_num_iterations_rejects_a_non_positive_total_steps_naming_it(total_steps):
    with pytest.raises(ValueError, match="total_steps"):
        num_iterations(_steps_cfg(total_steps))


def test_unknown_key_is_an_error():
    with pytest.raises(ConfigCompositionException):
        _compose(["ppo.actor_min_std=0.05"])


@pytest.fixture
def pendulum_cfg(tmp_path):
    cfg = _compose(["env=pendulum", "total_steps=8192", "eval.interval_steps=4096", "checkpoint.interval_steps=4096"])
    with open_dict(cfg):
        cfg.run_dir = str(tmp_path / "run")
    return cfg


def test_short_pendulum_run_writes_provenance_metrics_and_checkpoints(pendulum_cfg):
    pytest.importorskip("gymnasium")
    from dexhand_ppo.train import train

    result = train(pendulum_cfg)
    run_dir = pendulum_cfg.run_dir
    assert result["global_step"] == 8192
    provenance = json.loads(open(f"{run_dir}/provenance.json").read())
    assert provenance["repos"]["dexhand_ppo"]["commit"] is not None or provenance["repos"]["dexhand_ppo"]["root"]
    assert provenance["derived"]["iterations"] == 2
    lines = [json.loads(line) for line in open(f"{run_dir}/metrics.jsonl")]
    assert len(lines) == 2 and "eval/return" in lines[-1] and "ppo/kl" in lines[-1]
    assert lines[-1]["train/truncation_bootstraps"] >= 0
    for name in ("final.pt", "best.pt", "step_4096.pt"):
        assert Path(run_dir, "checkpoints", name).exists()


def test_resume_continues_from_checkpoint(pendulum_cfg, tmp_path):
    pytest.importorskip("gymnasium")
    from dexhand_ppo.train import train

    train(pendulum_cfg)
    with open_dict(pendulum_cfg):
        pendulum_cfg.checkpoint.resume = f"{pendulum_cfg.run_dir}/checkpoints/step_4096.pt"
        pendulum_cfg.run_dir = str(tmp_path / "resumed")
    result = train(pendulum_cfg)
    assert result["global_step"] == 8192
    lines = [json.loads(line) for line in open(f"{pendulum_cfg.run_dir}/metrics.jsonl")]
    assert [line["train/iteration"] for line in lines] == [1]


def test_seed_decides_initial_weights_even_if_env_construction_reseeds(pendulum_cfg, monkeypatch):
    """An env construction that reseeds the global RNGs (as dexmachina's did until 9bddbae) must not decide the weights."""
    pytest.importorskip("gymnasium")
    import numpy as np
    import torch

    import dexhand_ppo.train as train_module

    real_make_envs, real_model = train_module.make_envs, train_module.ActorCritic

    def make_envs_that_reseed(cfg):
        envs = real_make_envs(cfg)
        np.random.seed(42)
        torch.manual_seed(42)
        return envs

    class Captured(Exception):
        pass

    def capture_initial_weights(*args, **kwargs):
        model = real_model(*args, **kwargs)
        raise Captured(torch.cat([p.detach().flatten().clone() for p in model.parameters()]))

    monkeypatch.setattr(train_module, "make_envs", make_envs_that_reseed)
    monkeypatch.setattr(train_module, "ActorCritic", capture_initial_weights)
    weights = {}
    for seed in (0, 1, 0):
        with open_dict(pendulum_cfg):
            pendulum_cfg.seed = seed
        with pytest.raises(Captured) as captured:
            train_module.train(pendulum_cfg)
        weights.setdefault(seed, []).append(captured.value.args[0])
    assert not torch.equal(weights[0][0], weights[1][0])
    assert torch.equal(weights[0][0], weights[0][1])


def test_the_recorded_wandb_run_reads_back(tmp_path):
    from types import SimpleNamespace

    from dexhand_ppo.metrics import read_wandb_run, write_wandb_run

    with pytest.raises(FileNotFoundError, match="trained without W&B"):
        read_wandb_run(tmp_path)
    online = dict(id="abc123", project="proj", entity="", offline=False, disabled=False)
    write_wandb_run(tmp_path, SimpleNamespace(**{**online, "offline": True}))  # offline: cannot be resumed online
    write_wandb_run(tmp_path, SimpleNamespace(**{**online, "disabled": True}))
    with pytest.raises(FileNotFoundError):
        read_wandb_run(tmp_path)
    write_wandb_run(tmp_path, SimpleNamespace(**online))
    assert read_wandb_run(tmp_path) == {"id": "abc123", "project": "proj", "entity": None}  # "" = default entity
    with pytest.raises(FileExistsError, match="another W&B run"):
        write_wandb_run(tmp_path, SimpleNamespace(**online))


def test_the_task_discount_is_used_and_a_conflicting_config_value_fails():
    from dexhand_ppo.train import resolve_gamma

    assert resolve_gamma(None, 0.997) == 0.997      # env config sets ppo.gamma: null -> the task's
    assert resolve_gamma(0.997, 0.997) == 0.997
    assert resolve_gamma(0.99, None) == 0.99         # DexMachina and gym tasks define no discount
    with pytest.raises(ValueError, match="task defines gamma 0.997"):
        resolve_gamma(0.99, 0.997)
    with pytest.raises(ValueError, match="defines none"):
        resolve_gamma(None, None)


@pytest.mark.parametrize("preset", PRESET_UPDATES_PER_ITERATION)
def test_dexjoco_lambda_and_initial_std_hold_under_every_preset(preset):
    cfg = _compose(["env=dexjoco", f"preset={preset}"])
    assert (cfg.ppo.gae_lambda, cfg.net.init_std) == (0.98, 0.5)


def test_dexjoco_rollouts_hold_an_episode_end_and_meet_the_budget_exactly():
    cfg = _compose(["env=dexjoco"])
    assert cfg.ppo.gamma is None                      # the task's discount
    assert cfg.ppo.num_steps > 1200                   # DexJoCo episodes run 1100-1200 steps
    assert num_iterations(cfg) * cfg.env.num_envs * cfg.ppo.num_steps == cfg.total_steps


def _train_with_sparse_rewards(cfg, monkeypatch):
    """Runs train() on Pendulum whose raw rewards are zeroed except on chosen rows; returns the metrics lines and the
    raw rewards the train env returned, per step (a list of (num_envs,) tensors)."""
    import torch

    import dexhand_ppo.train as train_module

    real_make_envs = train_module.make_envs
    returned = []
    num_steps = cfg.ppo.num_steps

    def make_sparse_envs(cfg_):
        env, evaluator = real_make_envs(cfg_)
        real_step = env.step

        def step(actions):
            call = len(returned)
            obs, rewards, terminated, truncated, info = real_step(actions)
            rewards = torch.zeros_like(rewards)
            # first iteration: three rewarded rows mid-rollout; the other rows (in particular the truncation
            # step 199, where every env ends and gets a bootstrap term) have raw reward 0.
            if call == 10:
                rewards[:3] = -1.5
            # a truncation row that does carry a raw reward counts
            if call == 199:
                rewards[5] = -2.0
            returned.append(rewards.clone())
            return obs, rewards, terminated, truncated, info

        env.step = step
        return env, evaluator

    monkeypatch.setattr(train_module, "make_envs", make_sparse_envs)
    train_module.train(cfg)
    lines = [json.loads(line) for line in open(f"{cfg.run_dir}/metrics.jsonl")]
    assert num_steps == 256 and len(returned) == 2 * num_steps
    return lines, returned


def test_rewarded_rows_counts_nonzero_raw_rewards_and_not_bootstrap_only_rows(pendulum_cfg, monkeypatch):
    """Catches counting scaled/bootstrapped targets (the truncation step would add 16 rows), counting only
    positive rewards, and counting a single env instead of all num_steps x num_envs rows."""
    pytest.importorskip("gymnasium")
    lines, returned = _train_with_sparse_rewards(pendulum_cfg, monkeypatch)
    num_steps = pendulum_cfg.ppo.num_steps
    assert lines[0]["train/truncation_bootstraps"] > 0  # the zero-reward truncation rows do get a bootstrap
    expected = [sum(int((r != 0).sum()) for r in returned[i * num_steps:(i + 1) * num_steps]) for i in range(2)]
    assert expected == [4, 0]  # fixture: 3 rows at step 10 + the rewarded truncation row; none in iteration 1
    assert [line["train/rewarded_rows"] for line in lines] == expected


def test_every_metrics_line_has_the_learning_signal_diagnostics(pendulum_cfg):
    pytest.importorskip("gymnasium")
    import math

    from dexhand_ppo.train import train

    train(pendulum_cfg)
    lines = [json.loads(line) for line in open(f"{pendulum_cfg.run_dir}/metrics.jsonl")]
    assert len(lines) == 2
    for line in lines:
        assert line["train/rewarded_rows"] >= 0
        assert math.isfinite(line["ppo/advantage_std_raw"]) and line["ppo/advantage_std_raw"] > 0
