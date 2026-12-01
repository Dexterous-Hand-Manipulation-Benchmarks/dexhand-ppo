"""Score a dexhand-ppo checkpoint on DexMachina's shared evaluation protocol, from what its run saved.

    python -m dexhand_ppo.eval_dexmachina --checkpoint <run dir>/checkpoints/final.pt [--wandb]

The eval env is rebuilt from the run's ``env_spec.json`` (next to the checkpoints) with ``make_eval_env``; the
dexmachina checkout is checked against the one the run trained on; the zero-action floor and one deterministic
episode run on that env after seeding ``EVAL_SEED``. The trajectory and the shared ``benchmark/*`` metrics and
provenance are written next to the checkpoint, and with ``--wandb`` also into the run's W&B run.
"""
import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from dexhand_ppo.checkpoint import load_checkpoint
from dexhand_ppo.envs.dexmachina import dexmachina_device, init_genesis, run_spec
from dexhand_ppo.metrics import read_wandb_run
from dexhand_ppo.networks import ActorCritic, deterministic_policy
from dexhand_ppo.normalizers import observation_normalizer
from dexhand_ppo.provenance import process_record

SHORT_SHA_LENGTH = 12
# FastTD3's names, so every method's evaluation files look alike.
TRAJECTORY_FILENAME = "benchmark_trajectory_{checkpoint}_{sha}.npz"
RESULT_FILENAME = "benchmark_{checkpoint}_{sha}.json"
# What a run chooses of its task; the checkpoint's config and the run's env_spec.json must agree on all of them.
RUN_CHOICES = ("hand", "clip", "seed", "num_envs")


def output_path(checkpoint: Path, template: str, dexmachina_sha: str) -> Path:
    return checkpoint.parent / template.format(checkpoint=checkpoint.stem, sha=dexmachina_sha[:SHORT_SHA_LENGTH])


def check_checkpoint_belongs_to_run(cfg, spec) -> None:
    """The checkpoint was trained on this run's hand, clip, seed and num_envs, so its score is this run's."""
    trained = run_spec(cfg)
    differing = [name for name in RUN_CHOICES if getattr(trained, name) != getattr(spec, name)]
    if differing:
        raise ValueError(
            f"the checkpoint was trained with {', '.join(f'{n}={getattr(trained, n)!r}' for n in differing)}, but "
            f"the env_spec.json next to it says {', '.join(f'{n}={getattr(spec, n)!r}' for n in differing)}. The "
            "checkpoint was copied from another run, so its score would be reported for the wrong run. Evaluate it "
            "in its own run's checkpoints directory.")


def evaluate(checkpoint: Path, device: torch.device, *, eval_seed: int, allow_dirty_dexmachina: bool = False):
    """Scores ``checkpoint`` on the shared protocol and returns dexmachina's ``BenchmarkEvaluation``.

    Genesis must be initialised for ``device``. The trajectory is saved next to the checkpoint.
    """
    from dexmachina.envs.evaluation import (BenchmarkEvaluation, checked_dexmachina_state, rollout_episode,
                                            save_trajectory, score, zero_action_floor)
    from dexmachina.envs.factory import make_eval_env, task_hash
    from dexmachina.envs.run_spec import load_run_spec
    from genesis.utils import set_random_seed

    saved_run = load_run_spec(checkpoint.parent)
    spec = saved_run.spec
    evaluated_state = checked_dexmachina_state(saved_run.dexmachina_state, allow_dirty_dexmachina)
    trajectory_file = output_path(checkpoint, TRAJECTORY_FILENAME, evaluated_state.sha)
    if trajectory_file.exists():
        raise FileExistsError(
            f"{trajectory_file} exists already: this checkpoint was evaluated at this dexmachina commit. Delete the "
            "file to evaluate it again.")

    saved = load_checkpoint(checkpoint, device)
    cfg = OmegaConf.create(saved["config"])
    check_checkpoint_belongs_to_run(cfg, spec)

    env = make_eval_env(spec, dexmachina_device(device))
    model = ActorCritic(env.obs_dim, env.action_dim, cfg.net).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    obs_norm = observation_normalizer(cfg.ppo, env.obs_dim).to(device)
    obs_norm.load_state_dict(saved["obs_norm"])
    # After the env build, so that nothing the build draws can shift the eval's random stream.
    set_random_seed(eval_seed)

    floor = zero_action_floor(env, spec.hand, spec.clip)
    task = task_hash(spec)
    trajectory = rollout_episode(env, deterministic_policy(model, obs_norm, cfg.ppo.obs_clip), spec.hand, spec.clip,
                                 task, evaluated_state.sha)
    save_trajectory(trajectory_file, trajectory)
    return BenchmarkEvaluation(
        eval_score=score(trajectory), task_hash=task, saved_state=saved_run.dexmachina_state,
        evaluated_state=evaluated_state, floor=floor, checkpoint_step=int(saved["iteration"]),
        env_step=int(saved["global_step"]), eval_seed=eval_seed)


def write_result(checkpoint: Path, evaluation, device: torch.device) -> Path:
    """The shared metrics and provenance, plus what this evaluation ran on (the score depends on backend and code)."""
    path = output_path(checkpoint, RESULT_FILENAME, evaluation.evaluated_state.sha)
    result = {"metrics": evaluation.metrics(), "provenance": evaluation.provenance(),
              "evaluation": {"device": str(device), **process_record(checkpoint.parent)}}
    path.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    return path


def resume_wandb_run(recorded: dict):
    """The training run, resumed, with the benchmark keys plotted against benchmark/env_step."""
    import wandb
    from dexmachina.envs.evaluation import BENCHMARK_PREFIX

    run = wandb.init(id=recorded["id"], project=recorded["project"], entity=recorded["entity"], resume="must")
    wandb.define_metric(f"{BENCHMARK_PREFIX}/*", step_metric=f"{BENCHMARK_PREFIX}/env_step")
    return run


def main(argv=None) -> None:
    from dexmachina.envs.evaluation import EVAL_SEED

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="a .pt in a run's checkpoints directory")
    parser.add_argument("--device", default=None, help="default: the device the run trained on")
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    parser.add_argument("--allow-dirty-dexmachina", action="store_true",
                        help="evaluate on a dexmachina checkout with uncommitted changes (debugging only, not reported)")
    parser.add_argument("--wandb", action="store_true", help="also log into the run's W&B run")
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint.resolve()
    run_dir = checkpoint.parent.parent
    recorded = read_wandb_run(run_dir) if args.wandb else None
    device = torch.device(args.device or json.loads((run_dir / "config.json").read_text())["device"])
    init_genesis(device, args.eval_seed)
    # Resumed before the evaluation, so that a W&B failure stops it before it writes its files.
    run = resume_wandb_run(recorded) if recorded is not None else None
    try:
        evaluation = evaluate(checkpoint, device, eval_seed=args.eval_seed,
                              allow_dirty_dexmachina=args.allow_dirty_dexmachina)
        print(f"[INFO] scores written to {write_result(checkpoint, evaluation, device)}")
        for name, value in {**evaluation.metrics(), **evaluation.provenance()}.items():
            print(f"{name}: {value}")
        if run is not None:
            run.log(evaluation.metrics())
            run.summary.update(evaluation.provenance())
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
