"""Score a dexhand-ppo checkpoint on DexMachina's shared evaluation protocol, from what its run saved.

    python -m dexhand_ppo.eval_dexmachina --checkpoint <run dir>/checkpoints/final.pt [--wandb | --diagnostic]

The eval env is rebuilt from the run's ``env_spec.json`` (next to the checkpoints) with ``make_eval_env``; the zero-
action floor and one deterministic episode run on that env after seeding ``EVAL_SEED``.

A score is reportable only for ``final.pt`` at the end of the run's env step budget, evaluated with ``EVAL_SEED`` on
the device, GPU, matmul precision, torch and taichi versions and the clean dexmachina, Genesis and dexhand-ppo code the
run trained with, for a run that trained on the benchmark task without resuming. Anything else is refused, or with
``--diagnostic`` scored into ``diagnostic_*`` files that say why it is not reportable. The trajectory and the shared
``benchmark/*`` metrics and provenance are written next to the checkpoint, and with ``--wandb`` (reportable only) also
into the run's W&B run.
"""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf

from dexhand_ppo.checkpoint import FINAL_CHECKPOINT, load_checkpoint
from dexhand_ppo.envs.dexmachina import dexmachina_device, init_genesis, run_spec
from dexhand_ppo.metrics import read_wandb_run
from dexhand_ppo.networks import ActorCritic, deterministic_policy
from dexhand_ppo.normalizers import observation_normalizer
from dexhand_ppo.provenance import process_record, torch_precision

SHORT_SHA_LENGTH = 12
# FastTD3's names, so every method's evaluation files look alike.
TRAJECTORY_FILENAME = "benchmark_trajectory_{checkpoint}_{sha}.npz"
RESULT_FILENAME = "benchmark_{checkpoint}_{sha}.json"
DIAGNOSTIC_TRAJECTORY_FILENAME = "diagnostic_trajectory_{checkpoint}_{sha}.npz"
DIAGNOSTIC_FILENAME = "diagnostic_{checkpoint}_{sha}.json"
# Packages whose arithmetic a score depends on beyond the checked-out code: the policy's (torch) and the simulator's.
SCORE_PACKAGES = ("torch", "taichi")
# The policy's code: any change in the package between training and evaluation may change what the weights compute.
POLICY_CODE_PATH = "dexhand_ppo/"
WANDB_WITH_DIAGNOSTIC = ("--wandb with --diagnostic: a diagnostic score must not reach the run's W&B run, which "
                         "the cross-method tables read. Drop one of them.")


def output_path(checkpoint: Path, template: str, dexmachina_sha: str) -> Path:
    return checkpoint.parent / template.format(checkpoint=checkpoint.stem, sha=dexmachina_sha[:SHORT_SHA_LENGTH])


def output_files(checkpoint: Path, reasons: list[str], dexmachina_sha: str) -> tuple[Path, Path]:
    """The result and trajectory files: ``benchmark_*`` only when there is no reason against reporting the score."""
    result, trajectory = ((DIAGNOSTIC_FILENAME, DIAGNOSTIC_TRAJECTORY_FILENAME) if reasons
                          else (RESULT_FILENAME, TRAJECTORY_FILENAME))
    return output_path(checkpoint, result, dexmachina_sha), output_path(checkpoint, trajectory, dexmachina_sha)


def differing_keys(a, b, prefix: str = "") -> list[str]:
    """Dotted paths at which two JSON-like values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [path for key in sorted(a.keys() | b.keys())
                for path in differing_keys(a.get(key), b.get(key), f"{prefix}{key}.")]
    return [] if a == b else [prefix.rstrip(".") or "<root>"]


def json_roundtrip(value):
    """As it would read back from a JSON record (tuples become lists, e.g. ``taichi.__version__``)."""
    return json.loads(json.dumps(value, default=str))


def same_device(device: torch.device) -> torch.device:
    """``cuda`` names the first GPU, like ``cuda:0``."""
    return torch.device(device.type, 0) if device.type == "cuda" and device.index is None else device


def check_checkpoint_belongs_to_run(checkpoint_cfg: dict, run_cfg: dict) -> None:
    """The checkpoint was saved by the run whose directory it is in, so its score is this run's."""
    differing = differing_keys(json_roundtrip(checkpoint_cfg), run_cfg)
    if differing:
        raise ValueError(
            f"the checkpoint's config differs from the run's config.json in {', '.join(differing)}: it was copied "
            "from another run, so its score would be reported for the wrong run. Evaluate it in its own run's "
            "checkpoints directory.")


def _recorded(record: dict, *path: str):
    """The value at ``path`` in a process record, or None if the record lacks it (an older run)."""
    for key in path:
        if not isinstance(record, dict) or record.get(key) is None:
            return None
        record = record[key]
    return record


def _repo_reasons(name: str, trained_repo, now_repo) -> list[str]:
    """Commit and cleanliness of one repo the score depends on, at training and now."""
    trained_commit, now_commit = _recorded(trained_repo or {}, "commit"), _recorded(now_repo or {}, "commit")
    if trained_commit is None or now_commit is None:
        side = "the run's provenance.json" if trained_commit is None else "this process"
        return [f"{side} has no {name} commit, so the {name} code the score depends on cannot be checked"]
    reasons = []
    if trained_commit != now_commit:
        reasons.append(f"{name} is at {now_commit[:12]} here but the run trained at {trained_commit[:12]}: the score "
                       "may differ")
    reasons += [f"the {name} checkout had uncommitted changes {when}, so its commit does not say which code ran"
                for when, repo in (("at training", trained_repo), ("now", now_repo)) if repo.get("dirty")]
    return reasons


def not_reportable_because(checkpoint: Path, cfg, env_step: int, saved_run, trained: dict, now: dict,
                           device: torch.device, eval_seed: int) -> list[str]:
    """Why a score would not be the protocol's, from what can be checked before the env is built: empty when it is.

    ``cfg``: the checkpoint's config; ``saved_run``: the run's ``env_spec.json`` (``load_run_spec``); ``trained``: the
    run's ``provenance.json``; ``now``: this process's ``process_record`` plus ``dexmachina_state`` (a
    ``DexmachinaState``) and ``dexhand_ppo_code_changed`` (``policy_code_changed``). The matmul precision is checked by
    ``precision_reasons`` once the env is built.
    """
    from dexmachina.envs.evaluation import EVAL_SEED

    current = json_roundtrip({key: value for key, value in now.items() if key != "dexmachina_state"})
    reasons = []
    if checkpoint.name != FINAL_CHECKPOINT:
        reasons.append(f"the checkpoint is {checkpoint.name}, not {FINAL_CHECKPOINT}: the protocol scores the final "
                       "checkpoint, and scoring others would select on the evaluation")

    budget = saved_run.spec.budget_env_steps
    if budget is None:
        reasons.append("the run's env spec has no budget_env_steps, so it did not train under the protocol's budget")
    else:
        steps_per_iteration = cfg.env.num_envs * cfg.ppo.num_steps
        planned = math.ceil(budget / steps_per_iteration) * steps_per_iteration
        if env_step < planned:
            reasons.append(f"the checkpoint holds {env_step} env steps, the budget is {budget} ({planned} in whole "
                           "iterations): the run stopped short of the budget")
        elif env_step > planned:
            reasons.append(f"the checkpoint holds {env_step} env steps, the budget is {budget} ({planned} in whole "
                           "iterations): the run trained past the budget")

    saved_state, evaluated_state = saved_run.dexmachina_state, now["dexmachina_state"]
    if evaluated_state.sha != saved_state.sha:
        reasons.append(f"dexmachina is at {evaluated_state.sha[:12]} here but the run trained at "
                       f"{saved_state.sha[:12]}: the env may behave differently from training")
    reasons += [f"the dexmachina checkout had uncommitted changes {when}, so its commit does not say which code ran"
                for when, state in (("at training", saved_state), ("now", evaluated_state)) if state.dirty]

    if saved_run.spec != run_spec(cfg):
        reasons.append("the run's env_spec.json is not the benchmark task for its hand, clip, seed and num_envs: the "
                       "run did not train on the protocol's task")
    if saved_run.reward_overrides:
        reasons.append(f"the run trained with reward overrides {dict(saved_run.reward_overrides)}: not the "
                       "protocol's task")
    if eval_seed != EVAL_SEED:
        reasons.append(f"eval seed {eval_seed}, not the protocol's {EVAL_SEED}")

    trained_device = torch.device(cfg.device)
    if same_device(device) != same_device(trained_device):
        reasons.append(f"evaluated on {device}, trained on {trained_device}: the policy's and the simulator's "
                       "arithmetic differ")
    elif device.type == "cuda":
        trained_gpu, now_gpu = _recorded(trained, "hardware", "gpu"), _recorded(current, "hardware", "gpu")
        if trained_gpu is None:
            reasons.append("the run's provenance.json has no GPU name, so the GPU it trained on cannot be checked")
        elif trained_gpu != now_gpu:
            reasons.append(f"evaluated on GPU {now_gpu!r}, trained on {trained_gpu!r}: the arithmetic may differ")

    if cfg.checkpoint.resume is not None:
        reasons.append(f"the run resumed from {cfg.checkpoint.resume}: under the fixed schedule the env's curriculum "
                       "counter restarts at 0 on top of the restored gains, so it did not train on the protocol's "
                       "curriculum")

    reasons += _repo_reasons("Genesis", _recorded(trained, "repos", "genesis"), _recorded(current, "repos", "genesis"))
    for package in SCORE_PACKAGES:
        trained_version = _recorded(trained, "packages", package)
        now_version = _recorded(current, "packages", package)
        if trained_version is None:
            reasons.append(f"the run's provenance.json has no {package} version, so it cannot be checked")
        elif trained_version != now_version:
            reasons.append(f"{package} is {now_version} here but the run trained with {trained_version}: the "
                           "arithmetic may differ")

    trained_policy_repo = _recorded(trained, "repos", "dexhand_ppo")
    now_policy_repo = _recorded(current, "repos", "dexhand_ppo")
    if _recorded(trained_policy_repo or {}, "commit") is None or _recorded(now_policy_repo or {}, "commit") is None:
        reasons.append("the dexhand-ppo commit of training or of this process is not recorded, so the policy code "
                       "cannot be checked")
    else:
        reasons += [f"the dexhand-ppo checkout had uncommitted changes {when}, so its commit does not say which "
                    "policy code ran" for when, repo in (("at training", trained_policy_repo),
                                                         ("now", now_policy_repo)) if repo.get("dirty")]
        code_changed = current.get("dexhand_ppo_code_changed")
        if code_changed is None:
            reasons.append(f"the training commit {trained_policy_repo['commit'][:12]} of dexhand-ppo is not in this "
                           "checkout, so the policy code cannot be compared; evaluate in a checkout that has it")
        elif code_changed:
            reasons.append(f"dexhand-ppo's {POLICY_CODE_PATH} changed between the training commit "
                           f"{trained_policy_repo['commit'][:12]} and {now_policy_repo['commit'][:12]}: the policy "
                           "may compute something else from the same weights; evaluate at the training commit")
    return reasons


def precision_reasons(trained: dict, now_precision: dict) -> list[str]:
    """The matmul precision and TF32 flags at evaluation against training's (they move GPU scores)."""
    trained_precision = _recorded(trained, "torch_precision")
    if trained_precision is None:
        return ["the run's provenance.json has no torch_precision, so the matmul precision cannot be checked"]
    differing = differing_keys(json_roundtrip(now_precision), trained_precision)
    if differing:
        reason = (f"torch_precision {', '.join(differing)} differ from training's ({json_roundtrip(now_precision)} vs "
                  f"{trained_precision}): the policy's and the score's matmuls differ")
        return [reason]
    return []


def policy_code_changed(trained_commit: str | None, now_repo: dict | None) -> bool | None:
    """Whether dexhand-ppo's package code differs between the training commit and this checkout's commit; None when
    the training commit is not in this checkout (or either commit is unknown)."""
    now_commit = _recorded(now_repo or {}, "commit")
    if trained_commit is None or now_commit is None:
        return None
    if trained_commit == now_commit:
        return False
    diff = subprocess.run(["git", "-C", now_repo["root"], "diff", "--quiet", trained_commit, now_commit, "--",
                           POLICY_CODE_PATH], capture_output=True, check=False)
    return {0: False, 1: True}.get(diff.returncode)


def current_state(trained: dict) -> dict:
    """This process's record for ``not_reportable_because``; dirty repos' diffs are not written anywhere (the checks
    run before the evaluation may write files)."""
    from dexmachina.envs.run_spec import current_dexmachina_state

    with tempfile.TemporaryDirectory() as scratch:
        now = process_record(Path(scratch))
    now["dexmachina_state"] = current_dexmachina_state()
    now["dexhand_ppo_code_changed"] = policy_code_changed(_recorded(trained, "repos", "dexhand_ppo", "commit"),
                                                         _recorded(now, "repos", "dexhand_ppo"))
    return now


def _refuse(reasons: list[str]) -> RuntimeError:
    return RuntimeError("this evaluation would not be reportable:\n  " + "\n  ".join(reasons) + "\nRerun with "
                        "--diagnostic and without --wandb to score it anyway into diagnostic_* files that are never "
                        "reported.")


def evaluate(checkpoint: Path, device: torch.device, *, eval_seed: int, diagnostic: bool = False,
             wandb_run: dict | None = None) -> dict:
    """Scores ``checkpoint`` on the shared protocol, writes the result and trajectory next to it and returns the
    written record.

    ``wandb_run``: the run's recorded W&B run (``read_wandb_run``) to log into, or None; resumed only once every check
    passed.
    """
    from dexmachina.envs.evaluation import (
        BENCHMARK_PREFIX,
        BenchmarkEvaluation,
        rollout_episode,
        save_trajectory,
        score,
        zero_action_floor,
    )
    from dexmachina.envs.factory import make_eval_env, task_hash
    from dexmachina.envs.run_spec import load_run_spec
    from genesis.utils import set_random_seed

    if wandb_run is not None and diagnostic:
        raise ValueError(WANDB_WITH_DIAGNOSTIC)
    run_dir = checkpoint.parent.parent
    saved = load_checkpoint(checkpoint, torch.device("cpu"))
    run_cfg = json.loads((run_dir / "config.json").read_text())
    check_checkpoint_belongs_to_run(saved["config"], run_cfg)
    cfg = OmegaConf.create(saved["config"])
    if cfg.env.kind != "dexmachina":
        raise ValueError(f"{checkpoint} was trained on env.kind={cfg.env.kind!r}, not dexmachina; a DexJoCo run is "
                         "scored with dexhand_ppo.eval_dexjoco.")
    trained = json.loads((run_dir / "provenance.json").read_text())
    saved_run = load_run_spec(checkpoint.parent)
    now = current_state(trained)
    reasons = not_reportable_because(checkpoint, cfg, int(saved["global_step"]), saved_run, trained, now, device,
                                     eval_seed)
    if reasons and not diagnostic:
        raise _refuse(reasons)

    spec = saved_run.spec
    init_genesis(device, eval_seed)
    env = make_eval_env(spec, dexmachina_device(device))
    # After the env build, like training's record: imports during the build could set the precision.
    reasons += precision_reasons(trained, torch_precision())
    if reasons and not diagnostic:
        raise _refuse(reasons)
    # Only now that the evaluation goes ahead: it writes the diffs of dirty repos next to the checkpoint.
    evaluation_record = process_record(checkpoint.parent)
    evaluated_state = now["dexmachina_state"]
    result_file, trajectory_file = output_files(checkpoint, reasons, evaluated_state.sha)
    for path in (result_file, trajectory_file):
        if path.exists():
            raise FileExistsError(f"{path} exists already: this checkpoint was evaluated at this dexmachina commit. "
                                  "Delete the file to evaluate it again.")

    run = None
    if wandb_run is not None:
        # After the checks, so a refused evaluation leaves the W&B run alone; before the episode, so a W&B failure
        # stops the evaluation before it writes its files.
        import wandb
        run = wandb.init(id=wandb_run["id"], project=wandb_run["project"], entity=wandb_run["entity"],
                         resume="must")
        wandb.define_metric(f"{BENCHMARK_PREFIX}/*", step_metric=f"{BENCHMARK_PREFIX}/env_step")
    try:
        model = ActorCritic(env.obs_dim, env.action_dim, cfg.net).to(device)
        model.load_state_dict(saved["model"])
        model.eval()
        obs_norm = observation_normalizer(cfg.ppo, env.obs_dim).to(device)
        obs_norm.load_state_dict(saved["obs_norm"])
        # After the env build, so that nothing the build draws can shift the eval's random stream.
        set_random_seed(eval_seed)

        floor = zero_action_floor(env, spec.hand, spec.clip)
        task = task_hash(spec)
        policy = deterministic_policy(model, obs_norm, cfg.ppo.obs_clip)
        trajectory = rollout_episode(env, policy, spec.hand, spec.clip, task, evaluated_state.sha)
        save_trajectory(trajectory_file, trajectory)
        evaluation = BenchmarkEvaluation(
            eval_score=score(trajectory), task_hash=task, saved_state=saved_run.dexmachina_state,
            evaluated_state=evaluated_state, floor=floor, checkpoint_step=int(saved["iteration"]),
            env_step=int(saved["global_step"]), eval_seed=eval_seed)
        record = {"reportable": not reasons, "not_reportable_because": reasons, "metrics": evaluation.metrics(),
                  "provenance": evaluation.provenance(), "evaluation": {"device": str(device), **evaluation_record}}
        result_file.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
        print(f"[INFO] scores written to {result_file}")
        if run is not None:
            run.log(evaluation.metrics())
            run.summary.update({**evaluation.provenance(), f"{BENCHMARK_PREFIX}/reportable": True})
    finally:
        if run is not None:
            run.finish()
    return record


def main(argv=None) -> None:
    from dexmachina.envs.evaluation import EVAL_SEED

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="a .pt in a run's checkpoints directory")
    parser.add_argument("--device", default=None, help="default: the device the run trained on")
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    parser.add_argument("--diagnostic", action="store_true", help="score a checkpoint that would not be reportable "
                        "into diagnostic_* files that are never reported")
    parser.add_argument("--wandb", action="store_true", help="also log into the run's W&B run (reportable only)")
    args = parser.parse_args(argv)
    if args.wandb and args.diagnostic:
        raise ValueError(WANDB_WITH_DIAGNOSTIC)

    checkpoint = args.checkpoint.resolve()
    run_dir = checkpoint.parent.parent
    recorded = read_wandb_run(run_dir) if args.wandb else None
    device = torch.device(args.device or json.loads((run_dir / "config.json").read_text())["device"])
    record = evaluate(checkpoint, device, eval_seed=args.eval_seed, diagnostic=args.diagnostic, wandb_run=recorded)
    if not record["reportable"]:
        print("[INFO] NOT reportable: " + "; ".join(record["not_reportable_because"]))
    for name, value in {**record["metrics"], **record["provenance"]}.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
