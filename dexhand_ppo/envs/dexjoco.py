"""DexJoCo-X adapter: the worker pool, its end causes, episode metrics and the evaluation on upstream's scenes.

The env is dexjoco_env's ``DexJocoVecEnv``: one simulator per env in worker processes that run in the simulator's
own Python environment (``env.dexjoco.worker_python``); on this side torch tensors on the run's device, same-step
autoreset and the ended episode's last observation in ``final_obs``.

DexJoCo specifics this module handles (see docs/implementation-notes.md):
- The task reports success as terminated and the horizon as truncated: the horizon is a time limit and the
  observation has no time, so a horizon end is bootstrapped from ``final_obs`` (``ppo.bootstrap_truncation`` must be
  on). A diverged simulation (NaN) ends the episode as terminated with reward 0 and a finite ``final_obs``; the row
  is kept like any other.
- The discount is the task's (``spec.gamma``).
- The reward is the pool's default, upstream's success reward (1 on the step the task succeeds), until a reward is
  part of the task spec.
"""
import json
import subprocess
from dataclasses import asdict
from enum import Enum
from pathlib import Path

import torch

from dexhand_ppo.vec_env import EpisodeTracker

EVAL_DIRNAME = "eval_results"                      # in the run dir
EVAL_FILENAME = "evaluation_step_{step}.json"      # env steps at the evaluation
# The pool's info["log"] key not forwarded per episode: the EpisodeTracker already reports the length.
EPISODE_LENGTH_LOG = "episode_length"


def _plain(value):
    """Enums by name (IntEnums too, which json would write as numbers), containers element by element."""
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _jsonable(dataclass_instance) -> dict:
    """A frozen dataclass of dexjoco_env (spec, results, checkout state) as plain JSON types."""
    return _plain(asdict(dataclass_instance))


def check_task(spec, bootstrap_truncation: bool) -> None:
    """Raises unless the task ends episodes the way this adapter's targets assume."""
    from dexjoco_env.spec import EndSemantics

    if spec.end_semantics is not EndSemantics.SUCCESS_TERMINATES_HORIZON_TRUNCATES:
        raise ValueError(f"task {spec.task!r} reports its episode ends as {spec.end_semantics.name}; dexhand-ppo's "
                         "DexJoCo targets are tested for SUCCESS_TERMINATES_HORIZON_TRUNCATES only (success terminal, "
                         "horizon truncated and bootstrapped from final_obs). Another rule needs its own test first.")
    if not bootstrap_truncation:
        raise ValueError("ppo.bootstrap_truncation is false, but DexJoCo ends episodes at its horizon without a "
                         "terminal state: the horizon step's target would drop gamma * V(final_obs), and the critic "
                         "would see the same observation with two different targets. "
                         "Set ppo.bootstrap_truncation=true.")


def build_pool(dexjoco_cfg, num_envs: int, run_seed: int, device: torch.device, record_poses: bool = False):
    from dexjoco_env.pool import DexJocoVecEnv
    from dexjoco_env.simulation import UpstreamFactory

    return DexJocoVecEnv(UpstreamFactory(dexjoco_cfg.task, dexjoco_cfg.hand), dexjoco_cfg.worker_python, num_envs,
                         run_seed, str(device), record_poses=record_poses)


def dexjoco_checkout(worker_python: str) -> dict:
    """The dexjoco_env checkout of this process; raises unless the workers' interpreter reports the same.

    The factory and the reward are pickled by module path, so both sides must run the same code.
    """
    from dexjoco_env.version import CheckoutState, checkout_state

    client = checkout_state()
    reported = subprocess.run([worker_python, "-m", "dexjoco_env.version"], capture_output=True, text=True,
                              check=False)
    if reported.returncode != 0:
        raise RuntimeError(f"{worker_python} cannot report its dexjoco_env checkout ({reported.stderr.strip()}). "
                           "env.dexjoco.worker_python must be the interpreter of the environment where dexjoco_env "
                           "is installed with its sim extra.")
    worker = CheckoutState.from_json(reported.stdout)
    if worker != client:
        raise RuntimeError(f"this process runs dexjoco_env {asdict(client)} but the workers run {asdict(worker)}. "
                           "Use one checkout for both environments.")
    return {**_jsonable(client), "problems": client.problems()}


class DexJocoTrainEnv:
    """Training env over a ``DexJocoVecEnv``."""

    def __init__(self, cfg, pool, checkout: dict):
        """``pool``: a ``DexJocoVecEnv`` (tests pass one over the fake simulation); ``checkout``: the dexjoco_env
        state recorded in the provenance."""
        check_task(pool.spec, cfg.ppo.bootstrap_truncation)
        self.pool = pool
        self.spec = pool.spec
        self.checkout = checkout
        self.device = torch.device(cfg.device)
        self.num_envs = pool.num_envs
        self.obs_dim = pool.obs_dim
        self.action_dim = pool.action_dim
        self.task_gamma = self.spec.gamma
        self.tracker = EpisodeTracker(self.num_envs, self.device)

    def reset(self) -> torch.Tensor:
        obs, _ = self.pool.reset()
        return obs

    def step(self, actions: torch.Tensor):
        obs, rew, terminated, truncated, pool_info = self.pool.step(actions)  # workers clip actions to [-1, 1]
        final_obs, ended = pool_info["final_obs"], pool_info["_final_obs"]
        if not torch.isfinite(torch.stack((obs, final_obs))).all():
            raise ValueError("the pool returned a non-finite observation; dexjoco_env turns a diverged simulation "
                             "into a finite terminal row, so this is a bug there. A NaN row would corrupt the "
                             "observation normaliser for every env.")
        episode = self.tracker.step(rew, ended)
        if episode:
            ended_idx = ended.nonzero(as_tuple=False).squeeze(-1)
            for name, values in pool_info["log"].items():
                if name == EPISODE_LENGTH_LOG:
                    continue
                at_end = values[ended_idx]
                # progress is NaN for an episode that ended before its first step
                episode[name] = at_end[~at_end.isnan()]
        return obs, rew, terminated, truncated, {"episode": episode, "final_obs": final_obs, "final_obs_mask": ended}

    def on_iteration(self, global_step: int) -> dict:
        if self.pool.total_env_steps != global_step:
            raise RuntimeError(f"the training pool stepped {self.pool.total_env_steps} env steps, the trainer counted "
                               f"{global_step}: something else stepped the training pool (evaluation must use its "
                               "own), so the step budget is not what it says.")
        return {}

    def load_state_dict(self, state: dict) -> None:
        raise NotImplementedError("resuming a DexJoCo run is not supported: a new pool starts the training scene "
                                  "sequence and its env-step count from zero. Start the run again.")

    def close(self) -> None:
        self.pool.close()

    def describe(self) -> dict:
        from dexjoco_env.pool import DEFAULT_REWARD

        # build_pool passes no reward, so the pool trains on its default
        return {"kind": "dexjoco", "spec": _jsonable(self.spec), "dexjoco_env": self.checkout,
                "reward": repr(DEFAULT_REWARD), "obs_dim": self.obs_dim,
                "action_dim": self.action_dim}


class DexJocoEvaluator:
    """Upstream's protocol on a pool of its own, built for each evaluation and closed after it (each worker holds a
    simulator of about 1.45 GB): every scene once, each episode to its first success or the horizon, deterministic
    policy. The per-episode results are saved next to the run."""

    selection_metric = "eval/success"

    def __init__(self, make_pool, scenes, results_dir: Path):
        """``make_pool``: builds the evaluation pool; ``scenes``: the ``EvalScene``s every evaluation plays."""
        self.make_pool = make_pool
        self.scenes = tuple(scenes)
        self.results_dir = results_dir

    def evaluate(self, policy, global_step: int) -> dict:
        from dexjoco_env.evaluation import evaluate

        pool = self.make_pool()
        try:
            # a deterministic policy answers each row from its observation alone; the scenes don't matter
            result = evaluate(pool, lambda obs, scenes: policy(obs), self.scenes)
        finally:
            pool.close()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        record = {"global_step": global_step, **_jsonable(result)}
        (self.results_dir / EVAL_FILENAME.format(step=global_step)).write_text(json.dumps(record, indent=1))
        return evaluation_metrics(result)

    def close(self) -> None:
        pass  # the trainer closes every evaluator; this one keeps no pool between evaluations


def evaluation_metrics(result) -> dict:
    episodes = result.episodes
    ci_low, ci_high = result.success_interval
    metrics = {"eval/success": result.success_rate, "eval/success_ci_low": ci_low, "eval/success_ci_high": ci_high,
               "eval/return": sum(e.episode_return for e in episodes) / len(episodes),
               "eval/length": sum(e.steps for e in episodes) / len(episodes),
               "eval/diverged": float(result.diverged), "eval/episodes": float(len(episodes))}
    if result.mean_time_to_success_s is not None:
        metrics["eval/time_to_success_s"] = result.mean_time_to_success_s
    for name in episodes[0].progress:
        values = torch.tensor([e.progress[name] for e in episodes])
        metrics[f"eval/progress/{name}"] = float(values.nanmean())
    return metrics


def check_checkout(checkout: dict, diagnostic: bool) -> None:
    """``eval_dexjoco`` never reports the score of a run whose env code does not follow from its commit, so such a run
    is refused before it trains."""
    if checkout["problems"] and not diagnostic:
        raise RuntimeError("the dexjoco_env checkout is not what its commit says, so this run's score would not be "
                           "reportable:\n  " + "\n  ".join(checkout["problems"]) + "\nCommit or stash (git stash -u) "
                           "the changes in dexjoco_env. For the simulator: undo its own edits, put it back on the "
                           "pinned commit (git submodule update --init) and run dexjoco-env-setup. Or set "
                           "diagnostic=true for a run that is not meant to be reported.")


def make_dexjoco_envs(cfg):
    from dexjoco_env.eval_protocol import validation_scenes

    d = cfg.env.dexjoco
    device = torch.device(cfg.device)
    checkout = dexjoco_checkout(d.worker_python)
    check_checkout(checkout, cfg.diagnostic)
    # everything that can fail without a pool comes first, so no worker outlives a failed start
    scenes = validation_scenes(d.task, d.num_eval_scenes) if cfg.eval.enabled else None
    pool = build_pool(d, cfg.env.num_envs, cfg.seed, device)
    try:
        train_env = DexJocoTrainEnv(cfg, pool, checkout)
    except BaseException:
        pool.close()
        raise
    evaluator = (DexJocoEvaluator(lambda: build_pool(d, d.num_eval_envs, cfg.seed, device), scenes,
                                  Path(cfg.run_dir) / EVAL_DIRNAME) if cfg.eval.enabled else None)
    return train_env, evaluator
