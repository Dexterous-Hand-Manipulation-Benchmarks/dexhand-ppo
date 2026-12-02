"""Score a dexhand-ppo DexJoCo checkpoint on upstream's test scenes: the run's reported number.

    python -m dexhand_ppo.eval_dexjoco --checkpoint <run dir>/checkpoints/final.pt [--wandb]

Training evaluates on validation scenes only; this script, in a fresh process after training, is the one place that
plays the test scenes (``eval_scenes(task)``): every scene once, deterministic policy with the checkpoint's frozen
observation normaliser, each episode to its first success or the horizon, on a pool of its own.

A score is reportable only for ``final.pt`` evaluated at the dexjoco_bench commit and simulator it was trained on,
with neither checkout showing problems: the success rule lives in dexjoco_bench's code and the simulator, not in the
task spec. Anything else is refused, or with ``--diagnostic`` scored into a ``diagnostic_*.json`` that says why it is
not reportable. The result (metrics under FlashSAC's final DexJoCo keys, every episode, provenance) is written next
to the checkpoint, and with ``--wandb`` also into the run's W&B run.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
from omegaconf import OmegaConf

from dexhand_ppo.checkpoint import FINAL_CHECKPOINT, load_checkpoint
from dexhand_ppo.envs import dexjoco
from dexhand_ppo.eval_dexmachina import RESULT_FILENAME, output_path
from dexhand_ppo.metrics import read_wandb_run
from dexhand_ppo.networks import ActorCritic, deterministic_policy
from dexhand_ppo.normalizers import observation_normalizer
from dexhand_ppo.provenance import process_record

METHOD = "dexhand-ppo"
DIAGNOSTIC_FILENAME = "diagnostic_{checkpoint}_{sha}.json"
# What the policy sees and does and how an episode ends: must be the trained task's. gamma, seeds and progress may
# differ (training-only, or diagnostics).
TASK_INTERFACE = ("task", "hand", "horizon", "control_dt", "end_semantics", "action", "observation")
# The in-training evaluation's names that FlashSAC's final DexJoCo evaluation calls differently; every final key also
# gets FINAL_SUFFIX, as FlashSAC's, so the methods' W&B runs line up.
FLASHSAC_NAMES = {"eval/success": "eval/dexjoco_success", "eval/success_ci_low": "eval/dexjoco_success_ci_low",
                  "eval/success_ci_high": "eval/dexjoco_success_ci_high", "eval/length": "eval/ep_length"}
FINAL_SUFFIX = "_final"
# The checkout fields that fix the env code the score depends on.
CODE_FIELDS = ("head", "simulator_head")


def _differing_keys(a, b, prefix: str = "") -> list[str]:
    """Dotted paths at which two JSON-like values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [path for key in sorted(a.keys() | b.keys())
                for path in _differing_keys(a.get(key), b.get(key), f"{prefix}{key}.")]
    return [] if a == b else [prefix.rstrip(".") or "<root>"]


def _json_roundtrip(value):
    return json.loads(json.dumps(value, default=str))


def _nan_to_none(value):
    """NaN as null, so the result is strict JSON (a progress measure is NaN when no episode has a value)."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _nan_to_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_nan_to_none(item) for item in value]
    return value


def check_checkpoint_belongs_to_run(checkpoint_cfg: dict, run_cfg: dict) -> None:
    """The checkpoint was saved by the run whose directory it is in (a DexJoCo run cannot resume, so its config never
    changes), so its score is this run's."""
    differing = _differing_keys(_json_roundtrip(checkpoint_cfg), run_cfg)
    if differing:
        raise ValueError(
            f"the checkpoint's config differs from the run's config.json in {', '.join(differing)}: it was copied "
            "from another run, so its score would be reported for the wrong run. Evaluate it in its own run's "
            "checkpoints directory.")


def _same_device(device: torch.device) -> torch.device:
    """``cuda`` names the first GPU, like ``cuda:0``."""
    return torch.device(device.type, 0) if device.type == "cuda" and device.index is None else device


def not_reportable_because(checkpoint: Path, env_step: int, planned_env_steps: int, num_envs: int,
                           num_eval_envs: int, device: torch.device, trained_device: str, trained: dict,
                           evaluated: dict) -> list[str]:
    """Why a score would not be the protocol's: empty when it is. ``trained``/``evaluated``: the checkouts."""
    reasons = []
    if checkpoint.name != FINAL_CHECKPOINT:
        reasons.append(f"the checkpoint is {checkpoint.name}, not {FINAL_CHECKPOINT}: the protocol scores the final "
                       "checkpoint, and scoring others on the test scenes would select on them")
    if env_step != planned_env_steps:
        reasons.append(f"the checkpoint holds {env_step} env steps, the run's budget is {planned_env_steps}: it is "
                       "not the end of training")
    if num_envs != num_eval_envs:
        reasons.append(f"{num_envs} evaluation envs instead of the run's num_eval_envs {num_eval_envs}: the policy "
                       "sees another number of rows per call, which can change results at the bit level")
    if _same_device(device) != _same_device(torch.device(trained_device)):
        reasons.append(f"evaluated on {device}, trained on {trained_device}: the policy's arithmetic differs")
    reasons += [f"the trained dexjoco_bench checkout had a problem: {p}" for p in trained["problems"]]
    reasons += [f"the evaluated dexjoco_bench checkout has a problem: {p}" for p in evaluated["problems"]]
    reasons += [f"dexjoco_bench {field} is {evaluated[field][:12]} here but the run trained at {trained[field][:12]}: "
                "the success rule may differ" for field in CODE_FIELDS if evaluated[field] != trained[field]]
    return reasons


def check_test_scenes_unseen(scenes, trained_spec: dict) -> None:
    """No test scene lies in the training seed range the run drew its scenes from."""
    start, width = trained_spec["seeds"]["train_start"], trained_spec["seeds"]["train_width"]
    seen = [scene.scene_seed for scene in scenes if start <= scene.scene_seed < start + width]
    if seen:
        raise ValueError(
            f"test scene {seen[0]} lies in the training seed range of the run ([{start}, {start + width}); "
            f"{len(seen)} test scenes do): the run may have trained on it, so its test score would be biased. The "
            "protocol or the seed ranges changed since training; evaluate at the run's dexjoco_bench commit.")


def check_task_interface(trained_spec: dict, evaluated_spec: dict) -> None:
    differing = [name for name in TASK_INTERFACE if trained_spec[name] != evaluated_spec[name]]
    if differing:
        raise ValueError(
            f"the task's {', '.join(differing)} differ from the ones the checkpoint was trained on: it would be "
            "scored on a different task. Evaluate at the run's dexjoco_bench commit.")


def final_metrics(result, checkpoint: dict) -> dict:
    metrics = {f"{FLASHSAC_NAMES.get(name, name)}{FINAL_SUFFIX}": value
               for name, value in dexjoco.evaluation_metrics(result).items()}
    metrics[f"eval/checkpoint_iteration{FINAL_SUFFIX}"] = int(checkpoint["iteration"])
    metrics[f"eval/env_step{FINAL_SUFFIX}"] = int(checkpoint["global_step"])
    return metrics


def worker_mujoco_version(worker_python: str):
    """The mujoco version of the workers' environment (this process does not import it); None if not installed."""
    probe = ("import importlib.metadata as m, json\n"
             "try: print(json.dumps(m.version('mujoco')))\n"
             "except m.PackageNotFoundError: print('null')")
    reported = subprocess.run([worker_python, "-c", probe], capture_output=True, text=True, check=False)
    if reported.returncode != 0:
        raise RuntimeError(f"{worker_python} cannot report its mujoco version ({reported.stderr.strip()}).")
    return json.loads(reported.stdout)


def evaluate(checkpoint: Path, device: torch.device, *, num_envs: int, worker_python: str,
             diagnostic: bool = False, wandb_run: dict | None = None) -> dict:
    """Scores ``checkpoint`` on the test scenes, writes the result next to it and returns the written record.

    ``wandb_run``: the run's recorded W&B run (``read_wandb_run``) to log into, or None.
    """
    from dexjoco_bench import eval_protocol

    run_dir = checkpoint.parent.parent
    saved = load_checkpoint(checkpoint, device)
    cfg = OmegaConf.create(saved["config"])
    if cfg.env.kind != "dexjoco":
        raise ValueError(f"{checkpoint} was trained on env.kind={cfg.env.kind!r}, not dexjoco; a DexMachina run is "
                         "scored with dexhand_ppo.eval_dexmachina.")
    run_cfg = json.loads((run_dir / "config.json").read_text())
    check_checkpoint_belongs_to_run(saved["config"], run_cfg)
    trained = json.loads((run_dir / "provenance.json").read_text())
    trained_spec, trained_checkout = trained["env"]["spec"], trained["env"]["dexjoco_bench"]
    planned_env_steps = trained["derived"]["env_steps"]

    evaluated_checkout = dexjoco.dexjoco_checkout(worker_python)
    reasons = not_reportable_because(
        checkpoint, int(saved["global_step"]), planned_env_steps, num_envs, cfg.env.dexjoco.num_eval_envs, device,
        run_cfg["device"], trained_checkout, evaluated_checkout)
    if reasons and not diagnostic:
        raise RuntimeError("this evaluation would not be reportable:\n  " + "\n  ".join(reasons) + "\nPass "
                           "--diagnostic to score it anyway into a diagnostic_*.json that is never reported.")
    result_file = output_path(checkpoint, DIAGNOSTIC_FILENAME if reasons else RESULT_FILENAME,
                              evaluated_checkout["head"])
    if result_file.exists():
        raise FileExistsError(f"{result_file} exists already: this checkpoint was evaluated at this dexjoco_bench "
                              "commit. Delete the file to evaluate it again.")
    scenes = eval_protocol.eval_scenes(cfg.env.dexjoco.task)
    check_test_scenes_unseen(scenes, trained_spec)
    # before the episodes, so that a broken interpreter cannot discard a finished evaluation
    worker_mujoco = worker_mujoco_version(worker_python)

    run = None
    if wandb_run is not None:
        # After the checks, so a refused evaluation leaves the W&B run alone; before the episodes, so a W&B failure
        # stops the evaluation before it writes its files.
        import wandb
        run = wandb.init(id=wandb_run["id"], project=wandb_run["project"], entity=wandb_run["entity"], resume="must")
    try:
        record = _play_and_record(checkpoint, device, saved, cfg, scenes, num_envs, worker_python, worker_mujoco,
                                  reasons, trained, evaluated_checkout)
        result_file.write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=False, default=str) + "\n")
        print(f"[INFO] scores written to {result_file}")
        if run is not None:
            run.log(record["metrics"])
            run.summary.update({**record["metrics"], "eval/provenance_final": record["provenance"]})
    finally:
        if run is not None:
            run.finish()
    return record


def _play_and_record(checkpoint: Path, device: torch.device, saved: dict, cfg, scenes, num_envs: int,
                     worker_python: str, worker_mujoco, reasons: list[str], trained: dict,
                     evaluated_checkout: dict) -> dict:
    """Plays the scenes on a pool of its own and returns the result record."""
    from dexjoco_bench.evaluation import evaluate as play_scenes

    trained_spec = trained["env"]["spec"]
    dexjoco_cfg = OmegaConf.merge(cfg.env.dexjoco, {"worker_python": worker_python})
    pool = dexjoco.build_pool(dexjoco_cfg, num_envs, cfg.seed, device)
    try:
        evaluated_spec = _json_roundtrip(dexjoco._jsonable(pool.spec))
        check_task_interface(trained_spec, evaluated_spec)
        # The initialisation draws from the global generator although the checkpoint's weights replace it; an
        # evaluation leaves the caller's random streams as they were.
        with torch.random.fork_rng(devices=[]):
            model = ActorCritic(pool.obs_dim, pool.action_dim, cfg.net)
        model = model.to(device)
        model.load_state_dict(saved["model"])
        model.eval()
        obs_norm = observation_normalizer(cfg.ppo, pool.obs_dim).to(device)
        obs_norm.load_state_dict(saved["obs_norm"])
        policy = deterministic_policy(model, obs_norm, cfg.ppo.obs_clip)
        result = play_scenes(pool, lambda obs, scenes: policy(obs), scenes)
    finally:
        pool.close()

    return _nan_to_none({
        "reportable": not reasons,
        "not_reportable_because": reasons,
        "metrics": final_metrics(result, saved),
        "episodes": [dexjoco._jsonable(episode) for episode in result.episodes],
        "provenance": {
            "method": METHOD, "checkpoint": str(checkpoint), "checkpoint_name": checkpoint.name, "seed": cfg.seed,
            "preset_name": cfg.preset_name, "task": cfg.env.dexjoco.task, "hand": cfg.env.dexjoco.hand,
            "env_steps": trained["derived"]["env_steps"],
            "train_num_envs": cfg.env.num_envs, "num_scenes": len(scenes), "num_envs": num_envs,
            "worker_python": worker_python, "worker_mujoco": worker_mujoco,
            "trained_dexjoco_bench": trained["env"]["dexjoco_bench"], "evaluated_dexjoco_bench": evaluated_checkout,
            "trained_spec": trained_spec, "evaluated_spec": evaluated_spec},
        "evaluation": {"device": str(device), "torch_threads": torch.get_num_threads(),
                       "float32_matmul_precision": torch.get_float32_matmul_precision(),
                       **process_record(checkpoint.parent)},
    })


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="a .pt in a run's checkpoints directory")
    parser.add_argument("--device", default=None, help="default: the device the run trained on")
    parser.add_argument("--num-envs", type=int, default=None, help="evaluation workers; default: the run's "
                        "env.dexjoco.num_eval_envs (reported runs use it)")
    parser.add_argument("--worker-python", default=None, help="the simulator environment's interpreter on this "
                        "machine; default: the run's env.dexjoco.worker_python")
    parser.add_argument("--diagnostic", action="store_true", help="score a checkpoint that would not be reportable "
                        "(not final.pt, another or a dirty dexjoco_bench checkout) into a diagnostic_*.json")
    parser.add_argument("--wandb", action="store_true", help="also log into the run's W&B run (reportable only)")
    args = parser.parse_args(argv)
    if args.wandb and args.diagnostic:
        raise ValueError("--wandb with --diagnostic: a diagnostic score must not reach the run's W&B summary, which "
                         "the cross-method tables read. Drop one of them.")

    checkpoint = args.checkpoint.resolve()
    run_dir = checkpoint.parent.parent
    run_cfg = json.loads((run_dir / "config.json").read_text())
    dexjoco_cfg = run_cfg["env"]["dexjoco"]
    record = evaluate(checkpoint, torch.device(args.device or run_cfg["device"]),
                      num_envs=args.num_envs or dexjoco_cfg["num_eval_envs"],
                      worker_python=args.worker_python or dexjoco_cfg["worker_python"], diagnostic=args.diagnostic,
                      wandb_run=read_wandb_run(run_dir) if args.wandb else None)
    if not record["reportable"]:
        print("[INFO] NOT reportable: " + "; ".join(record["not_reportable_because"]))
    for name, value in record["metrics"].items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
