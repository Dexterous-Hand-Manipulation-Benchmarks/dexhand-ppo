"""Metric logging: always to metrics.jsonl in the run dir, optionally to W&B (via the umbrella's UniversalLogger)."""
import json
import time
from pathlib import Path

try:  # unified W&B metric names when run from the dexhand-bench umbrella
    from dexhand_bench.wandb_logger import UniversalLogger
except ModuleNotFoundError as e:
    if e.name != "dexhand_bench":
        raise
    UniversalLogger = None


# In the run dir: the W&B run that the checkpoint evaluation logs its scores into (FastTD3's file name).
WANDB_RUN_FILENAME = "wandb_run.json"


def write_wandb_run(run_dir: Path, run) -> None:
    """Records the run's W&B run; an offline or disabled run gets no record, since its id cannot be resumed online."""
    if run.offline or run.disabled:
        return
    path = run_dir / WANDB_RUN_FILENAME
    if path.exists():
        raise FileExistsError(
            f"{path} exists already: the run dir belongs to another W&B run. Start the run in a new run dir.")
    # W&B reports an unset entity as "", which wandb.init would not read as "your default entity".
    path.write_text(json.dumps({"id": run.id, "project": run.project, "entity": run.entity or None}) + "\n")


def read_wandb_run(run_dir: Path) -> dict:
    path = run_dir / WANDB_RUN_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist: the run trained without W&B (log.wandb=false), so there is no W&B run to log "
            "the evaluation into. Evaluate without --wandb; the scores are written next to the checkpoint anyway.")
    return json.loads(path.read_text())


class MetricLogger:
    def __init__(self, cfg, run_dir: str, resolved_cfg: dict, provenance: dict):
        self.path = Path(run_dir) / "metrics.jsonl"
        self.start = time.time()
        self.wandb = None
        if cfg.log.wandb:
            import wandb
            if cfg.env.kind == "dexmachina":
                if UniversalLogger is None:
                    print("[INFO] dexhand_bench not installed: unified W&B metric logging disabled")
                else:
                    from dexmachina.envs.factory import EVAL_CONFIG

                    d = cfg.env.dexmachina
                    UniversalLogger.install(algo="ppo", hand=d.hand, clip=d.clip, seed=cfg.seed,
                                            num_envs=cfg.env.num_envs, num_eval_envs=EVAL_CONFIG.num_envs,
                                            horizon_length=cfg.ppo.num_steps)
            self.wandb = wandb.init(project=cfg.log.project, entity=cfg.log.entity, group=cfg.log.group,
                                    name=cfg.exp_name, dir=run_dir,
                                    config={**resolved_cfg, "provenance": provenance})
            write_wandb_run(Path(run_dir), self.wandb)

    def log(self, metrics: dict, step: int) -> None:
        record = {"global/env_step": step, "time/elapsed_s": time.time() - self.start, **metrics}
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")
        if self.wandb is not None:
            self.wandb.log(record, step=step)

    def close(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()
