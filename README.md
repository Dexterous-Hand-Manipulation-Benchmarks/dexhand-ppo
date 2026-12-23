# dexhand-ppo

PPO for bimanual dexterous manipulation on [DexMachina](https://github.com/MandiZhao/dexmachina), part of
[dexhand-bench](https://github.com/Dexterous-Hand-Manipulation-Benchmarks/dexhand-bench).

Compared with dexmachina's rl_games baseline, the number of gradient updates per environment step is a free
parameter (minibatches and epochs no longer scale with the number of environments), and every deviation from the
baseline is a separate configuration flag. See `docs/implementation-notes.md` for all implementation details.

## Presets
| Preset | Updates per iteration (4096 envs x 32 steps) | Purpose |
|---|---|---|
| `baseline` | 4 x 5 = 20 | reproduces the rl_games configuration (shared trunk, no obs normalisation, ...) |
| `default` | 16 x 5 = 80 | proposed defaults: separate actor/critic, obs normalisation, std lower bound |
| `reppo_budget` | 256 x 4 = 1,024 | about REPPO's update budget (~390k updates in 50M steps) |

## Usage
Inside the dexhand-bench umbrella (installs genesis and dexmachina):
```bash
uv run --exact --extra dexhand-ppo python -m dexhand_ppo.train preset=default env.dexmachina.hand=allegro_hand
```
A DexMachina run that would miss the benchmark task's step budget is refused, because its score would not be
reportable; `diagnostic=true` starts it anyway (e.g. a short test run).

DexJoCo-X (dexjoco_env, also in the umbrella's dexhand-ppo extra): the simulator workers run in the simulator's own
Python environment, whose interpreter the run names:
```bash
uv run --exact --extra dexhand-ppo python -m dexhand_ppo.train env=dexjoco env.dexjoco.worker_python=<sim env>/bin/python
```
A run on a `dexjoco_env` checkout that is not exactly its commit (uncommitted changes, another or a modified simulator)
is refused in the same way; `diagnostic=true` starts it anyway.

CPU sanity check on Pendulum (standalone):
```bash
uv sync --group dev
uv run python -m dexhand_ppo.train env=pendulum
uv run pytest
```
Every run writes `config.json`, `provenance.json` (git commits and diffs of all involved repos, package versions,
hardware), `metrics.jsonl` and checkpoints to its run dir (`runs/<exp_name>/<timestamp>` unless `run_dir` is set).

## Videos
Both evaluations save the scored episode in the run dir: `eval_dexmachina` as
`checkpoints/benchmark_trajectory_<checkpoint stem>_<sha>.npz` (`diagnostic_trajectory_...` for a score that is not
reportable, see `docs/implementation-notes.md`), the evaluations during training as
`eval_trajectories/trajectory_step_<env steps>.npz`. dexmachina's renderer replays one into an mp4 next to it, the
policy beside the demo (needs an offscreen EGL context; a CPU is enough). For either file, `--run-dir` is the run's
`checkpoints` dir, which holds its `env_spec.json`:
```bash
uv run --exact --extra dexhand-ppo python -m dexmachina.eval.render_trajectory \
    --trajectory <run dir>/eval_trajectories/trajectory_step_<env steps>.npz --run-dir <run dir>/checkpoints
```
