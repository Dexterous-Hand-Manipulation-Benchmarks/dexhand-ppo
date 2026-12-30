# Implementation notes

Every implementation detail that could matter for a report, especially where we deviate from the PPO paper
(Schulman et al., 2017), from dexmachina's rl_games configuration (lab report Table I) or from the common
"37 implementation details of PPO" (Huang et al., 2022). Updated in the same commit as the code it describes.

## Design goals
- A PPO for DexMachina that can be trusted and improved in measurable steps. The lab report attributes PPO's deficit
  mainly to its update budget (7,620 gradient updates in 50M env steps, against REPPO's 389k), so the update budget
  is a free parameter, and every deviation from the rl_games baseline is a separate flag that can be ablated.
- Env handling, evaluation and logging correct by construction (terminal handling, unassisted evaluation, true env
  steps).
- Not a goal: a general RL library, multi-GPU, vision, changing the env or the benchmark protocol, or rl_games
  compatibility (checkpoints, config format).

## Configuration
- Hydra with a structured schema (`dexhand_ppo/config.py`): unknown or misspelled keys are errors.
- Defaults-list order: base values, then `preset/`, then `env/`. An env file may override preset values (Pendulum
  sets its own rollout length and update layout).
- Presets: `baseline` (rl_games equivalent), `default`, `reppo_budget`. See the README table and `configs/preset/`.

## Rollout
- Same-step autoreset: the obs returned for a finished env is the first obs of its next episode (DexMachina and
  gymnasium `AutoresetMode.SAME_STEP`).
- Observation normaliser is updated with every rollout step's raw obs *before* normalising it; stored obs are
  normalised with the statistics of that moment and are not re-normalised during the update (frozen normaliser).
  Normalised obs are clipped to ±`obs_clip` (5). With `normalize_obs=false` (baseline), obs are only clipped, as
  rl_games did after dexmachina's own ±5 clip.
- Actions are sampled from an unsquashed diagonal Gaussian; the env clamps them to [−1, 1]. The stored log-prob is
  that of the unclipped sample (as rl_games and most PPO implementations).
- Rewards are scaled by `reward_scale` (0.1, as rl_games) before GAE.
- `done = terminated | truncated` cuts the GAE trace. On a truncation (not a termination) with a reported final obs,
  `gamma * V(final_obs)` is added to that step's (scaled) reward (`bootstrap_truncation`). DexMachina reports no
  truncations, so all its episode ends are terminal (decided: the obs contains t/T, so the finite-horizon return is
  exact; same as rl_games and FastTD3).

## Returns and value targets
- γ: the task's own discount when the env defines one (`task_gamma`; DexJoCo's `spec.gamma`, with `ppo.gamma: null`
  in its env config), else `ppo.gamma`. A config value that differs from the task's is an error, so every
  method trains with the task's discount. The resolved value is `derived.gamma` in the provenance.
- GAE(γ, λ) with V(s_T) bootstrap after the last rollout step (`storage.compute_gae`).
- Value normalisation (`normalize_value`): the critic predicts normalised values; GAE uses denormalised values. In
  the update, the return normaliser is first updated with the batch's returns, then targets and old values are
  normalised with the new statistics (as rl_games' `value_mean_std`).
- Advantages are normalised per minibatch (rl_games normalises the whole batch once, before minibatching).

## Update
- `num_epochs` passes; each pass is a fresh random partition into `num_minibatches` equal minibatches (batch size
  must be divisible). Unlike rl_games, neither depends on the number of environments.
- Loss = −clipped surrogate + `value_coef` · 0.5 · MSE (optionally clipped around the old value by ±`clip_ratio` in
  normalised units, as rl_games) − `entropy_coef` · entropy + `bounds_coef` · bounds loss. rl_games' `critic_coef 4`
  corresponds to `value_coef 4` here (same 0.5 factor).
- Bounds loss: squared excess of the action mean beyond ±1.1, summed over action dims, averaged over the batch
  (rl_games).
- One Adam optimiser over all parameters (eps 1e-8), global gradient-norm clipping (`max_grad_norm`).
- KL: analytic KL(old ‖ new) of the diagonal Gaussians, summed over action dims, computed per minibatch from the
  pre-step outputs (as rl_games' `policy_kl`).
- `adaptive_kl` learning rate: once per epoch, from the mean KL of that epoch's minibatches: ÷1.5 if KL > 2·target,
  ×1.5 if KL < target/2, clamped to [1e-6, 1e-2] (rl_games' rule). `linear` decays to 0 over the run.
- Optional KL early stop (`kl_stop` > 0): the update stops as soon as a minibatch's KL exceeds `kl_stop · kl_target`.
  No preset uses it. Until 2026-12-30 `reppo_budget` had `kl_stop` 1.5, which left 5, 10 and 9 of the 1,024 planned
  updates in the first three iterations (allegro, box, batch of 131,072), fewer than `default`'s 80. Without it all 1,024
  ran, with a mean KL of 0.010-0.017 per iteration and the learning rate falling from 3e-4 to 8.9e-5. This changes the
  training results of `reppo_budget`, of which there is no reported run.

## Networks
- MLPs with orthogonal init (gain √2), zero biases; policy mean head gain 0.01, value head gain 1.0 (37 details).
- State-independent learned log std, initialised to log σ0 (1.0); optional lower bound `min_std` via clamping
  (gradient is zero below the bound).
- `net.shared=true`: one trunk with two heads (rl_games); otherwise separate actor and critic.

## DexMachina adapter (`envs/dexmachina.py`)
- The env is dexmachina's benchmark task: `benchmark_spec(RunChoices(hand, clip, seed, num_envs))`
  (`dexmachina.envs.benchmark_task`), built with `DexMachinaVecEnv.from_spec` and no reward overrides. A run chooses
  only `env.dexmachina.hand`, `env.dexmachina.clip` (one of the benchmark clips), `seed` and `env.num_envs`; every
  other env setting is fixed by the task, the same for every method. dexhand-ppo has no env settings of its own.
- Change from the earlier adapter, which built the env from its own copy of the lab report's Table VI arg list: the
  arg list matched the benchmark task in every field (compared field by field and on the full `get_all_env_cfg`
  output, 2026-11-23) except the share of random start frames, `rand_init_ratio`: 0.02 before (`default`,
  `reppo_budget`), now the task's value (0.0 as of 2026-11-23, the `EnvSpec` default). This changes training results
  of the `default` and `reppo_budget` presets; `baseline` had 0.0 already.
- The run's `EnvSpec` and its `task_hash` go into `provenance.json`; `env_spec.json` (dexmachina's `save_run_spec`:
  spec, reward overrides, dexmachina commit) is written into `checkpoints/` before training, so evaluation can
  rebuild the task from a checkpoint's directory. The file is never overwritten, so a resumed run needs a new run dir
  (the default run dir has a timestamp).
- Verified on the built env (2026-11-11, CPU): obs 510, actions 44, episode length 200; zero_epoch 9000, warm-up 100,
  decay ratios 0.9/0.8 (fr 1.0), thresholds task 0.6 / others 0.01, kp/kv init 80/5; rewards 1/0.3/0.3/3, task betas
  10/1/5, contact beta 10, bc beta 500.
- `gs.init` once per process (backend from `device`, seed = run seed). Building a DexMachina env used to reseed the
  global numpy/torch RNGs with 42 (fixed in dexmachina `9bddbae`, 2026-11-24). `train.py` still
  seeds random/numpy/torch with the run seed again right after `make_envs`, before the networks are created, so
  the run seed decides the initial weights, action sampling and the env's own draws from the global generators
  (e.g. the random start frames). Before this fix every seed started from identical weights and an
  identical sampling stream. Test: `test_seed_decides_initial_weights_even_if_env_construction_reseeds`.
- Every step: actions clamped to [−1, 1] by the env; obs and reward come as copies from `DexMachinaVecEnv`; NaN/inf in obs,
  reward and final obs replaced by 0 and counted (`train/nan_obs_envs`, `train/nan_rewards`). `terminated` and
  `truncated` are `DexMachinaVecEnv`'s, from the cause of each episode end: in the benchmark task every end (demo
  end, drop, early reset, NaN) is terminated and none truncated, so no value is bootstrapped (consistent because the
  obs contains t/T). `final_obs` (the obs before the reset) is passed on for truncation bootstrapping in tasks that
  have truncations.
- Episode statistics: return, length and per-step means of `task_rew`, `imi_rew`, `bc_rew`, `con_rew` per finished
  episode (`train/episode_*`, window of the last 100 episodes). Per-step means of `pos_dist`, `rot_dist`, `arti_dist`,
  `success_2cm/5cm` over each rollout (`env/*`, **assisted** physics).
- Curriculum: before each rollout, `epoch = min(global_step · Emax // total_env_steps, Emax)` (Emax = the task's
  `max_epochs`, 10,000) with
  `total_env_steps = iterations · num_envs · num_steps`; `set_curriculum(epoch)` only when the epoch increases (382
  calls over a 50M run; the spacing between reductions is counted in epochs since dexmachina `38ff004`). Logged:
  `curriculum/epoch`, `curriculum/num_reductions` (calls that lowered the gains), `curriculum/num_dialbacks` (raised
  them), `curriculum/hard_stop_applied` (gains zeroed by the hard stop after zero_epoch), `env/kp|kv|fr` (upper bounds).
- Resume restores the counters and gains (and re-applies them to the object); the curriculum's reward and length
  deques start empty again.

## DexMachina evaluation (`DexMachinaEvaluator`)
- The team's shared evaluation (dexmachina `envs/evaluation.py`): one env from `make_eval_env(spec)` (`is_eval`, no
  assistance, object not actuated, no early reset, no randomisation, ADD metric on, outside the curriculum
  statistics). Each evaluation runs `zero_action_floor` (one episode with zero actions) and then one full-length
  episode with the deterministic (mean) action via `rollout_episode`, both on that env, and scores both with `score`.
- Logged: every scalar of the policy's `EvalScore` as `eval/<name>` (`auc_add`: AUC per object part over 1–9 cm, then
  the mean, the paper's definition and the selection metric; `auc_add_of_mean`: REPPO's online definition;
  `mean_add`; ADD-based `success_2cm|5cm`; `nan_rate`; `drop_rate`), the AUC of each part as
  `eval/auc_add_part/<part>`, and the same for the floor as `eval/floor/<name>` (FlashSAC's names for these scores).
  Scores are raw, not normalised by the floor.
- The policy episode's trajectory (dexmachina `save_trajectory`: object states, ADD per part, NaN, reset and drop
  flags, paired demo frames) is saved as `eval_trajectories/trajectory_step_<env steps>.npz`, so its scores can be
  recomputed with `score(load_trajectory(path))`; the last one is the evaluation of `final.pt`. The online
  evaluation sets no seed: nothing random reaches it (one env, no randomisation, mean action), and reseeding the
  global generators would change the training run's random stream.
- Change from the earlier evaluator: it ran 16 deterministic envs (plus dexmachina's dummy env) with the object
  actuated at zero gains and its own ADD bookkeeping; `eval/success_2cm|5cm` were dexmachina's pos/rot/arti flags and
  are now ADD-based (the earlier `eval/add_success_*`), `eval/auc_add_part_mean` is now `eval/auc_add_of_mean`,
  `eval/add` is `eval/mean_add`, `eval/pos_dist` is gone. The shared recorder pairs the state after step t with demo
  frame t + 1 and scores the last step before its reset. Scores of the earlier evaluator (and REPPO's online
  evaluation, also actuated at zero gains) are therefore not comparable with these.

## Checkpoint evaluation (`eval_dexmachina.py`): the reported score
- `python -m dexhand_ppo.eval_dexmachina --checkpoint <run dir>/checkpoints/final.pt [--wandb | --diagnostic]`, in a
  fresh process: the eval env is rebuilt with `make_eval_env` from the run's `env_spec.json`. After the env build,
  `EVAL_SEED` seeds the global generators; then `zero_action_floor` and one episode with the mean action on the same
  env.
- **Reportable or not.** Before Genesis starts, the script compares the checkpoint and this process with what the run
  recorded (`env_spec.json`, `provenance.json`, the checkpoint's config) and lists every reason why the score would
  not be the protocol's. A score is reportable only if: the checkpoint is `final.pt`; its env steps equal the spec's
  `budget_env_steps` rounded up to whole iterations (fewer: stopped short; more: trained past the budget); dexmachina
  and Genesis are at the training commits and clean at training and now; the saved spec is the benchmark task for the
  run's hand, clip, seed and `num_envs`, without reward overrides; the eval seed is `EVAL_SEED`; device (and on GPU
  the GPU name), torch and taichi versions are training's; the run did not resume (under the fixed schedule the env's
  curriculum counter restarts at 0 on top of restored gains); dexhand-ppo was clean at training and is now, and
  nothing under `dexhand_ppo/` changed between the training commit and this one (a training commit missing from the
  checkout is a reason too). The matmul precision and TF32 flags (`torch_precision`) must equal training's; they are
  read after the env build, as in training, and checked before anything is written or W&B is touched. Recorded values
  are compared after a JSON round trip (`taichi.__version__` is a tuple in memory, a list in `provenance.json`).
  A score that is not reportable is refused, or with `--diagnostic` written as `diagnostic_<checkpoint>_<sha>.json`
  and `diagnostic_trajectory_<checkpoint>_<sha>.npz`, never to W&B (`--diagnostic --wandb` is refused). A
  checkpoint whose config differs from the run's `config.json` was copied from another run and is an error. Re-
  evaluating a run later is reportable only at its training commits, in the same software env. Deviation from
  FlashSAC's and FastTD3's evaluation scripts: they only warn when the dexmachina commit differs, and allow a dirty
  checkout with `--allow-dirty-dexmachina` (this script had both until 2026-12).
- Writes `benchmark_trajectory_<checkpoint>_<sha>.npz` and `benchmark_<checkpoint>_<sha>.json` (dexmachina's
  `BenchmarkEvaluation`: the shared `benchmark/*` metrics and provenance; `reportable` and
  `not_reportable_because`; under `evaluation` the device and this process's record, including `torch_precision`)
  next to the checkpoint; an existing file for the same checkpoint and commit is refused. `--wandb` logs into the
  training run (recorded at training start in `wandb_run.json`, not for offline or disabled W&B runs), resumed after
  the checks and before the episode, plotted against `benchmark/env_step`, with `benchmark/reportable: true` in the
  summary. `env_step` is the env steps the checkpoint trained on, the axis to compare methods on;
  `checkpoint_step` is the PPO iteration and means something else in every method, so it is never compared across
  methods. The result JSON also records what the evaluation ran on (device, GPU, packages, commits of dexhand-ppo,
  dexmachina and Genesis), since the score depends on backend and code.
- On CPU the evaluation of `final.pt` reproduces the run's last online evaluation exactly (test). On GPU the two
  are not guaranteed to be bit-identical (a fresh process and env); the reported score is the checkpoint
  evaluation's.

## DexJoCo adapter (`envs/dexjoco.py`)
- Env: dexjoco_env's `DexJocoVecEnv`: one simulator per env in worker processes that run in the simulator's own
  Python environment (`env.dexjoco.worker_python`); on this side torch tensors on the run's device, same-step
  autoreset and the ended episode's last obs in `final_obs`. The run chooses task and hand; the task spec fixes
  horizon, γ, layouts and the end rule. This process and the workers must run the same dexjoco_env checkout
  (checked at start-up; the state is in the provenance's env description).
- Episode ends: success is terminated (reward 1); the horizon is truncated and bootstrapped with γ·V(final_obs), since
  the observation has no time (start-up error if `bootstrap_truncation` is off); a diverged simulation (NaN) is
  terminated with reward 0 and a finite final obs, and its row is kept like any other (the team's rule for all
  methods; `train/episode_nan` gives the rate). Only the end rule `SUCCESS_TERMINATES_HORIZON_TRUNCATES` is accepted,
  and a non-finite observation from the pool is an error.
- PPO settings for DexJoCo (`configs/env/dexjoco.yaml`, override every preset; chosen 2026-12-02 before any run,
  from these arguments, not tuned on learning curves):
  - GAE λ 0.98 (DexMachina 0.95): the reward comes only at success, up to ~1200 steps away; with γ 0.997 the
    advantage looks about 1/(1−γλ) steps ahead, 19 at 0.95 and 43 at 0.98, so more credit reaches earlier steps
    in each of the 250 iterations, at some extra variance (0.99, ~77 steps, would add more).
  - Initial std 0.5 (DexMachina 1.0): actions are clipped to [−1, 1] and the hand targets are absolute, so with
    std 1.0 about 32 % of samples per dimension clip and the fingers jump across their whole range every control
    step, which hinders grasping and drives the simulation towards divergence. For comparison, FastTD3 explores
    with noise of at most 0.4 and FlashSAC squashes its actions.
- γ is the task's (`ppo.gamma: null` in `configs/env/dexjoco.yaml`). The reward is the pool's default, upstream's
  success reward (its repr is in the provenance), until a reward is part of the task spec.
- Episode metrics: `train/return`, `train/length`, and per ended episode `train/episode_success`, `train/episode_nan`
  and one `train/episode_<name>` per progress measure of the spec (means over the last `log.episode_window`).
- The training pool's env-step count must equal the trainer's at every iteration (an evaluation on the training
  pool would show). Resume is refused: a new pool starts the training scene sequence again.
- Rollout settings (`configs/env/dexjoco.yaml`, placeholders until the team fixes them): 32 envs × 1250 steps (longer
  than an episode of 1100-1200 steps, so every rollout holds an episode end) = 40,000 transitions per batch; the 10M
  budget is exactly 250 iterations; evaluation every 1M. With the `default` preset that is 80 updates of 2,500 rows
  per batch, 2.0e-3 updates per env transition (DexMachina: 6.1e-4); every transition is used `num_epochs` (5) times.

## DexJoCo evaluation (`DexJocoEvaluator`)
- Upstream's protocol (`dexjoco_env.evaluation.evaluate`): each scene once, deterministic policy (mean action,
  frozen normaliser), each episode to its first success or the horizon. During training the first `num_eval_scenes`
  (50) validation scenes, never the test scenes, on a fresh pool of `num_eval_envs` (5) workers that is closed after
  the evaluation (each worker holds a simulator of about 1.45 GB). Selection metric `eval/success`; also its Wilson
  95 % interval, return, length, diverged episodes, mean time to success and the mean of each progress measure.
- Every evaluation's per-episode results go to `eval_results/evaluation_step_<env steps>.json`.
- A run is refused before its workers start when the dexjoco_env checkout has problems (uncommitted changes, a simulator
  at another commit or modified beyond `patches/`), because `eval_dexjoco` would refuse its score after the whole run.
  `diagnostic=true` starts it anyway; the problems stay in `provenance.json`.

## DexJoCo checkpoint evaluation (`eval_dexjoco.py`): the reported score
- `python -m dexhand_ppo.eval_dexjoco --checkpoint <run dir>/checkpoints/final.pt [--wandb]`, in a fresh process
  after training: upstream's test scenes (`eval_scenes(task)`, 150 per task), all of them in order, each once, on a
  pool of its own; the same deterministic policy as the in-training evaluation with the checkpoint's frozen
  normaliser. Training never plays a test scene; the script refuses to run if a test scene lies in the run's
  training seed range (recorded spec) or if the task's interface (layouts, horizon, control step, end rule) differs
  from the one trained on.
- Reportable only for `final.pt` holding the run's whole budget, evaluated at the dexjoco_env commit and simulator
  commit it was trained on, with neither checkout showing problems, on `num_eval_envs` workers and the training
  device. Why so strict: the success rule lives in dexjoco_env's code and the simulator, not in the task spec; the
  policy is called with as many rows as episodes are running, so the pool size can change results at the bit level;
  and scoring other checkpoints on the test scenes would select on them. Checked on CPU with the real simulator
  (2026-12-02, 3 test scenes, a briefly trained checkpoint): bit-identical when repeated with the same pool size, but
  1 vs 3 workers changed one episode's minimum wrist-food distance by 0.3 mm. A failed condition is refused;
  `--diagnostic` scores it anyway into `diagnostic_<checkpoint>_<sha>.json` with the reasons (never logged to W&B).
- Result: `benchmark_final_<dexjoco sha>.json` next to the checkpoint (strict JSON): metrics under FlashSAC's final
  DexJoCo keys (`eval/dexjoco_success_final`, its Wilson 95 % interval `..._ci_low_final`/`..._ci_high_final`,
  `eval/return_final`, `eval/ep_length_final`, `eval/diverged_final`) plus episodes, mean time to success, progress
  means, checkpoint iteration and env step; every episode (scene and policy seed, success, steps, return, end cause,
  progress) for paired and cross-seed statistics; provenance (seed, preset, both checkouts, both specs, worker
  interpreter and its mujoco version) and what the evaluation ran on (device, threads, matmul precision, commits,
  packages, hardware). With `--wandb` the metrics go into the run's W&B run and its summary.
- Floors (constant home posture, uniform random) are not computed per run: dexjoco_env's `scripts/floor_check.py`
  per task.
- FlashSAC scores its final agent at the end of training instead (same scenes, keys, protocol).
- The poses of every played episode are saved next to the result (`benchmark_poses_*.npz`, about 30 MB for 150 episodes),
  so that dexjoco_env's `scripts/render_episodes.py` can draw any of them later. Recording changes no score.

## Training loop and budget
- Iterations = the smallest count whose env steps reach `total_steps`, `ceil(total_steps / (num_envs · num_steps))`
  (a run must not stop short of the task budget; dexmachina's `interaction_steps` rounds up the same way): 50M →
  382 iterations of 4096 × 32 = 50,069,504 steps (until 2026-12: rounded down, 381 = 49.9M, the lab's count).
  Resuming a run started under the round-down changes its length and curriculum epochs.
- A DexMachina run whose iterations are not the benchmark task's `budget_env_steps` rounded up the same way (shorter or
  longer) is refused before Genesis starts, because `eval_dexmachina` would refuse its score after the whole run.
  `diagnostic=true` starts it anyway (smoke tests, experiments; the umbrella's `train.sh` passes it with
  `DIAGNOSTIC=1`). Training itself is unchanged. Other envs are not checked.
- Evaluation and periodic checkpoints whenever the env-step counter crosses a multiple of their interval, plus at
  the end. `best.pt` by the evaluator's selection metric (for inspection); `final.pt` is the one to report.
- Update budget: `ppo/updates_per_env_step` logs the gradient steps per env transition so far (fewer than
  planned when the KL stop cuts epochs); the planned value is `derived.max_updates_per_env_step` in the
  provenance. Methods are compared on it (see the DexJoCo rollout settings).
- Learning signal per iteration, for sparse rewards (DexJoCo's success reward): `train/rewarded_rows` counts the
  rollout's transitions with a non-zero raw env reward (a truncation row that only got its bootstrap term does not
  count); `ppo/advantage_std_raw` is the std of the batch's GAE advantages before normalisation. A batch without
  rewarded rows and a raw advantage std near zero carries only critic noise, which the per-minibatch advantage
  normalisation scales to unit variance, so the losses alone do not show it. Logging only: same seed, same metrics
  and weights as before (checked on Pendulum).

## Provenance (every run)
- `config.json`: fully resolved config. `provenance.json`: command, git commit/branch/dirty flag of dexhand-ppo,
  dexmachina, Genesis and dexhand-bench (diffs of dirty repos saved as `git_diff_<repo>.patch`), package versions,
  hardware, torch's float32 matmul precision and TF32 flags (`torch_precision`; TF32 moved a trained policy's GPU
  evaluation by 0.03 auc_add), relevant env vars, derived quantities (iterations, batch size, minibatch size, max
  updates), env description. Also attached to the W&B run config.
- `metrics.jsonl`: every logged metric of every iteration, independent of W&B.

## Validation log
- 2026-11-11, Pendulum-v1 (16 envs × 256 steps, 10 epochs × 16 minibatches, γ 0.95, lr 1e-3, `default` network
  settings, CPU): deterministic eval return −130 after 53k steps, −113 ± 1 from 100k to 400k steps (solved;
  random ≈ −1200).
- 2026-11-11, same Pendulum setup with the `baseline` preset (shared trunk, no obs normalisation, value coef 4 with
  clipping): eval −206 at 53k steps, −115 at 100k, −113 to −131 until 400k (solved; slightly slower start than
  `default`).
