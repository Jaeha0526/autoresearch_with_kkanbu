# G1 — Eval determinism check (2026-06-02)

> Status: **PASS** on attempt 3 (XLA determinism flags). Spread 0.00 pp
> across 5 reruns on the same P100 GPU. Attempts 1 and 2 (FAIL) are
> retained below as the diagnostic trail.

## TL;DR

| attempt | config | spread (pp) | result |
|---|---|---:|---|
| 1 | 5-way SLURM array, 3 different P100 nodes | 10.56 | FAIL |
| 2 | 5 sequential runs on one P100 (`hpc-93-38`) | 9.44 | FAIL |
| 3 | same as 2 + `XLA_FLAGS=--xla_gpu_deterministic_ops=true` + `JAX_DEFAULT_MATMUL_PRECISION=highest` | **0.00** | **PASS** |

Cross-device variance was ~1.1 pp of the spread; the remaining ~9.4 pp
was XLA non-deterministic GPU reductions / atomics. Forcing
deterministic ops + highest matmul precision collapses spread to
exactly zero (bit-identical composite, bit-identical per-density
success rates) at a wall-clock cost of ~30 min/run instead of ~15
min/run (≈2× slowdown — acceptable for the eval pass).

## Attempt 3 — XLA determinism flags (job 63976201, hpc-93-38)

Script: `slurm_g1_xla_det.sh`. 5 sequential runs on one P100 GPU, same
checkpoint / seed / scope as attempts 1–2, with:

```
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
export JAX_DEFAULT_MATMUL_PRECISION=highest
```

```
 run    composite (%)
   1          75.5556
   2          75.5556
   3          75.5556
   4          75.5556
   5          75.5556

n = 5
mean composite : 75.5556
spread (max−min): 0.0000 pp
threshold       : 0.30 pp  →  PASS
```

Per-density success-rate spread = 0 at every density:

| density | SR (%) |
|---:|---:|
| 0.01 | 100 |
| 0.02 | 100 |
| 0.04 |  90 |
| 0.08 |  70 |
| 0.12 |  80 |
| 0.16 |  50 |

Composite under the standard weights = 75.5556 % (the attempt-2 mean
was 76.33; attempt-1 mean was 77.11 — those means are roughly
unbiased estimates of this value, with the spread being the
non-deterministic noise around it).

### Wall-clock cost

- Attempt 2 (no flags): ~15 min/run → ~75 min total
- Attempt 3 (flags on): ~30 min/run → 148 min total
  (`Elapsed=02:28:43`)

≈2× slowdown — well within budget for an eval pass.

### What this means operationally

Every R5 evaluation that needs the determinism floor (i.e. anything
that informs a sub-2 pp claim from `program.md §2`) MUST set:

```bash
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
export JAX_DEFAULT_MATMUL_PRECISION=highest
```

before invoking `python src/navigation/main.py evaluate ...`. Without
these flags, identical evals on the same GPU drift up to ~10 pp.

The flags are now wired into `slurm_g1_xla_det.sh` as the reference
template; any new G2+/phase-1 eval SLURM scripts should copy this
pattern (or equivalent shell env).

## Attempt 1 — original (first attempt, 2026-06-02)

> Original status: **FAIL** at the 0.3 pp threshold, with caveats. Reproduction
> data and scripts are checked in; the next attempt should change one
> variable at a time, starting from the cheapest.

## What we ran

5-task SLURM array `63973743_[1-5]`, each task an *identical* density
sweep of the V5 pure_rl checkpoint:

- **Checkpoint**: `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800`
- **Config**: `src/navigation/configs/Go1NavigationForestEnvV5/g1_pure_rl/evaluation_config.py`
  (env-var `G1_RUN_NAME` overrides `SUB_DIR`; density-only sweep at
  `[0.01, 0.02, 0.04, 0.08, 0.12, 0.16]`; `seed=2024`; everything else
  inherited from `pure_rl/evaluation_config.py`)
- **Scope (reduced for tractability)**: `num_envs=10`,
  `num_episodes_per_env=1`, `episode_length=1000` ⇒ **10 episodes per
  density**.
  The original full eval (`num_episodes_per_env=10`, `episode_length=3000`)
  is bottlenecked on Python-side per-step ops in
  `navigation_evaluator.py` (per-step `jp.where`, list `append`,
  host↔device sync) — on a Tesla P100 the eval runs at ~0.5 sim
  steps/sec, putting a full sweep on the order of ~100 h. The reduced
  scope brought each run down to ~15 min.
- **Hardware**: SLURM placed the 5 array tasks on 3 different P100
  nodes — `hpc-93-38` (task 1), `hpc-22-28` shared by tasks 2/3/4,
  `hpc-22-34` (task 5).
- **Composite tool**: `autoresearch_round5a/tools/compute_composite_score.py`
  (copied from round4), weights `{0.01:1, 0.02:1, 0.04:1, 0.08:1.5,
  0.12:2, 0.16:2.5}`, denominator 9.0.

## Result

```
 run    composite (%)
   1          72.78
   2          79.44
   3          71.67
   4          82.22
   5          79.44

n = 5
mean composite : 77.11
min composite  : 71.67
max composite  : 82.22
spread (max−min): 10.56 pp
threshold      : 0.30 pp  →  FAIL
```

Per-density success-rate spread (max − min over the 5 runs):

| density | min | max | spread |
|---:|---:|---:|---:|
| 0.01 | 100 | 100 | 0  |
| 0.02 |  90 | 100 | 10 |
| 0.04 |  80 | 100 | 20 |
| 0.08 |  70 |  90 | 20 |
| 0.12 |  60 |  80 | 20 |
| 0.16 |  40 |  70 | 30 |

Pattern: d=0.01 is fully deterministic (every run got the easy goal in
all 10 episodes). Spread grows monotonically with density. By d=0.16,
1 in 3 episodes flips between success and failure across reruns.

## Caveats — read these before treating the FAIL as definitive

1. **10 episodes per density is a tiny sample.** A single episode flip
   moves the per-density rate by 10 pp. The R3 finding (±1.4 pp) was on
   a much larger sweep (100 episodes/density); part of our 10.56 pp
   spread is almost certainly small-sample noise, not eval
   nondeterminism. We cannot cleanly separate the two from this data
   alone.
2. **Cross-device floating-point divergence is uncontrolled.** The
   5 tasks ran on 3 different P100 physical GPUs. Even with identical
   code and identical RNG state, different hardware can produce
   different FP results at the bit level, which can flip a goal-radius
   check at the end of an episode.
3. **Per-density JIT compile order may differ across tasks.** Tasks
   sharing `hpc-22-28` (2/3/4) hit cold caches simultaneously and
   spent ~10 min in JIT before evaluating. That doesn't change the
   *outcome* of a given (seed, density) pair on its own, but it's
   one more axis where two tasks differ.

So this is FAIL at the threshold, but it's a **noisy** FAIL — not the
clean signal we want to be diagnosing flags against.

## Attempt 2 (same-GPU, 2026-06-02, job 63974065)

Step 1 of the diagnosis path — `slurm_g1_sameGPU.sh`. Same checkpoint,
same seed, same scope as attempt 1, but all 5 runs sequential on **one
P100 GPU** (`hpc-93-38`, same node attempt-1 task 1 used).

```
 run    composite (%)
   1          78.89
   2          71.11
   3          80.56
   4          75.00
   5          76.11

n = 5
mean composite : 76.33
spread (max−min): 9.44 pp  →  FAIL
```

Per-density spread (max − min):

| density | attempt 1 (cross-GPU) | attempt 2 (same-GPU) |
|---:|---:|---:|
| 0.01 | 0 | 0 |
| 0.02 | 10 | **0** |
| 0.04 | 20 | 10 |
| 0.08 | 20 | 10 |
| 0.12 | 20 | 10 |
| 0.16 | 30 | 20 |

**Cross-GPU variance explained ~1.1 pp** of the composite spread
(10.56 → 9.44) and tightened d=0.02 to fully deterministic. The
remaining **9.44 pp on the same physical GPU** is the real story.

Forensic note: attempt-1 task 1 on `hpc-93-38` got composite **72.78 %**.
Attempt-2 sameGPU run 1 on the SAME node got **78.89 %**. So two
different processes, same hardware, same checkpoint, same seed →
**6.11 pp drift**. First-step debug output was bit-identical across
attempt-1 tasks 1 and 5 (`vx=1.499, vy=0.570, vyaw=-1.193`,
`goal=[-0.195, -8.236]`), so RNG threading and initial-state setup
are reproducible — divergence happens inside the per-step MJX physics
loop. That fingerprint matches **non-deterministic XLA GPU reductions
/ atomics**, where thread completion order varies and floating-point
addition isn't associative.

This rules out:
- Cross-GPU-model variance (same P100)
- Cross-node variance (same node hpc-93-38)
- RNG seeding (verified identical first action / goal)
- Cross-process state-carry (fresh Evaluator per density)

And points at:
- ✅ `XLA_FLAGS=--xla_gpu_deterministic_ops=true`
- ✅ `JAX_DEFAULT_MATMUL_PRECISION=highest`

Both are wired into `slurm_g1_xla_det.sh` (attempt 3, submitted as
job 63976201).

## Suggested next steps (cheapest first)

1. **Same-GPU re-run.** Resubmit a single SLURM job that runs the 5
   sweeps *sequentially on one physical GPU* (the original
   `slurm_g1_determinism.sh` shape, before we switched to array). If
   spread drops to ≤ a few pp, the bulk of our 10.56 pp is cross-device,
   not in-eval. Cheapest test, isolates one variable.
2. **Bump sample size on a single GPU.** Same-GPU run with
   `num_episodes_per_env=10` (the original setting), `episode_length=1000`
   ⇒ 100 ep/density. If the same-GPU same-seed spread on 100 ep is
   close to zero, the eval is deterministic and we are done. If it
   is e.g. 1–2 pp, that's the actual R3 floor and we move on to flags.
3. **XLA determinism flag.** Add
   `export XLA_FLAGS=--xla_gpu_deterministic_ops=true` (and
   `JAX_DEFAULT_MATMUL_PRECISION=highest`) to the SLURM env. Re-run
   step 2's same-GPU sweep. If spread drops further, the eval was
   hitting nondeterministic XLA reductions.
4. **RNG-key audit.** Read `navigation_evaluator.py:310-377` — the
   per-step `jax.random.split(self.rng, ...)` should be deterministic
   given the initial key, but only if `self.rng` is rebuilt from
   `EVAL_CONFIG.seed` at the start of each `evaluator.evaluate()`
   call. Confirm by inspection. Verify the per-density loop in
   `main.py:730` doesn't carry RNG state forward across densities in a
   way that depends on prior outcomes.
5. **MJX state init.** Verify `self.reset_fn` produces bit-identical
   initial state on identical RNG. (Cheap to spot-check by reading
   first-batch debug output — task 1 and task 5 already printed
   `vx=1.499, vy=0.570, vyaw=-1.193` and `goal=[-0.195, -8.236]` on
   step 0 of density 0.01, and both got 100% success rate. Strong
   prior they're identical on that path.)

A reasonable order: do (1) first, in a fresh SLURM job. If spread is
still > 0.3 pp on the same GPU same scope, move to (2) and (3) bundled.

## Reproduction

```
# Submit
sbatch autoresearch_round5a/resource/logistics/g1_scripts/slurm_g1_determinism.sh

# After all 5 tasks complete
python autoresearch_round5a/resource/logistics/g1_scripts/summarize_g1.py \
    --results-base experiment_for_paper/round5-V5-env/generalizability \
    --runs 5
```

Outputs land under
`experiment_for_paper/round5-V5-env/generalizability/g1_pure_rl_run_{1..5}/density/intensity_0_XX/metrics.json`
plus a `composite.json` written by the summarizer at each run's root.

## Decision needed from the orchestrator

Before launching the same-GPU re-run, decide:

- **Live with 10 ep/density?** The full 100 ep run is ~10× longer
  (~2.5 h instead of 15 min on P100). Worth the time if (1) gives a
  spread > 0.3 pp and we need to know whether it's small-sample noise
  or true nondeterminism.
- **Budget cap.** How many same-GPU rounds are we willing to burn
  before backing off the 0.3 pp threshold? Per `program.md §2`
  the floor is load-bearing for the sub-2-pp claims; per
  `prerequisites.md` G1, R3 lived with ±1.4 pp. A pragmatic compromise
  could be relaxing G1 to ≤1.4 pp (R3 parity) if pursuing 0.3 pp
  proves to require an evaluator rewrite (the per-step Python sync is
  the realistic blocker for cleanly-jitted eval).
