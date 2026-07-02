# Summary So Far — Brainstormer, Stream `d10`, Batch 5

## 1. This stream-batch's websearch findings
(source: `autoresearch_round5a/websearches/d10/batch_5/report.md`)
- kkanbu committed the batch-5 focus and made two legality rulings: **(a)** elevated/mixed-density DAgger rollouts (δ0.12–0.16, d10-B4's part-7 idea) are a **§5 violation** — "fixed training density is the load-bearing wall" — RULED OUT; **(b)** the only legal lever is **Family A: prioritized / loss-weighted replay of the ALREADY-PRESENT δ=0.04 conflict tail via an existing PER-style scalar** (priority exponent α / IS-correction β / sampling temperature) over the DAgger buffer. No new loss, no new module, no architecture change.
- **Family B is explicitly OFF the table**: MPC-SafeGIL agent-state disturbance injection and ExAug/adversarial geometric augmentation are "a new module wearing a scalar's clothing" — carry only as held-fixed axes, do not propose.
- **Mandated three-clause falsifier** (all non-negotiable): (1) held-out-tail replication — fit the priority scalar on one seed/split's tail, require the +δ0.16 lift to hold on untouched tail episodes; (2) two-sided δ-band guard — δ0.16 up WITHOUT δ0.12 giveback and no δ0.01–0.08 regression; (3) net-safety fall mirror — score net safety across BOTH collisions AND falls at matched conflict states.
- **kkanbu's OWN flagged open risk**: verify the champion DAgger recipe ALREADY EXPOSES a buffer priority/temperature scalar; if the buffer is sampled uniformly with no priority hyperparameter, adding a priority exponent may itself be a "new mechanism" and the slot needs rethinking with kkanbu.

## 2. Project conventions for this stream
Verbatim from program.md §5 "Tuning (streams 10-11) defined by negation" and §12.7:
- (§5) "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
- (§5) "Batch-1 of each tuning stream grinds a fixed baseline paradigm assigned upfront; later batches re-target the current champion (§4.5, §12.7)."
- (§12.7) "**Later batches re-target the current champion** = the highest-composite `complete` card across all streams at brainstorm time (read from the maintainer's `index.md`). Tuning still touches only hyperparameters, so any champion — including a d08/d09 exotic — is a legal target (grind its hyperparameters, not its architecture)."
- (§12.7) "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."
- (§5, immutable #8) "Training distribution is fixed throughout training (no curriculum learning). The training-time obstacle density (δ=0.04) ... must not vary across training steps within a single run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
(no `state/anchors/d10.json` — d10 is a tuning stream, re-targets a champion CARD, not a fixed anchor)
- **d10-B1** (entropy_cost 0.000172→0.005 on pure_rl-B0 PPO restore): 3-seed **84.80 ± 1.22** — below anchor. reopen=False.
- **d10-B2** (hard-gated closing-speed PPO reward penalty, sweep k): 3-seed k=0.5 **84.30 ± 0.42** — below anchor. reopen=False. Established the "rescue-into-falls" fake-lift lesson.
- **d10-B3** (smooth inverse-TTC reward term, sweep k on pure_rl-B0 restore): k=1.0 seed-1 winner, below anchor. reopen=False. Part-7: reward knobs exhausted; bottleneck is the distillation/density-invariance line, not reward.
- **d10-B4** (DAgger correction-DEPTH sweep `rounds{8,16,24}` on the d07-B1 armA champion recipe, all rollouts byte-fixed δ=0.04): 3-seed leader rounds_16 = **88.48 ± 2.44**, ~3.95pp BELOW the 92.43 champion bar → FALSIFIED on the +4pp δ0.16 clause. reopen=False.
  - **Mechanism (B4 parts 6-7)**: closed-loop success is decided by a **~0.18%-visited high-closing/low-clearance conflict tail** (clearance<0.8 & closing>0.22). Correction-DEPTH ("revisit your own δ=0.04 states more times") CANNOT reach it — coverage gap. val_loss (visitation-weighted over the ~99.7% easy far-field) DECOUPLES from closed-loop composite (decided by the ~0.18% tail). At r24, deeper depth actively erodes the fragile braking reflex back toward the teacher's confident high-speed mean (inverted-U). Braking reflex is inverted-U in depth, peaking at r16, buys only ~+3pp in sparse conflicts, nothing once boxed-in. Falls ~0 everywhere (frozen ~9 m/s² controller never rescues-into-falls).
  - **B4 part-6 unanswered Q3 (verbatim)**: "Whether a DAgger variant that up-weights or oversamples the rare high-closing states (curriculum-free, e.g. importance-weighting the buffer toward minimum-clearance transitions) could convert r16's fragile reflex into a robust one is untested and is the natural next lever."
  - Promoted tool `coverage_gap_clearance_closingspeed_histogram.py` verifies a candidate raises tail visitation/gradient-weight off the 0.18% floor.

## 4. Cross-stream R5 cards relevant to this stream
- **d07-B3 (CROSS-STREAM CHAMPION) = 92.43 ± 0.69 (CI [91.89, 93.28])** — privileged-teacher → LIDAR-student DAgger line; TERMINAL, mechanism-analyzed. This is the d10-B5 re-target (§12.7). (Note: d07-B4's eval-time τ×Δmax grid has single-seed cells 94.89/95.17 that numerically exceed it, but UNCONFIRMED single-seed pending an idx-5 self-consistency gate — the confirmed champion is d07-B3=92.43.)
- **d07-B1 armA = 87.28 ± 0.56** — the byte-identical DAgger recipe that d10-B4 ported and swept; the mechanistic base the priority lever would modify.
- d11-B2 = 87.96 (superseded co-leader); d10 sibling context only.

## 5. Reopen candidates in this stream
none. (all d10 prior cards have reopen_candidate=False.)

## 6. What is UNKNOWN — the OPEN RISK, resolved factually before the kkanbu turn
**I read the actual champion DAgger training/buffer code** in the d10-B4 worktree (which ports d07-B1 armA byte-for-byte): `worktrees/d10/B4-E1/src/navigation/training/dagger_distill/{dagger_trainer.py, train_dagger.py}`.

**Finding (the OPEN RISK is REAL, not hypothetical):**
- The buffer is sampled **UNIFORMLY**. `dagger_trainer.py::bc_fit` line 248: `idx = jax.random.randint(bk, (batch_size,), 0, n_tr)` — a uniform draw of `batch_size` indices over the training partition each step. There is **NO priority exponent α, NO IS-correction β, NO sampling temperature, NO per-sample loss weight** anywhere in the training loop.
- The MSE objective (line 235) is `jnp.mean((pred - lab_b)**2)` — unweighted mean over the uniformly-drawn batch.
- Buffer eviction (`dagger_trainer.py` line 345) is **FIFO recency-only** (`obs_buf[-buffer_cap:]` keeps the most-recent transitions) — recency, not priority.
- `--dagger-rounds` and `--buffer-cap` ARE pre-existing CLI scalars (train_dagger.py L45, L54). But `--knn-slots` / `--near-threshold` are **network feature-extractor** params of `DAggerStudentNetwork` (passed into the net constructor, L323-326), **NOT buffer-sampling knobs**.

**Consequence kkanbu must rule on**: a "priority exponent α over the DAgger buffer" is **NOT** tuning an already-exposed knob — it requires **replacing the uniform `jax.random.randint` sampler with a weighted sampler** (e.g. `jax.random.choice(p=w)` with priority weights `w`), OR adding a per-sample weight into the MSE. This is exactly the §5/§12.7 legality question the websearch flagged. The open questions for kkanbu's turn 1:
1. Does swapping uniform batch-index sampling → a **priority/importance-weighted** batch-index draw (no new loss TERM added to the objective, no new module, no architecture change, core MLP `(512,256,128)` untouched, all rollouts still δ=0.04) count as a legal **hyperparameter/sampling-distribution** change under d10 tuning-by-negation? Or is it a "new mechanism" that breaks the tuning-by-negation control — in which case the slot must be rethought / skipped?
2. If legal: what is the **priority signal**? Candidate A = PER-classic per-sample BC-loss magnitude (priority ∝ MSE^α, β IS-correction); Candidate B = a geometric tail indicator computed from the already-stored obs (min-beam clearance + closing speed) that directly upweights the ~0.18% high-closing/low-clearance conflict tail. Which (and what swept scalar + grid)?
3. Does the mandated three-clause falsifier stand as-is for this lever?
