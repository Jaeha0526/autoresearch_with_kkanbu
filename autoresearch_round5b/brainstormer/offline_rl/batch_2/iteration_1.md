# Iteration 1 — Stream `offline_rl`, Batch 2

## Design context considered
Inputs reasoned over:
- **summary_so_far §6 unknowns:** (1) can the wide-`(512,256,128)`-core IQL actor be stabilized (B1 diverged on 100% of seeds)? (2) does the OOD-tail FREEZE break with action history k>0 (B1 ran k=0, freeze = §13.6 memoryless yaw-flip)? (3) attributability - B1 confounded core-width × expectile; (4) dataset constancy - anchor lineage = `astar_traj_frac_f21.hdf5`, slice tool defaults to the wrong (success-only) file.
- **§12.3 anchors (verbatim in summary §2):** IQL/CQL only have trainers; IQL defaults expectile 0.7 / temp 3.0; action-history k in {0,1,2,3} tunable, R5 default k=1, sliced from the 75D bundle no re-collection; `(512,256,128)` core non-negotiable for batch-1+.
- **§13.6 (verbatim):** 3-step (and the k=1 ablation) action history is "the principled fix" for the memoryless yaw-flip oscillation - the exact signature B1's freeze probe found (yaw sign-flip 13-15% vs success ~2%, freezing in open space).
- **§5 immutables block (all 8)** - see self-check below.
- **B1 falsification (parts 5-7):** two stacked mechanisms; part-7 directive = HOLD core, STABILIZE actor, DISENTANGLE the two changes (revert tau=0.7), ADD a data/FORMULATION lever against the intrinsic freeze (not another value-side knob).
- **Anchor:** 62.98, CI [60.44, 65.94]; OOD tail 0.08:67.3 / 0.12:44.7 / 0.16:35.0 is the up-weighted bottleneck.
- **Orchestrator brief:** three §5-legal lever families (A actor stability, B anti-freeze action history k>0, C slice-only demo augmentation); PRIORITIZE a clean, attributable design; B1's fatal flaw was changing TWO things it could not disentangle; name the headline variable.

## Proposal reasoning

**What the binding constraint is.** B1 proved the composite ceiling is NOT value-optimism (expectile ruled out) and NOT actor width per se. The OOD tail is capped by an intrinsic **expert-data freeze/oscillation** that persists even on the best-converged seed (seed_1 still froze 27%@0.12, 44%@0.16). The freeze's fingerprint - stalling in OPEN space + yaw sign-flip 13-15% (vs success ~2%) - is textbook §13.6 *memoryless yaw-flip*. And B1 ran **k=0 (memoryless)**: it never gave the policy the temporal signal §13.6 says is the principled fix. So the single highest-value untested lever for this stream is **action history k=1**.

**Why a pure stability-only batch is the wrong call.** Family A alone (dropout + wd, revert tau) would fix the divergence and produce a clean, readable run - but B1 already tells us the expected outcome: a converged k=0 actor lands ~=anchor with heavy freeze (seed_1 was exactly that). So stability-only would most likely re-confirm the freeze ceiling at ~63 and burn a 3-seed batch without attacking the binding constraint. The freeze is a FORMULATION problem (B1 part-7: "the lever that can actually move the OOD tail is DATA/FORMULATION, not hyperparameters"). Action history is the formulation lever §13.6 names for this exact signature.

**Headline variable = action history k=1 (anti-freeze).** This is the one mechanism under test: does giving the IQL policy its most-recent action break the memoryless yaw-flip freeze and lift the up-weighted OOD tail?

**Why pairing with actor stabilization does NOT recreate the B1 confound.** B1's confound was unresolvable because BOTH changes (core width, expectile) could independently explain the divergence and neither's isolated effect was known. Here the situation is qualitatively different:
- The stabilization package (Beeson 2024: dropout 0.1 + LayerNorm[already on] + actor weight decay 1e-4, plus a mild actor LR 3e-4->1e-4) is a **fix for a known bug** (the all-seed val-loss divergence), not a competing tail-lift hypothesis.
- Crucially, **B1 already measured the stability-alone ceiling**: its converged seed_1 (a de-facto fully-stabilized k=0 actor) still froze heavily and only reached ~68 *with* the favorable expectile-0.8 optimism and an off-step lucky checkpoint; at matched step it collapses to ~60-61. So a stabilized k=0 actor is known to sit ~=anchor with the freeze intact. Therefore **any OOD-tail lift in this batch is attributable to k=1**, because the stabilization's own ceiling (no freeze relief) is already established. The stabilization is a background enabler that merely makes the wide core trainable so the k=1 test is readable.
- tau is **reverted 0.8->0.7 (the anchor value)** - this REMOVES the B1 confound rather than adding a variable; net vs the B0 anchor recipe, tau is unchanged.

This matches the orchestrator's explicit allowance ("change the actor-stability lever AND at most one anti-freeze lever; do not stack expectile changes; revert tau=0.7") and keeps exactly ONE hypothesis under test.

**Why k=1 and not k=3.** §12.3 R5 default is k=1 (H1 ablation: best success/smoothness tradeoff for BC-like control); §13.6 notes k=1 "recovers the smoothing effect at the best tradeoff." k=1 is the minimal anti-freeze step and the documented default; k=3 is the noted fallback if k=1 under-commits. Minimalism -> k=1.

**Dataset attributability (design-critical).** The anchor lineage uses `astar_traj_frac_f21.hdf5` (mixed-quality, 75D stored, sliced to k=0/66D by `action_history_dim=0`). The repo `tools/slice_obs_to_hist1.py` default PAIRS slice `v5_clean.hdf5` (success-only) -> using its default output `h1_clean.hdf5` would silently swap the dataset to success-only, a SECOND confound (dataset quality × k). So the build MUST slice the **same `astar_traj_frac_f21.hdf5`** file to 69D using the documented non-contiguous slice `concat([:66], [72:75])` (the most-recent action is dims 72:75, NOT a prefix). This holds dataset quality fixed and changes only k. No re-collection, scale unchanged.

**Alternatives weighed and rejected:**
- *Family A only (stability + revert tau, keep k=0):* clean but predicted ~=anchor (freeze intact) - does not attack the binding constraint. Rejected as low-value.
- *Family C (GuDA / S4RL slice-only augmentation):* directly targets the coverage gap and is a strong future lever, but heavier to wire (augmentation pipeline + correctness review) and stacks a second new mechanism. Deferred to a later batch if k=1 under-delivers - the falsification clause routes there.
- *Expectile / CQL / value-side knobs:* ruled out by B1 (settled in batch_1, not re-searched). Rejected.
- *DDPG+BC / AWR / OPEX-TTT:* no wired trainer (§12.3) and/or eval-contract violation. Rejected.
- *Dropping stabilization (k=1 on the bare wide core):* the wide core diverged on 100% of B1 seeds; without stabilization the k=1 test would likely be unreadable (diverged actor). Rejected - stabilization is the necessary enabler.

## Proposal
- **Category:** offline_rl / IQL anti-freeze via action history (k=1) on a stabilized `(512,256,128)` core
- **Motivation:** B1 falsified value-optimism and isolated the binding ceiling as an intrinsic §13.6 *memoryless* yaw-flip freeze (yaw sign-flip 13-15% vs success ~2%, stalls in open space, even on the converged seed). B1 ran k=0; offline_rl has never been run with action history. Turn on the §12.3/§13.6 principled fix (k=1) to break the freeze and lift the up-weighted OOD tail, on a now-stabilized wide core so the test is readable.
- **Concrete config (mutate the B0 `recipe`):**
  - Algorithm: **IQL** (trainer wired, no plumbing).
  - Core: `actor_hidden_sizes = [512,256,128]` (mandated port, held from B1; `use_attention=True` retained as aux LIDAR extractor; `critic_hidden_sizes`/`value_hidden_sizes = [256,256,256]` as B0).
  - **HEADLINE: action history k=1.** Set `action_history_len=1` (`action_history_dim` 0->3). Dataset = **`astar_traj_frac_f21.hdf5` sliced to 69D** via the documented non-contiguous slice `concat(obs[:, :66], obs[:, 72:75])` (reuse `tools/slice_obs_to_hist1.py` logic on the f21 file - do NOT use the default `v5_clean`->`h1_clean` pair). Net input layer auto-adapts; core unchanged.
  - **Stabilization package (necessary enabler, not headline):** add `actor_dropout=0.1`; keep `use_layer_norm=True`; add `actor_weight_decay=1e-4`; lower `actor_lr` (or shared `learning_rate`) 3e-4 -> 1e-4 (cosine, 1000 warmup, min_lr_ratio 0.01 as B0). (Beeson 2024 IQL recipe.)
  - **tau reverted to anchor value:** `expectile = 0.7` (removes B1's confound; net unchanged vs B0).
  - Held fixed (= B0): temperature 3.0; batch 256; discount 0.99; num_steps 600000 (early-stop); steps_per_update 100; target_update_rate 0.005; awr_clip 0-5 / max_weight 20; reward `path_following` (proximity_scale 5.0, waypoint_index 0, velocity_dt 0.5); lidar_hidden_size 64; num_attention_heads 4; critic_weight_decay 1e-4; train at delta=0.04.
  - Eval: `main.py evaluate` with `Go1NavigationForestEnvV5/offline_rl/evaluation_config.py` (iql_mode), six-density sweep, fixed weights; **set eval `action_history_k=1` to match training** (obs-dim match; §12.3 permits obs-dim differences across experiments - the six-density sweep and weights are unchanged). 1+2 seed staging (seed 1, then 2,3 unless cratered <10%).
  - Mechanism diagnostics (CPU, reuse promoted tools): `actor_val_divergence_checkpoint_probe.py` (confirm the actor converges - validates the enabler) and `freeze_oscillation_failure_probe.py` (confirm yaw-flip rate + frozen-open % DROP at the OOD tail under k=1 - the mechanism signal, independent of composite).
- **Expected outcome:** 3-seed composite **> anchor CI upper 65.94**, target ~67-70 (Delta ~ +4 to +7 vs 62.98), gain concentrated in the up-weighted OOD tail (0.08/0.12/0.16) via reduced freeze/oscillation; in-distribution 0.01-0.04 hold at/above anchor. Mechanism: k=1 lets the policy detect "I've been turning" and commit, breaking the memoryless yaw-flip; the stabilized actor converges (no all-seed divergence), so the lift replicates across seeds (unlike B1's seed_1-only spike).
- **Expected falsification:** Hypothesis "action history k=1 on a stabilized `(512,256,128)` IQL actor breaks the offline_rl OOD-freeze ceiling" is FALSIFIED if the 3-seed mean composite does not exceed the anchor CI upper (65.94) - i.e. composite stays <= ~65.9, no movement beyond seed/GPU noise above 62.98. Disentangling null: because B1 already established that a CONVERGED k=0 actor still freezes ~=anchor, a null here (with actor convergence confirmed by the val-divergence probe) attributes the ceiling to the expert-data COVERAGE gap rather than memorylessness, routing the next batch to slice-only data augmentation (GuDA/S4RL off-expert/recovery states) instead of formulation. If instead the actor still diverges (probe fails), the null is uninformative on k=1 and the stabilization package needs strengthening first.
- **Anchor reference:** null (paradigm stream - scored against `state/anchors/offline_rl.json`, composite 62.98 [60.44, 65.94]).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in stream)
- Immutables self-check: pass — see §4.5 below

## §4.5 Immutables self-check (positive evidence, all 8)
1. **Perception LIDAR only** — obs = base(2) + LIDAR(64) + most-recent action(3) [k=1, 69D]. Action history is the agent's own past velocity command, NOT a new perception modality; no depth/camera/RGB added — OK.
2. **Locomotion frozen** — IQL policy outputs a 3D velocity command consumed by the frozen loco checkpoint (absolute path per §5); no gradients flow into locomotion, no fine-tuning — OK.
3. **Environment fundamentals fixed** — V5 env, 30x30 m room, obstacle-generation logic unchanged; training at fixed delta=0.04 — OK.
4. **Evaluation pipeline fixed** — six-density sweep [0.01..0.16] with the fixed composite weights [1,1,1,1.5,2,2.5]/9.0; iql_mode eval path unchanged. Only the obs `action_history_k` is set to 1 to MATCH the trained policy (§12.3 permits obs-dim differences across experiments); no test-time action correction / OPEX / TTT — OK.
5. **Training-data scale fixed** — reuse the existing `astar_traj_frac_f21.hdf5` (~10k-scale), sliced to 69D; NO re-collection, NO 10x scale-up — OK.
6. **Core MLP (512,256,128) immutable** — actor fusion core stays EXACTLY [512,256,128]; dropout 0.1 and weight decay 1e-4 are training regularizers (not size changes); LayerNorm already present; the input adapter resize 66D->69D for k=1 is an auxiliary module around the core ("auxiliary modules ... may have their own dimensionalities" — §5) — OK.
7. **Env = Go1NavigationForestEnvV5** — yes, not V3, not a new variant — OK.
8. **No curriculum** — static offline dataset; training-time delta=0.04, room size, obstacle params, reward weights, goal distribution all fixed across steps. Dropout/weight-decay/k=1/cosine-LR are optimization-/formulation-side (explicitly permitted by §5), not a training-distribution schedule — OK.

All 8 clear -> finalize. No revision pass needed.
