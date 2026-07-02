# Iteration 1 — Stream `d09`, Batch 1

## Design context considered
- summary_so_far §6 unknowns Q1–Q4 (does view-invariance move OOD; output vs feature consistency;
  augmentation design; the immutable-boundary framing).
- §12.6: d08–d09 anchorless, bar = `expected_falsification`; §4.4 paradigm-discovery clause permits a
  single-seed fast kill.
- §13.1: the deliverable is the *smallest ID↔OOD gap*; §2 composite up-weights δ≥0.08.
- The §4.5 immutables block (8 items), held in view throughout — the augmentation must not become env
  density-randomization (would violate #3/#8) or a data scale-up (#5).
- Distinctness from d08: d08's websearch points to world-model / JEPA / next-LIDAR-scan *predictive*
  self-supervision. d09 must use a different mechanism → **invariance regularization** (consistency
  across perturbed views), not prediction. Confirmed distinct.
- Internal baseline reference: `state/anchors/pil_control.json` (78.72 composite, OOD tail
  δ=0.08/0.12/0.16 = 83/70/62%) — gives a curve to sanity-check the paired un-augmented BC run against.

## Proposal reasoning
**Why this category (density-invariance regularization paradigm).** The central project question
(§13.1) is *why* LIDAR-only policies generalize across density. Every paradigm stream attacks it
indirectly via the choice of training signal. d09 attacks it *directly*: it posits that OOD survival is
limited by features that are sensitive to apparent obstacle density, and that we can manufacture
invariance by showing the policy density-shifted *views of the same scene* and penalizing it for
behaving differently. This is a genuinely new training mechanism not present in any of the 5 paradigm
streams (none of them apply observation-consistency losses), and it directly produces a falsifiable
statement about the source of generalization — exactly the "genuine experiment" §1 asks for. Whether it
succeeds or fails we learn something: success → density-invariant features are the lever; null → BC
already captures density-robust features and the gap lives elsewhere.

**Why this substrate (BC velocity / pil_control pipeline).** I weighed PPO (DrAC-native) vs BC. BC wins
for batch-1 feasibility: (a) it reuses the existing fixed 10k-scale `v5_clean.hdf5` with no env
interaction, so a paired baseline+treatment run is fast (minutes-to-low-hours, not RL-scale); (b) the
consistency loss is trivially clean on a supervised objective —
`L = L_BC(clean) + λ·D(π(clean), π(aug))`; (c) it avoids PPO instability confounding the mechanism test;
(d) a strong, recently re-anchored internal baseline (pil_control B0, 78.72) exists to sanity-check the
paired control. The mechanism (not the substrate) is the novelty, and the websearch confirms the
consistency loss ports across paradigms — so a BC-substrate result transfers.

**Why output-consistency first (Q2).** Output-consistency (match the 3D velocity action across clean vs
augmented views) requires *zero* architecture change — cleanest possible core-MLP compliance — and is
the minimal test of the hypothesis. Feature-consistency (penultimate alignment, an aux projection head)
is the natural batch-2 escalation if output-consistency is a no-op. Start minimal.

**Why this augmentation (Q3).** To span the density manifold in observation space without touching the
env: per-step, perturb a random fraction p of the 64 LIDAR beams with a mix of (i) **occlusion** —
*lower* random beams toward 0 (simulates extra nearby trees → denser view), (ii) **clearing** — *raise*
random beams toward 1 (simulates removed trees → sparser view), and (iii) **range jitter** — small
Gaussian noise on all beam ranges. Magnitudes/fraction are sampled from a *fixed* distribution applied
identically at every training step (critical for the no-curriculum self-check). This is the
Random-Beams / Learnable-Point-Drop family the websearch cited, recast as an input regularizer.

**Alternatives weighed and rejected for the headline.** (a) PointNet count-invariant set encoder —
invariance by construction, but §12.8 explicitly calls a LIDAR-architecture swap a *routine* knob, not
"totally new"; rejected as headline (kept as a future comparison arm). (b) Test-time adaptation
(ILA/TARL/density-resampling-TTA) — strongly OOD-targeted but borderline against the immutable eval
pipeline (#4); rejected for batch-1, flagged as a batch-2 stretch. (c) PPO+DrAC substrate — valid but
slower and instability-confounded; deferred.

**Falsification design.** anchorless → I run a *paired* internal control: identical BC config with
augmentation+consistency OFF (which should reproduce ~the pil_control 78.72 OOD curve) vs ON. The Δ on
the OOD-weighted composite (and specifically per-density success at δ≥0.08) is the signal, measured
against the ±0.3pp eval-determinism floor. Falsify fast at seed 1 per §4.4.

## Proposal
- **Category:** density-invariance regularization (new training mechanism; observation-space
  augmentation + consistency loss). Topic slug for subdir rename: `d09_density_invariance_reg`.
- **Motivation:** Test directly whether OOD density generalization is bottlenecked by density-*sensitive*
  LIDAR features. Manufacture invariance by penalizing behavioral divergence across density-shifted
  *views of the same δ=0.04 scene*, without ever changing the env density. Produces a transferable,
  falsifiable statement about the source of generalization (§1, §13.1).
- **Concrete config:**
  - **Substrate:** BC velocity trainer (`src/navigation/imitation/bc_trainer/bc_trainer.py`), data
    `data/imitation/forest/v5_clean.hdf5` (the fixed ~10k-scale bundle). Mirror the pil_control B0
    recipe for the paired control: action_history_len=0 (obs_dim 66) to match the 78.72 anchor curve,
    ~600k steps, batch 1024, lr 1e-3 cosine, warmup 1000.
  - **New aux module #1 — LIDAR density-augmentation (input-space):** per training sample, with prob 1.0
    produce a second "augmented view" of the 64-beam LIDAR slice: pick fraction p~U[0.1,0.3] of beams;
    split between *occlude* (beam←beam·U[0,1], denser) and *clear* (beam←beam+U[0,1]·(1−beam), sparser);
    add range jitter N(0,σ=0.02) clipped to [0,1]. Base/goal/action-history dims untouched. The
    perturbation distribution is FIXED across all training steps (no schedule).
  - **New aux module #2 — consistency loss:** `L = L_BC(clean) + λ·MSE(π(clean), π(aug))`, λ=1.0
    (tunable; the consistency target uses stop-gradient on the clean branch, SVEA-style). Both views
    pass through the *same* immutable (512,256,128) core; no new layers added.
  - **Runs:** A = baseline (λ=0, aug off) — internal control; B = treatment (aug on, λ=1.0). Seed 1
    each first; launch seeds 2&3 (per the 1+2 protocol) only if B is not cratered/falsified at seed 1.
  - **Eval:** unified path — `main.py evaluate` with the **pil_control** eval config
    (`Go1NavigationForestEnvV5/pil_control/evaluation_config.py`, pil_mode=True), six-density sweep,
    determinism flags on. No eval-pipeline change.
- **Expected outcome:** treatment B improves the OOD tail vs control A — target +3 to +6 pp on per-
  density success at δ=0.08/0.12/0.16, lifting the weighted composite by roughly +2 to +4 pp, while
  δ=0.04 stays within ~±1 pp of control (smaller ID↔OOD gap = the §13.1 deliverable). Mechanism: the
  consistency penalty pulls features toward density-invariance, so the policy degrades more gracefully as
  beams crowd at high density.
- **Expected falsification:** *Density-invariance regularization is FALSIFIED if treatment B's
  OOD-weighted composite does not exceed the paired un-augmented control A by more than the ±0.3 pp
  eval-determinism floor, AND per-density success at δ≥0.08 shows no gain over A.* (Single-seed kill
  permitted per §4.4 paradigm-discovery clause.)
- **Anchor reference:** `null` (d09 is anchorless by construction; bar = the falsification clause above).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Immutables self-check: pass — see below.

## §4.5 Immutables self-check (positive evidence, all 8)
1. **Perception LIDAR only:** augmentation perturbs the existing 64-beam LIDAR slice of the observation
   vector; no depth/camera/RGB feature is added — OK.
2. **Locomotion frozen:** BC trains only the navigation policy; the loco checkpoint is referenced
   read-only by the eval wrapper, no gradients flow into it — OK.
3. **Environment fundamentals fixed:** the augmentation is applied to the *observation tensor inside the
   data loader*, NOT to the simulator. Obstacle generation, physics, and the 30×30 m room are untouched;
   demos remain the fixed δ=0.04 `v5_clean.hdf5`. No env density-randomization — OK.
4. **Evaluation pipeline fixed:** evaluated with the stock pil_control six-density eval config and fixed
   composite weighting; only target density varies; no TTA at eval time — OK.
5. **Training-data scale fixed:** the number of unique expert demonstrations (state-action pairs in
   `v5_clean.hdf5`) is unchanged; augmentation creates perturbed *views* of existing samples (standard
   RAD/DrAC input regularization), not newly collected demos and not a 10× scale-up — OK.
6. **Core MLP (512,256,128) immutable:** headline version adds NO layers inside the core; the
   consistency loss operates on the existing 3D action outputs; both views share the same core MLP — OK.
7. **Env = Go1NavigationForestEnvV5:** demos are V5 and eval uses the V5 pil_control config — OK.
8. **No curriculum:** training distribution is fixed — δ=0.04 demos throughout; the augmentation
   perturbation distribution (p, occlude/clear split, jitter σ) is CONSTANT at every training step, never
   annealed/ramped as a function of step, and never changes the *env* density (still δ=0.04). Reward,
   room, goal, obstacle-gen all fixed. It is observation-noise regularization, not a density schedule — OK.

All 8 clear → finalize.
