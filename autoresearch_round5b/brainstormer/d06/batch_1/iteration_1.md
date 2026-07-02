# Iteration 1 — Stream `d06`, Batch 1

## Design context considered
- **Unknowns (summary_so_far §6)**: (1) is OOD collapse a perception-representation artifact
  fixable by a density-invariant encoder; (2) does that encoder compose with the strongest
  paradigm (privileged_rl); (3) recipe-B (architecture, low infra risk) vs recipe-A
  (offline→online, high infra risk) for a single batch-1.
- **§12.6** — d06 is a combination/improvement hybrid; batch-1 designs from paradigm priors,
  blind to siblings. Cross-paradigm hybrids and "transfer of a paradigm mechanism" are in scope.
- **§12.8** — PointNet set view is "permutation-invariant; density-invariant by construction";
  non-default LIDAR architectures as auxiliary perception heads around the core are explicitly
  legal.
- **§13.5** — highest-value R5 outcome is breaking the shared OOD ceiling by changing the
  *formulation/perception*, not the method.
- **Immutables (§5)**: core MLP (512,256,128) fixed (aux modules free); LIDAR-only; frozen
  loco; V5 env; train δ=0.04 only, no curriculum; ~10k-demo scale (N/A — online RL uses no
  demos).
- **Anchor inventory** (`state/anchors/*.json`, `state/streams/` empty → none abandoned; all
  `provisional:false`):
  | stream | composite mean | provisional | abandoned |
  |---|---|---|---|
  | privileged_rl | 85.83 | no | no |
  | pure_rl | 83.00 | no | no |
  | pil_control | 78.72 | no | no |
  | pil_trajectory | 63.39 | no | no |
  | offline_rl | 62.98 | no | no |
  All five are valid anchor-reference candidates.

## Proposal reasoning
**Why a hybrid of privileged_rl + density-invariant perception, not offline→online.**
The single highest-leverage target is the shared OOD collapse, and the composite up-weights
exactly the cells that collapse (δ=0.08 w=1.5, 0.12 w=2.0, 0.16 w=2.5; weights sum to the
divisor 9.0, so composite is a weighted-mean success rate). Two recipes attack it:
- Recipe A (offline→online) has a higher ceiling but the repo has **no wired offline→online
  trainer** and online RL here is PPO not the off-policy SAC the literature assumes — a batch-1
  spent largely on infra wire-up risks the §4.6 SLURM-ALGO cap before testing the hypothesis.
- Recipe B (recommended by websearch) is a **mechanistic, low-infra-risk** bet: a permutation-
  invariant set encoder is density-invariant *by construction* (§12.8). It directly tests
  unknown #1 — whether OOD collapse is a perception-representation artifact — which is exactly
  the §13.5 "change the formulation" move.

I reserve recipe A as a candidate for a later d06/d07 batch once a trainer exists.

**Why build on privileged_rl specifically (the hybrid, not a plain pure_rl+PointNet).** To be
a genuine *combination* (§12.6) and not just an architecture swap, the slot transfers the
privileged_rl paradigm mechanism (asymmetric actor-critic: privileged critic, LIDAR-only
actor) AND adds the density-invariant actor perception. This stacks the two strongest available
levers: the privileged critic gives the cleanest training signal (highest anchor, 85.83), and
the set encoder targets the residual OOD gap the privileged critic does not close on its own
(its δ=0.16 cell is still only 64%, the largest weighted deficit). This directly tests unknown
#2 (does the density-invariant encoder compose with the strongest paradigm). Anchor lineage is
therefore privileged_rl.

**Concrete architecture (auxiliary head around the immutable core).** Actor perception: each of
the 64 LIDAR beams → a point feature `(sin θ_i, cos θ_i, normalized_range_i)` → shared 2-layer
per-point MLP (e.g. [64, 64]) → symmetric **max-pool** over the 64 beams → 128-dim global LIDAR
embedding. Concat with the 2-D base/goal features + the `3k` action-history dims (k=1 default),
then feed the **unchanged core MLP (512,256,128)** → 3-D velocity. Only the actor's LIDAR
ingestion changes; the privileged critic keeps its standard architecture reading
`privileged_state` (strategy="privileged_rl"). The core hidden sizes are untouched — the
PointNet is an auxiliary perception module, explicitly legal under §5/§12.8. The first core-MLP
layer's input width adapts to the 128+2+3 embedding (input width is not a "hidden size").

**Alternatives weighed and rejected.**
- *Circular CNN instead of PointNet*: shift-equivariant on the ring but NOT density-invariant
  (it still consumes a fixed 64-vector whose occupancy statistics shift with density). PointNet's
  invariance is to the *count* of returns, which is the quantity that changes across the sweep —
  a tighter match to the failure mode. Keep CNN as a fallback for a later batch.
- *Add an aux occupancy/collision-risk prediction head (SCOPE)*: attractive but adds a second
  uncontrolled variable to a batch-1; I keep the slot to one mechanism (the set encoder) so the
  result is attributable. The aux head is a clean follow-up if the encoder helps.
- *LIDAR dropout/jitter*: orthogonal and cheap but the websearch flags a safety caveat (noise can
  raise risk-taking); not a primary OOD mechanism. Deferred.
- *Anchor on pure_rl (lower 83.0 bar)*: the lineage actually derives from privileged_rl (the
  asymmetric critic is the transferred mechanism), so referencing privileged_rl is the honest
  attribution and sets the harder, frontier-pushing bar appropriate to a hybrid stream.

**Expected magnitude.** privileged_rl composite = 85.83 with the deficit concentrated at
δ=0.16 (64%, weight 2.5) and δ=0.12 (89%, weight 2.0). Each +1pp at δ=0.16 adds +2.5/9 ≈ +0.28
composite; at δ=0.12, +2.0/9 ≈ +0.22. If the density-invariant encoder lifts δ=0.16 by ~12pp
(64→~76) and δ=0.12 by ~2pp (89→~91) with ID cells held, composite gains ≈ +3.7 → ~89-90. I set
the falsification bar conservatively at +1.5pp over the anchor.

## Proposal
- **Category**: cross-paradigm hybrid — privileged asymmetric actor-critic (mechanism transfer)
  + density-invariant PointNet LIDAR set-encoder (auxiliary perception head around the immutable
  core MLP).
- **Motivation**: the shared, high-weighted OOD density collapse (§13.5) looks like a perception-
  representation artifact: flat-vector LIDAR encoders are trained on δ=0.04 occupancy statistics
  and drift OOD. A permutation-invariant set encoder is density-invariant by construction (§12.8),
  and stacking it on the strongest paradigm (privileged_rl, 85.83) tests whether the two strongest
  levers compose.
- **Concrete config**:
  - Base: `src/navigation/configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py`,
    strategy="privileged_rl" (asymmetric AC; privileged critic via `privileged_state`, LIDAR-only
    actor). V5 env, frozen loco (`example_data/locomotion/.../000100270080`), ~15M PPO steps,
    reward weights = privileged/pure defaults, `action_history_len=1` (R5 default).
  - Architecture change (actor only): PointNet set-encoder on the 64 LIDAR beams — per-beam
    feature `(sin θ_i, cos θ_i, norm_range_i)` → shared per-point MLP [64,64] → symmetric max-pool
    → 128-D global embedding → concat with 2-D base/goal + 3-D (k=1) action history → **core MLP
    (512,256,128) unchanged** → 3-D velocity. New auxiliary module class added under
    `src/navigation/networks/` (e.g. `pointnet_lidar_encoder.py`); core untouched.
  - Critic: unchanged privileged critic.
  - Training distribution fixed at δ=0.04 throughout; no curriculum. Optimization schedules
    (LR/warmup) inherited from the privileged_rl config, permitted.
  - Eval: unified path — `main.py evaluate
    src/navigation/configs/Go1NavigationForestEnvV5/privileged_rl/evaluation_config.py`
    --checkpoint <ckpt> --density-only, six-density sweep, det flags. (The new actor encoder must
    be instantiable by the evaluator's loader; the builder wires the network class so the eval
    config picks it up — flag for experiment-builder.)
  - Seeds: seed 1 first; launch seeds 2,3 unless seed-1 composite < 10% (cratered gate, §4.4).
- **Expected outcome**: weighted composite rises above the privileged_rl anchor (85.83), target
  ~89-90 (+~3.7), with the gain concentrated in the up-weighted OOD cells (δ=0.16: 64→~76;
  δ=0.12: 89→~91) and ID cells (δ≤0.04) held ≥ anchor. Mechanism: set-pool invariance to the
  number of obstacle returns → less feature drift from the δ=0.04 training manifold to high δ.
- **Expected falsification**: Hypothesis H — that a density-invariant PointNet LIDAR encoder on a
  privileged asymmetric actor-critic improves OOD density generalization — is FALSIFIED if the
  weighted composite does not exceed the privileged_rl anchor (85.83) by ≥1.5 pp, i.e. the
  high-density cells (δ=0.12, δ=0.16) do not improve over the privileged_rl anchor.
- **Anchor reference**: `["privileged_rl"]` (lineage derives from the privileged_rl asymmetric-AC
  recipe; interesting-threshold = max referenced anchor mean = 85.83). Non-abandoned,
  non-provisional — valid per ADR 0009.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (no prior batches)
- Immutables self-check: pass — see below.

## Immutables self-check (§4.5; positive evidence per item)
1. **Perception LIDAR only**: actor encodes ONLY the 64 LIDAR beams (+ base/goal/action-history
   state); no depth/camera/RGB. The privileged critic reads `privileged_state` (positions/
   waypoints — state, not a perception modality) and is training-only; the deployed actor is
   LIDAR-only — this IS the sanctioned privileged_rl paradigm (§12.2). OK.
2. **Locomotion frozen**: PPO trains the navigation actor/critic only; loco referenced by
   absolute checkpoint path, no gradients into it. OK.
3. **Environment fundamentals fixed**: physics, 30×30 m room, obstacle-generation logic
   untouched; only the actor network architecture changes. OK.
4. **Evaluation pipeline fixed**: standard six-density sweep with fixed composite weights via
   `main.py evaluate` + the privileged_rl V5 eval config; only target density varies. OK.
5. **Training-data scale fixed**: online RL uses NO demonstrations, so no demo scale-up; ~15M
   env steps is the privileged_rl default, not a 10× data change. OK.
6. **Core MLP (512,256,128) immutable**: the PointNet is an auxiliary perception head feeding the
   core; the core's hidden sizes stay (512,256,128). Only the first-layer input width adapts
   (input width is not a hidden size; §5/§12.8 permit aux modules of free dimensionality). OK.
7. **Env = Go1NavigationForestEnvV5**: base config is the privileged_rl V5 training config; not
   V3, not a new variant. OK.
8. **No curriculum**: training-time density fixed at δ=0.04 with no schedule; room size, obstacle
   params, reward weights, goal distribution constant across steps. Only LR/warmup schedules vary
   (optimization-side, explicitly permitted, not curriculum). OK.
All 8 clear → finalize.
