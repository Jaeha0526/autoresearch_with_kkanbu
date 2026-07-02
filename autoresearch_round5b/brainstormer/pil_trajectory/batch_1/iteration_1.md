# Iteration 1 — Stream `pil_trajectory`, Batch 1

## Design context considered
- **Unknowns (summary §6)**: is the up-weighted high-density falloff
  (anchor 0.08:62 | 0.12:48 | 0.16:45) driven by **MSE mode-averaging** under
  left/right perceptual symmetry, or by capacity / compounding pure-pursuit error
  / demo coverage? The composite metric up-weights exactly these densities
  (weights 1.5/2.0/2.5), so any mechanism that lifts them is high value.
- **§12.5 anchors**: 10 waypoints, `trajectory_scale=5.0` PINNED, `lookahead_index`
  tunable, `TrajectoryPolicyNetwork` (obs → core MLP → 20-dim), dataset
  `v5_clean_trajectory.hdf5`, k tunable but B0/anchor are k=0.
- **§4.5 directive**: paradigm stream WITH human-seeded batch 0 → batch-1 must be a
  **modification of the B0 recipe**, run under the full 1+2 seed protocol, scored
  against the non-provisional anchor (composite 63.39).
- **B0 recipe (the thing to mutate)**: bc_trajectory, k=0/66D, lr 1e-3 constant,
  batch 1024, horizon 10, scale 5.0, core MLP [512,256,128] + LIDAR attention,
  unimodal MSE waypoint regression.
- **Immutables (§5)**: LIDAR-only; loco frozen; V5 env; 6-density eval pipeline +
  fixed composite weights; ~10k demo scale; core MLP (512,256,128) non-negotiable
  but auxiliary modules free; no curriculum.

## Proposal reasoning
The websearch's #1 highest-leverage move and the central unknown coincide: the
residual high-density collisions look like **unimodal-MSE mode-averaging**. Under
left/right symmetric obstacle layouts (common at high density) two valid avoidance
trajectories exist; an MSE-trained regressor minimizes loss by predicting their
*average* — a near-straight waypoint path — which pure-pursuit then drives into the
obstacle. This precisely explains the monotone falloff concentrated at the
up-weighted densities and is the cleanest single-mechanism hypothesis to test.

I therefore mutate exactly **one** thing in the B0 recipe: replace the unimodal-MSE
waypoint head with a **multimodal CVAE head (ACT-style, arxiv 2304.13705)** wrapped
*around* the immutable core MLP. Training: a small per-sample style encoder maps
(obs, ground-truth waypoints) → latent z (reparameterized); the decoder consumes
the core-MLP feature vector + z → 20-dim waypoints; loss = waypoint MSE
(reconstruction) + β·KL. Inference: sample z from the prior (z=0 / mean for the
deterministic eval) so the head emits a *single committed* mode instead of an
average. β is annealed 0→target over an early warmup to avoid posterior collapse
(an optimization-side schedule on a loss weight — NOT curriculum; training-data
distribution is untouched).

Everything else stays at B0: **k=0 / 66D** (per the B0 NOTE and websearch — keeps
the comparison confound-free), lr 1e-3 constant, batch 1024, horizon 10,
`trajectory_scale=5.0` pinned, dataset = the k=0 slice of
`v5_clean_trajectory.hdf5`, core MLP (512,256,128) + LIDAR attention untouched,
`lookahead_index` unchanged. This isolates the head as the single intended change,
so any composite movement is attributable to the multimodality fix.

**Alternatives weighed and rejected for batch-1:**
- *Pure-pursuit `lookahead_index` sweep*: cheapest possible mover, but it is an
  eval-time control param requiring no retrain — degenerate under the 1+2 seed
  protocol and tests no training mechanism. Better held as a later cheap probe.
- *Horizon sweep / shorter horizon*: requires re-deriving the trajectory dataset
  and the websearch explicitly warns longer↔OOD is non-monotone — a tuning axis,
  weaker mechanistic story than mode-averaging. Defer.
- *DAgger / DART covariate-shift attack*: directly targets the 98→45 falloff and is
  well-motivated, but DAgger needs an online privileged-expert relabel loop (heavy
  build) and answers a *data* question; batch-1 should first answer the cheaper
  *architectural* question (is the bottleneck the unimodal head?). Reserve for a
  later batch, informed by this result.
- *MDN / BeT discrete-mode head instead of CVAE*: viable simpler multimodal variant
  (WTA/best-of-K loss, argmax-component at inference, no KL-collapse risk). Rejected
  as the primary because CVAE is the directly-cited ACT recipe for waypoint chunks
  and integrates with the existing continuous 20-dim regression head with minimal
  change to the output contract; noted as the fallback if CVAE posterior collapses.

## Proposal
- **Category**: architecture / distributional-policy-head (multimodal CVAE waypoint
  head to break MSE mode-averaging)
- **Motivation**: the anchor's up-weighted high-density falloff (0.08:62 | 0.12:48 |
  0.16:45) is consistent with unimodal-MSE mode-averaging under left/right
  symmetry — averaged waypoints feed pure-pursuit a near-straight path into
  obstacles. A multimodal head lets the policy commit to one avoidance mode.
- **Concrete config**: mutate B0's single field — the waypoint head. Add an
  ACT-style CVAE around the immutable core MLP:
  - Encoder (train-only): (66D obs, GT 20-dim waypoints) → small MLP → (μ, logσ) for
    latent z (dim ~8–16, an auxiliary dim, free per §5). Reparameterize.
  - Decoder: concat[core-MLP feature, z] → small MLP → 20-dim waypoints.
  - Core MLP unchanged: 66D → [512,256,128] (+ existing LIDAR attention).
  - Loss: waypoint MSE + β·KL(q(z|·)‖N(0,I)); β annealed 0→~1e-3 over first ~5k
    steps (loss-weight warmup, not curriculum).
  - Inference: z = prior mean (0) → single committed deterministic trajectory;
    pure-pursuit conversion unchanged (`lookahead_index` at B0 default).
  - All else fixed at B0: bc_trajectory, k=0/66D (slice of v5_clean_trajectory.hdf5),
    lr 1e-3 constant, batch 1024, horizon 10, `trajectory_scale=5.0`, early stopping.
  - Seeds: 1, then 2 & 3 via the 1+2 staged protocol (§4.4) unless seed-1 craters
    (<10% composite).
  - Build touches: `TrajectoryPolicyNetwork` (add CVAE enc/dec around core) and
    `bc_trainer_trajectory.py` (reparam + KL term + β anneal). Eval path unchanged
    (per-stream `pil_trajectory/evaluation_config.py`, `policy_type="trajectory"`).
- **Expected outcome**: composite rises above the 63.39 anchor, with the gain
  concentrated in the up-weighted high densities — target ~0.08:65→70, 0.12:48→55,
  0.16:45→55, low densities held (≥97/93/76). Expected composite ~68–72
  (≈ +5–9 over anchor). Rationale: removing the averaging bottleneck most helps
  where symmetric layouts are frequent (dense forests).
- **Expected falsification**: the hypothesis that high-density collisions are caused
  by MSE mode-averaging is FALSIFIED if the 3-seed mean 6-density composite does not
  exceed the 63.39 anchor by ≥3 pp AND the high-density success rates (δ=0.08/0.12/
  0.16) do not improve over anchor (62/48/45) — i.e. breaking unimodality did not
  move the up-weighted densities.
- **Anchor reference**: null (paradigm stream — scored against its own
  `state/anchors/pil_trajectory.json`, per ADR 0009).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Immutables self-check: pass — see below

## Immutables self-check (§4.5, positive evidence on the proposed config)
1. **Perception LIDAR only**: head consumes the same 66D obs (base + 64-beam LIDAR);
   no depth/camera/RGB added — OK.
2. **Locomotion frozen**: bc_trajectory trains only TrajectoryPolicyNetwork;
   waypoints → pure-pursuit → 3D velocity → frozen loco checkpoint; no gradients
   into loco — OK.
3. **Environment fundamentals fixed**: BC trains on fixed demos; no physics / 30×30
   room / obstacle-gen change; env is unmodified — OK.
4. **Evaluation pipeline fixed**: same 6-density sweep + fixed composite weights via
   `pil_trajectory/evaluation_config.py`; mode selection is internal to the network
   forward pass (z=prior mean), the eval harness is untouched; only target density
   varies — OK.
5. **Training-data scale fixed**: reuses the existing ~10k-scale
   `v5_clean_trajectory.hdf5` (k=0 slice); no re-collection, no 10× scale-up — OK.
6. **Core MLP (512,256,128) immutable**: core hidden sizes unchanged; CVAE
   encoder/decoder + latent z are auxiliary modules around the core with their own
   (free) dims — OK.
7. **Env = Go1NavigationForestEnvV5**: eval/training use V5 only; no V3 — OK.
8. **No curriculum**: trains on the fixed demo distribution at fixed density; no
   density/room/reward schedule across steps. The β-KL anneal and constant LR are
   optimization-side loss-weight/LR settings, explicitly permitted (not
   curriculum) — OK.
- All 8 clear → finalize.
