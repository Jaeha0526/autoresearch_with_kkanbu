# Brainstormer Report — Stream `pil_trajectory`, Batch 1

**Stream**: pil_trajectory
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: architecture / distributional-policy-head — multimodal CVAE
  (ACT-style) waypoint head to break MSE mode-averaging.
- **Motivation**: the B0 anchor's falloff is concentrated in the up-weighted high
  densities (0.08:62 | 0.12:48 | 0.16:45; composite weights 1.5/2.0/2.5). This
  pattern is consistent with **unimodal-MSE mode-averaging**: under left/right
  symmetric obstacle layouts (frequent at high density) two valid avoidance
  trajectories exist, and MSE minimizes loss by predicting their average — a
  near-straight waypoint path that pure-pursuit chases into the obstacle. The
  websearch ranks a distributional/multimodal head as the highest-leverage move
  for a paradigm stream.
- **Concrete config** (mutate exactly one field of the B0 recipe — the waypoint
  head): wrap an ACT-style CVAE around the **immutable** core MLP. Train-only
  encoder (66D obs, GT 20-dim waypoints) → (μ, logσ), latent z dim ~8–16
  (reparameterized); decoder concat[core-MLP feature, z] → 20-dim waypoints; loss =
  waypoint MSE + β·KL with β annealed 0→~1e-3 over the first ~5k steps
  (loss-weight warmup, not curriculum). Inference: z = prior mean (0) → a single
  committed deterministic trajectory; pure-pursuit conversion unchanged. **All else
  held at B0**: bc_trajectory, **k=0 / 66D** (slice of `v5_clean_trajectory.hdf5`,
  per the B0 NOTE to keep the comparison confound-free), lr 1e-3 constant, batch
  1024, horizon 10, `trajectory_scale=5.0` PINNED, core MLP [512,256,128] + LIDAR
  attention, `lookahead_index` at B0 default, early stopping. Seeds via 1+2 staged
  protocol (1, then 2 & 3 unless seed-1 craters <10%). Build touches:
  `TrajectoryPolicyNetwork` (CVAE enc/dec around core) and
  `bc_trainer_trajectory.py` (reparam + KL + β anneal); eval path unchanged
  (`pil_trajectory/evaluation_config.py`, `policy_type="trajectory"`).
- **Expected outcome**: 3-seed mean composite rises above the 63.39 anchor with the
  gain concentrated in the up-weighted high densities (target 0.08≈70, 0.12≈55,
  0.16≈55; low densities held ≥97/93/76) → composite ≈ 68–72 (≈ +5–9 over anchor).
- **Expected falsification**: the MSE-mode-averaging hypothesis is FALSIFIED if the
  3-seed mean 6-density composite does not exceed the 63.39 anchor by ≥3 pp AND the
  high-density success rates (δ=0.08/0.12/0.16) do not improve over anchor
  (62/48/45) — i.e. breaking unimodality failed to move the up-weighted densities.
- **Immutables self-check**: pass — all 8 §5 immutables respected (LIDAR-only obs;
  loco frozen, no gradients into it; fixed V5 env + demos; eval pipeline + composite
  weights untouched, mode selection internal to the forward pass; ~10k demo scale
  reused via k=0 slice; core MLP (512,256,128) unchanged with CVAE as free auxiliary
  modules; V5 env only; no curriculum — β-KL anneal & constant LR are permitted
  optimization-side settings). Positive-evidence detail in iteration_1.md §
  "Immutables self-check".
- **Anchor reference**: null (paradigm stream; scored against its own
  `state/anchors/pil_trajectory.json`, composite 63.39, non-provisional).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | architecture / distributional head | ACT-style multimodal CVAE waypoint head around the immutable core MLP to break MSE mode-averaging at high density; all other B0 knobs fixed (k=0, lr 1e-3, scale 5.0) | filled |
