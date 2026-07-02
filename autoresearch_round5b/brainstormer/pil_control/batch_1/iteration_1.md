# Iteration 1 — Stream `pil_control`, Batch 1

## Design context considered
- summary_so_far §6 UNKNOWNs: dense-density OOD collapse is the only headroom (anchor 0.08:83 / 0.12:70 / 0.16:62 vs in-distribution 92–99); is a data-side robustness lever enough to close it without touching the immutable core; what augmentation magnitude; beatability over a single-seed anchor; k held at 0.
- §12.4 conventions: BC on (obs, 3D velocity), `StudentPolicyNetwork` over core MLP, dataset v5_clean.hdf5, k sliced from canonical bundle (no re-collection), default lr 1e-3 cosine / batch 1024 / warmup 1000.
- §5 immutables (all 8) held in view, especially: LIDAR-only perception, training-data scale fixed (no re-collection / no 10×), core MLP (512,256,128) immutable, no curriculum (training-time obstacle density δ=0.04 fixed, but optimization-side / input-noise regularizers permitted), env = Go1NavigationForestEnvV5.
- Mandate: this proposal MUST be a mutation of the B0 recipe (read from `experiment_cards/pil_control/batch_0/B0.json` `recipe` block), scored against `state/anchors/pil_control.json` (composite 78.72, single_seed, obs_dim=66).
- Anchor reference: paradigm stream → null (scored vs own anchor).

## Proposal reasoning
The B0 recipe is a fully-specified BC velocity policy whose only weakness is dense-density covariate shift. The websearch ranks **training-time LIDAR augmentation** as the highest risk/reward, §5-clean single lever, above a Conv1D encoder (bigger architectural swap; B0 already has a LIDAR-attention aux head) and above any k change (flagged a hazard, and changing k would confound the k=0 anchor comparison).

Augmentation is the minimal, attributable mutation of the B0 recipe: every recipe field stays identical (algorithm, pil_mode, env, k=0/66D, core MLP + LIDAR attention, lr 1e-3 cosine, batch 1024, warmup 1000, dataset v5_clean[:, :66]) except a single new training-time transform applied to the LIDAR slice of each minibatch. It is data-side, so it does not touch the immutable core MLP, does not add a modality (still LIDAR), does not regenerate or scale data (same v5_clean trajectories, perturbed on the fly), and is NOT a curriculum (augmentation params are fixed for the whole run; obstacle density stays δ=0.04). It directly attacks the mechanism: perturbing/dropping beams during training teaches invariance to the denser, partially-occluded LIDAR returns seen at δ≥0.08, which is exactly where B0 collapses.

Alternatives weighed and rejected this batch:
- **Conv1D / circular-CNN LIDAR encoder (websearch #2):** plausible and §5-legal (aux module), but a larger architectural change on top of B0's existing attention head, harder to attribute, and higher implementation cost. Better as a later batch once the cheap data-side lever is characterized.
- **Stable-BC / DART-style Jacobian regularizer:** strongest in theory but highest implementation cost (stability term); dropout is the trivial, well-understood fallback the websearch itself recommends first.
- **Changing k (0→1):** flagged hazard under distribution shift and would change obs dim, confounding the k=0 anchor. Held fixed.

Magnitude: start at beam-dropout p=0.15 (set dropped beams to the no-return / max-range sentinel, mimicking occlusion/missed returns) + Gaussian range jitter σ=0.025 (≈2.5% of normalized range), applied only to the 64 LIDAR dims (obs[2:66]); base goal dims (obs[0:2]) and the 3D velocity labels are untouched. These are mid-range values from the LIDAR-augmentation literature cited by the websearch — strong enough to move δ≥0.08, mild enough to preserve the saturated in-distribution band.

Seed protocol (ADR 0004 / project.yaml): train seed 1 first; if seed-1 composite ≥ 10% (cratered gate), launch seeds 2 and 3; report mean ± stratified bootstrap 95% CI. A beat of 78.72 must clear the ~1.4pp determinism floor.

## Proposal
- Category: pil_control / BC velocity + training-time LIDAR augmentation (data-side robustness, no architecture change)
- Motivation: Close B0's dense-density OOD collapse (anchor 0.08:83→0.16:62) — the only weighted-composite headroom — with the cheapest §5-clean lever the websearch ranks first, applied as a single attributable mutation of the B0 recipe.
- Concrete config: Mutate the B0 recipe (`experiment_cards/pil_control/batch_0/B0.json` `recipe`). KEEP IDENTICAL: algorithm=bc, pil_mode=true, env=Go1NavigationForestEnvV5, action_history_len=0 (obs_dim=66), network MLP [512,256,128] + LIDAR attention aux head, lr=1e-3, lr_schedule=cosine, warmup_steps=1000, min_lr_ratio=0.01, batch_size=1024, early_stopping_enabled=true, dataset=`data/imitation/forest/v5_clean.hdf5[:, :66]` (k=0 slice, no re-collection). ADD ONE THING: on-the-fly training-time LIDAR augmentation applied to obs[2:66] (the 64 beams) in the BC trainer's minibatch path — (a) beam dropout p=0.15, dropped beams set to the no-return/max-range sentinel; (b) additive Gaussian range jitter σ=0.025 of normalized range. Augmentation applied to inputs only; goal dims obs[0:2] and 3D velocity labels untouched; augmentation OFF at eval. CHANGE seed to the protocol seeds (1, then 2,3). Implementation: a ~15-line augmentation hook in `src/navigation/imitation/bc_trainer/bc_trainer.py` minibatch sampling; no network-class change. Eval via `src/navigation/main.py evaluate src/navigation/configs/Go1NavigationForestEnvV5/pil_control/evaluation_config.py --checkpoint <ckpt> --output-dir <dir> --density-only` with det flags.
- Expected outcome: weighted composite moves up. The weighting (1.5/2.0/2.5 on δ=0.08/0.12/0.16) means dense-density gains dominate. Expect δ≥0.08 success +3–8pp each, in-distribution held, lifting composite from 78.72 → ~82–85 (Δ ≈ +3–6).
- Expected falsification: Hypothesis H (LIDAR beam-dropout+jitter augmentation reduces BC dense-density covariate-shift collapse) is FALSIFIED if the 1+2-seed mean weighted composite does not improve by ≥ +2pp over the 78.72 anchor (i.e. beyond the ~1.4pp determinism floor), at matched k=0/66D.
- Anchor reference: null (paradigm stream; scored against its own anchor `state/anchors/pil_control.json` = 78.72).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none — B0 reopen_candidate=false)
- Immutables self-check: pass — all 8 §5 immutables respected:
  1. Perception LIDAR only: augmentation perturbs/drops existing LIDAR beams (obs[2:66]) only; no depth/camera/RGB feature added — OK.
  2. Locomotion frozen: BC trains the navigation policy only; the joint-controller checkpoint is read-only and never referenced for gradients — OK.
  3. Environment fundamentals fixed: physics, 30×30 m room, obstacle-generation logic unchanged; augmentation perturbs the recorded sensor reading post-generation, dataset stays v5_clean at δ=0.04 — OK.
  4. Evaluation pipeline fixed: same six-density sweep + fixed composite weights via pil_control/evaluation_config.py; augmentation is OFF at eval; only target density varies — OK.
  5. Training-data scale fixed: same ~10k-scale v5_clean trajectories sliced to k=0; augmentation adds NO new demos and is not a 10× scale-up — it perturbs existing samples on the fly — OK.
  6. Core MLP (512,256,128) immutable: unchanged; augmentation is data-side; the LIDAR-attention aux head is carried unchanged from B0, no new module — OK.
  7. Env = Go1NavigationForestEnvV5: unchanged from B0 — OK.
  8. No curriculum: augmentation magnitudes (p=0.15, σ=0.025) are FIXED for the whole run with no schedule; training-time obstacle density stays δ=0.04 throughout (no density ramp); this is an input-noise regularizer, explicitly the permitted kind, not a curriculum — OK.
