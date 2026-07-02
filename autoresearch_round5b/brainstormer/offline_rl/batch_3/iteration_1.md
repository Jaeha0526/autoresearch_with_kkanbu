# Iteration 1 — Stream `offline_rl`, Batch 3

## Design context considered
- **summary_so_far S6 unknowns**: (1) PRIMARY — does a critic-side value-bounding fix stop
  the bootstrap divergence (q_mean bounded, no thrash, `best_step > 0`)? (2) SECONDARY,
  conditional — once converged, does k=1 beat 62.98 at the OOD tail? (3) attribution of any
  residual ceiling (coverage gap vs memorylessness).
- **B2 mechanism verdict (decisive)**: the failure is a CRITIC/VALUE bootstrap divergence
  (q_mean->254, |q|max 441, 4 sign-flips, val_q_loss 1074), UNIVERSAL across all B1 seeds +
  B2. Both prior batches mis-targeted the most-protected ACTOR; the critic has NO grad-clip,
  NO dropout, NO (effective) normalization and is the net that diverges. k=1 was never fairly
  tested.
- **Websearch ranking**: PRIMARY = critic-feature value-bounding normalization (OFN, Hussing
  2024, "fully mitigates" diverging Q; SEEM LayerNorm-on-critic same family). CHEAPEST co-lever
  = critic gradient clipping (policy clips at 1.0; critic clips at nothing). DEMOTE = slower
  Polyak, lower expectile, CQL alpha. Nuance: do NOT just "re-add LayerNorm" — placement/kind
  matters; prefer OFN; verify placement.
- **Code reality (verified this batch)**: `iql_trainer.py:239-244` Q/V optimizers are bare
  `optax.adamw` (no clip); `critic_networks.py` attention critic (`LIDARAttentionQNetwork`,
  used because `use_attention=True`) applies NO normalization in its fusion MLP at all.
  B0 recipe critic == B1/B2 critic ([256,256,256]+attention) -> the instability was latent in
  B0; B0 survived only via a narrow actor catching a checkpoint (IQL actor sees `Q-V`, bounded
  under lockstep inflation).
- **Immutables (S5)**: core POLICY MLP (512,256,128) immutable; auxiliary modules / critic are
  free; offline RL (IQL) allowed; LR/schedule/clip are permitted hyperparameters; no curriculum;
  same V5 env; reuse sliced demos (no re-collection); fixed six-density eval.
- **Anchor**: own-stream 62.98 [60.44, 65.94], non-provisional, 3-seed.

## Proposal reasoning
**Category.** Value-side critic-stabilization fix (single headline variable = "fix the critic"),
then a fair re-test of the already-staged k=1 anti-freeze lever. This is the exact B2 part-7
directive and the websearch's #1-ranked remedy.

**Why OFN as the primary lever (not LayerNorm, not LR-drop, not CQL).**
- Mechanism-fit: B2's signature is INSTABILITY (sign-flips, TD-loss>1000), i.e. SEEM
  self-excitation / DR3 feature co-adaptation — a positive-feedback runaway in the critic's
  own bootstrap. OFN projects the critic ENCODER output to the unit sphere (`x/||x||`), which
  **bounds the value by construction** (|Q| <= ||w_out||) and removes the feature-norm growth
  that drives the runaway. Hussing 2024 reports it "fully mitigates" diverging Q where WD +
  dropout only "somewhat" help. This is the strongest mechanism-matched remedy.
- The cheaper alternatives are dominated: vanilla LayerNorm "doesn't bound parameter-norm
  growth" (Lyle 2024) and — crucially — the attention critic code path applies NO LayerNorm
  anyway, so "re-add LayerNorm" is both weak and not the current state. Lower critic LR /
  slower Polyak only slow the runaway (field link "not strong"); CQL alpha fights optimism,
  not instability, so it is a mechanism-mismatch for the sign-flip/thrash signature.
- Placement is unambiguous and clean: insert one unit-sphere normalization on the fusion
  output of `LIDARAttentionQNetwork` (both Q heads) and `LIDARAttentionValueNetwork`, right
  before the final `Dense(1)`. This is the critic/value network — a SEPARATE component from
  the policy actor core.

**Why critic gradient clipping as a co-lever (same headline change, not a 2nd hypothesis).**
- It is the cheapest, most obviously-warranted change: the policy optimizer already chains
  `clip_by_global_norm(1.0)`; the critic optimizers (`iql_trainer.py:239-244`, and the
  schedule-rebuild path L286-294) have none. Bounding the Q-gradient directly caps the
  val_q_loss spikes (1074->) that B2 measured.
- It is mechanistically the SAME intervention class as OFN — "bound the critic so its bootstrap
  cannot run away." OFN bounds the value's scale; grad-clip bounds the value's update step.
  Treating them as one "stabilize the critic" package keeps a single headline variable while
  de-risking the PRIMARY convergence gate (the whole point of the batch). It does not touch
  the actor or the policy core, so the convergence-gate attribution ("the critic fix worked")
  is clean even though it is two aligned sub-changes.

**Actor: REVERT B2's actor stabilizers back to the B0/anchor recipe.** B2 proved the actor
stabilizers (dropout 0.1, actor wd, actor LR 1e-4) were counterproductive — they slowed the
actor's BC fit, removed B1-s1's lucky early-convergence checkpoint window (`best_step=0`), and
added a fall mode. Once the critic is stable, the actor's AWR target (`exp(temp*(Q-V))`) is
stable and the actor needs no extra regularization. Reverting to actor LR 3e-4 / no dropout /
no actor wd brings the actor to the **anchor's own recipe** (modulo the two mandated/standing
deltas: the (512,256,128) core port and k=1). This is a reversion-to-baseline, NOT a new
hypothesis — it makes the SECONDARY composite a clean k=1-vs-anchor test rather than carrying
forward discredited knobs. Headline variable remains the critic fix.

**Keep fixed (= B0/anchor, the clean k=1 fair-test config):** IQL; expectile 0.7 (anchor value,
already reverted in B2 — closes B1's tau confound); temperature 3.0; lr 3e-4 cosine /1000
warmup/min_lr 0.01; batch 256; discount 0.99; target_update_rate 0.005; awr_clip 0-5/max 20;
critic_wd 1e-4; critic/value `[256,256,256]`+attention; reward path_following (proximity 5.0,
waypoint 0, velocity_dt 0.5); train delta=0.04. k=1 via the 69D f21 slice (reuse B2's verified
`astar_traj_frac_f21_h1.hdf5`, the non-contiguous `concat(obs[:,:66], obs[:,72:75])`).

**Gate protocol.** Re-gate convergence with `tools/iql_critic_bootstrap_divergence_probe.py`
on seed_1 BEFORE reading any composite. PRIMARY gate = critic converges (q_mean bounded, no
post-warmup sign-flips, `best_step > 0` / beat_init=True). Only if it passes do we trust the
composite and launch seeds 2,3 (per the 1+2 protocol + cratered threshold).

**Alternatives weighed and rejected:** (a) critic LR-drop 3e-4->1e-4 — weaker, only slows the
runaway, field link "not strong"; rejected as primary. (b) CQL alpha — mechanism-mismatch
(optimism vs instability). (c) slower Polyak — uncertain, demoted. (d) narrow the critic to
[256,256] — B0 already ran [256,256,256], so width is not the differentiator; rejected. (e)
OFN-alone without grad-clip — cleaner attribution but riskier for the convergence gate, which
is the batch's whole purpose; the co-lever de-risks it and is mechanistically aligned.

## Proposal
- **Category:** offline_rl / critic-side value-bounding stabilization (OFN + critic grad-clip)
  to fix the IQL bootstrap divergence, then a fair re-test of k=1 anti-freeze.
- **Motivation:** B2's 3-turn analysis pinned the universal failure to a CRITIC/VALUE bootstrap
  divergence (sign-flips, val_q_loss 1074); both prior batches mis-regularized the actor and
  never fixed the critic, so k=1 was never fairly tested. The websearch's #1-ranked, highest
  mechanism-fit remedy is a critic-feature value-bounding normalization (OFN), with critic
  gradient clipping as the cheap, aligned co-lever (the policy clips at 1.0; the critic clips
  at nothing). Fix the critic, gate convergence, then finally read k=1 vs 62.98.
- **Concrete config:** Mutate the B0 recipe. (i) **Critic fix [HEADLINE]** — add OFN (unit-sphere
  normalization `x/(||x||+eps)`) to the fusion output of `LIDARAttentionQNetwork` (both Q heads)
  and `LIDARAttentionValueNetwork`, immediately before the final `Dense(1)`; AND add
  `optax.clip_by_global_norm(1.0)` to the Q and V optimizers in `iql_trainer.py` (lines 239-244
  and the schedule-rebuild path 286-294), matching the policy optimizer's existing clip. (ii)
  **Actor reverted to anchor baseline** — drop B2's dropout/actor-wd/actor-LR-drop; actor LR
  3e-4, no dropout. (iii) **Standing deltas held** — (512,256,128) actor core (mandated port,
  `use_attention=True` aux); k=1 via the verified 69D f21 slice. (iv) **All else = B0/anchor:**
  IQL, expectile 0.7, temp 3.0, lr 3e-4 cosine, batch 256, discount 0.99, target_update 0.005,
  critic_wd 1e-4, critic/value [256,256,256]+attention, reward path_following, train delta=0.04.
  Eval: `main.py evaluate`, offline_rl/evaluation_config.py (iql_mode), six-density sweep, k
  auto-derived from the 69D ckpt. 1+2 seed staging. Gate seed_1 with
  `tools/iql_critic_bootstrap_divergence_probe.py` before any composite read.
- **Expected outcome:** PRIMARY — the critic CONVERGES: q_mean stays bounded (no runaway past
  ~physical scale, no post-warmup sign-flips), val_q_loss stays bounded (no >1000 spike), and
  the actor saves a real `best` checkpoint (`best_step > 0`, beat_init=True), versus B1/B2's
  universal divergence. SECONDARY (conditional on convergence) — with a stable advantage signal,
  k=1's temporal cue reduces the open-space freeze/yaw-flip at the up-weighted OOD tail
  (0.08/0.12/0.16); target 3-seed composite > anchor CI upper 65.94 (Delta ~ +3..+6 vs 62.98),
  ID densities (0.01-0.04) hold at/above anchor.
- **Expected falsification:** Hypothesis "a critic-side value-bounding fix (OFN + critic
  gradient clipping) stops the IQL bootstrap divergence and lets k=1 beat the offline_rl anchor"
  is FALSIFIED in two stages: (PRIMARY GATE) it is falsified as a convergence remedy if seed_1's
  critic still diverges per `iql_critic_bootstrap_divergence_probe.py` (q_mean unbounded / >=1
  post-warmup sign-flip / val_q_loss spike / `best_step == 0`); (SECONDARY, only if the critic
  converges) the k=1 anti-freeze claim is FALSIFIED if the 3-seed mean composite does not exceed
  the anchor CI upper 65.94 — in which case the converged-but-flat result attributes the OOD
  ceiling to the expert-data coverage gap (route next batch to slice-only augmentation), not to
  memorylessness.
- **Anchor reference:** null (paradigm stream — compared to its own-stream anchor 62.98).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none flagged; k=1 carried forward in-batch, not a reopen)
- Immutables self-check: pass — see below

## S5 immutables self-check (positive evidence, all 8)
1. **Perception LIDAR only** — obs is the 69D f21 k=1 slice (66 base+LIDAR + 3 last-action);
   OFN and grad-clip touch only the critic; no camera/depth feature is added — OK.
2. **Locomotion frozen** — the frozen joint-controller checkpoint is unchanged and read-only;
   no gradients enter it; absolute path unchanged — OK.
3. **Environment fundamentals fixed** — train delta=0.04, Go1NavigationForestEnvV5, 30x30 room,
   same obstacle-generation logic; nothing in the proposal alters physics/room/obstacles — OK.
4. **Evaluation pipeline fixed** — `main.py evaluate` with offline_rl/evaluation_config.py
   (iql_mode), the same six-density sweep and fixed composite weights; only target density
   varies; k auto-derived from the 69D ckpt — OK.
5. **Training-data scale fixed** — reuse the existing ~10k-scale f21 demos sliced to 69D
   (`astar_traj_frac_f21_h1.hdf5`); no re-collection, no 10x scale-up — OK.
6. **Core MLP (512,256,128) immutable** — the policy actor keeps fusion core (512,256,128); the
   ONLY architectural change (OFN) is inserted into the CRITIC/VALUE networks
   (`LIDARAttentionQNetwork` / `LIDARAttentionValueNetwork`), which S5 explicitly classes as
   "auxiliary modules around the core MLP [that] are free", and the critic grad-clip is an
   optimizer (hyperparameter) change. The B0 anchor itself ran a critic ([256,256,256]+attn)
   distinct from its actor ([256,256]) — the critic is an established separate, tunable
   component. Policy core bytes untouched — OK.
7. **Env Go1NavigationForestEnvV5** — unchanged; not V3, not a new variant — OK.
8. **No curriculum** — training-time density is fixed at delta=0.04 throughout; the only
   schedules are LR cosine (optimization-side, permitted) and the existing target-network
   Polyak; OFN/grad-clip are static, not stepped. No density/reward/goal ramp — OK.

All 8 clear -> finalize. Immutables self-check: PASS.
