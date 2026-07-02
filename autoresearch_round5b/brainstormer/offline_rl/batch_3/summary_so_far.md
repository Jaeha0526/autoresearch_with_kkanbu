# Summary So Far — Brainstormer, Stream `offline_rl`, Batch 3

## 1. This stream-batch's websearch findings
(`autoresearch_round5b/websearches/offline_rl/batch_3/report.md`)
- B2's diagnosed failure — a **critic/value TD-bootstrap divergence** (q/v inflate in
  lockstep, sign-flips, val_q_loss > 1000) — is a **named field phenomenon**: SEEM's
  "self-excitation" (NeurIPS'23, largest NTK eigenvalue turns positive) and DR3's
  feature co-adaptation (ICLR'22). The fault and the fix are both **value-side**,
  confirming the B2 part-7 redirect off the actor.
- **Primary ranked lever (highest mechanism-fit, cheap): a critic-feature VALUE-BOUNDING
  normalization, not just any LayerNorm.** Hussing 2024's **Output Feature Normalization
  (OFN)** — unit-sphere projection of the critic encoder output, `f(x)=x/||x||` — is a
  one-line change that "fully mitigates" diverging Q; SEEM's LayerNorm-on-critic is the
  same family. [https://arxiv.org/html/2403.05996v3 ; https://arxiv.org/abs/2310.04411]
- **Critical nuance:** generic LayerNorm + WD is NOT enough — vanilla LayerNorm does not
  bound parameter-norm growth and its placement matters (pre-activation); WD "often harms"
  value RL (Lyle 2024). So prefer OFN / DR3-style feature normalization, and **verify
  current LayerNorm placement before touching it.** [https://arxiv.org/html/2407.01800v1]
- **Cheapest backup co-lever: critic gradient clipping.** The policy optimizer already has
  `clip_by_global_norm(1.0)`; the critic has none. BRAC+/Fisher-BRC: bounding the Q-gradient
  is necessary to stop "infinitely large overestimation." DEMOTE (secondary): slower Polyak
  (field link "not strong"), lower expectile (B2 already 0.8->0.7), CQL alpha (mechanism-fit
  is optimism, but B2's signature is instability).

## 2. Project conventions for this stream
Verbatim from program.md S5 / S12.3 (load-bearing for this batch):
- S5 (immutable): "**Network hidden sizes for the core policy MLP**: `(512, 256, 128)`.
  Non-negotiable. **Auxiliary modules around the core MLP may have their own
  dimensionalities — those are free.**"
- S5 (changeable): "**Network architecture around the core MLP** — attention branches,
  action-history encoders, density-conditioning heads. The core MLP hidden sizes
  (512, 256, 128) are immutable; auxiliary modules around it are free."
- S5: "**Training paradigm** (within stream's allowed scope) — ... offline RL (IQL / CQL /
  TD3+BC / AWR) ..." and "Hyperparameters — learning rate, batch size, schedule, warmup."
- S5: action-history length is "a per-stream knob for all 5 paradigm streams ... **R5
  default k=1**"; the k<=3 dataset is obtained by **slicing the canonical 75D bundle — no
  re-collection** (`obs[:66]` + last `3k` dims).
- S5: "**Training distribution is fixed throughout training (no curriculum learning)** ...
  Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy
  coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
- **offline_rl-B0 (anchor, `state/anchors/offline_rl.json`)**: composite **62.98**
  [CI 60.44, 65.94], 3-seed (1,7,42), **non-provisional**. Recipe (from B0.json `recipe`):
  IQL, actor `[256,256]`, **critic `[256,256,256]`, value `[256,256,256]`, `use_attention=True`,
  `use_layer_norm=True`**, lr 3e-4 cosine, expectile 0.7, temp 3.0, target_update 0.005,
  critic_wd 1e-4, `action_history_dim=0`, dataset `astar_traj_frac_f21.hdf5`. OOD tail is the
  ceiling: 0.08~67%, 0.12~45%, 0.16~35% (up-weighted 1.5/2.0/2.5).
- **offline_rl-B1 (FALSIFIED, 63.39)**: core port `[512,256,128]` + expectile 0.8. 3-seed mean
  +0.41 vs anchor. Mechanism: actor val-loss diverged on all 3 seeds; only seed_1 caught a
  transient step-10k checkpoint (68.11 outlier). Also surfaced an intrinsic expert-data
  OOD **freeze** (open-space, yaw sign-flips).
- **offline_rl-B2 (FAILED/uninformative, 61.28 single-seed)**: k=1 anti-freeze + ACTOR
  stabilization (dropout 0.1, actor wd 1e-4, actor LR->1e-4, tau->0.7). **3-turn mechanism
  analysis PINNED the root cause to a CRITIC/VALUE BOOTSTRAP DIVERGENCE**: q_mean->254,
  |q|max 441, 4 post-warmup sign-flips, val_q_loss spike 1074 — **universal across all B1
  seeds AND B2** (even B1's "converged" seed_1 critic blew to ~262). The critic (LR 3e-4
  unchanged, **NO grad-clip, NO dropout**) is the least-protected net and the one that
  diverges; both prior batches mis-targeted the most-protected ACTOR. **k=1 was never
  fairly tested** — both batches measured a diverged actor dragged by a diverged critic.
- **B2 part-7 directive (verbatim intent)**: "Apply a value-side stabilizer (NOT more actor
  regularization, which is saturated) and re-gate convergence with
  `iql_critic_bootstrap_divergence_probe.py` ... before reading any composite. ... keep the
  (512,256,128) ACTOR core and k=1 ... Test ONE value-side lever at a time."

### Code-level corrections found this batch (load-bearing)
- `src/navigation/training/offline_rl/trainers/iql_trainer.py:239-244`: Q and V optimizers are
  plain `optax.adamw(lr, wd)` with **NO gradient clip**; only `policy_optimizer` (L248-250)
  has `optax.chain(clip_by_global_norm(1.0), optax.adam)`. Confirms the asymmetry -> a clean
  insertion point for critic grad-clip.
- `src/navigation/networks/critic_networks.py`: with `use_attention=True` (B0/B1/B2 all),
  the critic is `LIDARAttentionQNetwork` (L123-179) / `LIDARAttentionValueNetwork`, whose
  fusion MLP (L175-179) takes **no `use_layer_norm` flag and applies no LayerNorm/normalization
  at all**. So B1/B2's attention critic had **zero** feature normalization — the websearch's
  "B2 already had LayerNorm yet diverged" premise is even stronger: it had none. OFN inserts
  one line before the final `q_out` / value `Dense(1)`.
- B0 recipe shows critic/value `[256,256,256]` + attention — **identical critic arch to
  B1/B2** (correcting B2's "B0 used a narrower [256,256]+attention critic" inference, which
  the analysis flagged as unverified). The critic instability was latent in B0 too; B0 scored
  62.98 only because its narrow `[256,256]` actor caught a usable checkpoint despite the
  diverging critic (IQL actor sees advantage `Q-V`, bounded under lockstep inflation).

## 4. Cross-stream R5 cards relevant to this stream
None whose part 7 directly attacks the offline_rl critic-divergence constraint. (The
freeze/oscillation OOD-tail ceiling is shared with other streams but is a downstream
question gated behind fixing the critic.)

## 5. Reopen candidates in this stream
None flagged (`reopen_candidate: false` on B1 and B2). The k=1 anti-freeze lever is not a
"reopen" — it is carried forward inside this batch because B1/B2 never gave it a fair test
(both measured diverged actors); B3 re-tests it once the critic is gated converged.

## 6. What is UNKNOWN
1. **(PRIMARY) Does a critic-side value-bounding fix actually stop the bootstrap divergence?**
   Specifically: does OFN (unit-sphere normalization of the attention-critic fusion output)
   + critic gradient clipping bound q_mean, kill the post-warmup sign-flips/thrash, and let
   the actor finally save a real `best` checkpoint (`best_step > 0`)? This is the convergence
   gate the whole batch turns on.
2. **(SECONDARY, conditional) Once the critic converges, does k=1 finally beat 62.98?** Both
   B1 and B2 were uninformative on k=1. With a stable advantage signal, does the k=1 temporal
   cue reduce the open-space freeze/yaw-flip at the up-weighted OOD tail (0.08/0.12/0.16)
   enough to clear the anchor CI upper 65.94?
3. **Attribution of the residual ceiling (B2's disentangling null):** if the critic converges
   but the composite only matches the anchor (~63), that attributes the ceiling to the
   **expert-data OOD coverage gap** (route next batch to slice-only augmentation), not to
   memorylessness — a clean, useful negative.
