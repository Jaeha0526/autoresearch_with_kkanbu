# Iteration 1 — Stream `d10`, Batch 2

## Design context considered
- **Unknowns (summary §6):** champion δ0.16 residual is collision-dominated with 0% timeouts; the commit law is proven brakeless (d10-B1 Turn 3). Need a term that installs deceleration (probe ratios <1) and cuts δ0.16 collisions/variance without inducing timeouts.
- **§12.7 / §5 tuning-by-negation:** "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair." AND §5 "What CAN be changed → Reward structure (RL only) — shaping terms."
- **§5 immutables** (all 8) held in view — see self-check below.
- **Champion recipe (target, verbatim):** `worktrees/privileged_rl/B2-E1/.../privileged_rl/training_config.py` — asymmetric actor-critic, `goal_progress=100`, `collision=-10`, `boundary=-0.5`, `entropy_cost=0.0112`, `max_velocity=[1.5,0.8,1.2]`, restore=None, `num_timesteps=5e8`, core MLP (512,256,128) for both policy and value.
- **Env grounding:** `_cost_boundary` (line 377) is POSITION-ONLY (clipped `1/min_dist` in `[d_coll, d_safe]`, speed-independent). The env already computes `global_min_clearance` (line 278) and uses a **potential-based** progress idiom elsewhere — `_reward_waypoint_progress`/`goal_progress` store `previous_distance_*` in `info` and return `prev − current` (lines 416-421, and V3 lines 433-434, 500-517). This is the exact idiom I mirror.
- **Anchor (ADR 0009/0012, later-batch tuning):** champion card_id = `privileged_rl-B2` (composite 88.80, CI-lower 87.22). Verified `complete`.
- **Braking probe metric direction (tool docstring lines 15-23):** brake ratio <1 AND pre-event decel ratio <1 ⇒ braking present; `>=1` ⇒ brakeless. (Websearch summary had this inverted; I use the tool's definition.)

## Proposal reasoning
**Why this category (tuning / potential-based velocity-coupled clearance-braking reward TERM):** d10-B1 *proved* the mechanism behind the champion's δ0.16 collision ceiling — a brakeless, density-blind commit law at ~1.5 m/s — and *proved* that exploration-only levers (entropy, obs-noise) cannot install deceleration, they only redistribute variance. The one lever that directly attacks the proven mechanism, and is disjoint from d11 (coefficient/speed-cap) and privileged_rl-B2 (goal_progress), is a NEW velocity-coupled clearance/braking term. This is d10's explicitly-assigned lever.

**Why POTENTIAL-BASED (the load-bearing design choice):** the §12.7 negation forbids "new losses / new paradigms." A PBRS shaping term `F = γΦ(s′) − Φ(s)` is provably policy-invariant (Ng 1999; arXiv 2502.01307) — it introduces **no new optimum and no new objective**; it only reshapes the reward landscape to speed/stabilize convergence to the *same* optimum the champion already optimizes. That makes it a shaping/optimization knob (tuning), NOT a new loss or paradigm — the cleanest possible §12.7 reading, and exactly why the websearch prescribed PBRS. It also guarantees the term will not distort the champion's `goal_progress×2` objective. §5 "What CAN be changed" lists "Reward structure (RL only) — shaping terms" as explicitly permitted for RL.

**Why velocity-coupled falls out for free:** define a clearance potential `Φ(c)` (c = signed min-surface clearance). The per-step PBRS reward `γΦ(c′) − Φ(c)` depends on the *change* in clearance ≈ `Φ′(c)·(−closing_speed·dt)`. So near contact (Φ′ large, exponential) while closing fast → large negative reward = a braking primitive; retreating → positive. This is velocity-coupled by construction, and structurally distinct from the position-only `boundary` term.

**Concrete potential (PSS-Social template, gated):** normalized to `[−1, 0]`, exponential near-contact, zero in free space:
- `Φ(c) = 0` for `c ≥ b` (free space, `b = boundary_safety_margin = 0.5 m`) — no free-space speed tax.
- `Φ(c) = −(exp((b−c)/τ) − 1) / (exp(b/τ) − 1)` for `0 ≤ c < b`, with `τ = 0.25` (intimate-zone curvature). `Φ = −1` at contact (`c=0`), `Φ = 0` at the band edge (continuous). Optionally clamp `c ≥ 0`.
- Implementation mirrors the existing goal_progress idiom: store `previous_min_clearance` in `info` at reset and update each step (like `previous_distance_to_waypoint`); add method `_reward_clearance_braking` returning `discounting·Φ(c_current) − Φ(c_prev)`; register key `clearance_braking` in `_get_reward` and `reward_config.scales`. Reuses `global_min_clearance` geometry already computed — NO data regen.

**Sizing (modest, gated):** set `reward_config.scales.clearance_braking = 2.0`. With the normalized potential, per-step raw `ΔΦ` near contact at full ~1.5 m/s (0.03 m/step) ≈ 0.14, so ×2.0 ≈ **0.3/step near contact** — comparable to the `boundary` term's per-step magnitude (≤0.5) and far below `goal_progress` (~3/step) and one-shot `collision −10`. The term is nonzero only inside the `d_safe` band, so it does not tax free-space speed. Builder smoke-test check: log the per-step `clearance_braking` contribution and confirm it is O(0.1–0.4) near contact, not dominating goal_progress — this directly guards against the arXiv 2505.18858 task-collapse mode. Weight `2.0` is the single quantity to sanity-check; the normalization makes it defensible.

**Entropy decision (explicit, per websearch item 3):** **KEEP `entropy_cost = 0.0112`** (champion's value), unchanged. Rationale: (a) the champion already runs a modest-to-generous entropy that supplies the mid-band breadth d10-B1 credited; (b) leaving it fixed makes the braking term the SOLE scientific change → clean attribution (the redundancy guard designates the braking term as the load-bearing novelty); (c) websearch explicitly warns against dropping to 0.001. A small bump (e.g. 0.015) was considered and rejected — it would confound the braking-term attribution and duplicate the already-falsified entropy lever from d10-B1.

**Alternatives weighed and rejected:**
- *Raw (non-potential) speed×proximity penalty (e.g. FETCH barrier-reward 2403.01410):* velocity-coupled but NOT optimality-preserving → risks distorting the champion objective and reads closer to a "new loss." Rejected in favor of PBRS.
- *TTC penalty term:* for static trees TTC ≈ clearance/closing-speed, which the PBRS clearance-difference already captures — PBRS additionally gives the optimality guarantee. Rejected as redundant + riskier.
- *Bump entropy only / add obs-noise:* falsified by d10-B1 + pure_rl-B1 (variance-bound at δ0.16). Rejected.
- *Raise collision coefficient / lower speed cap:* that is d11-B2's lever (redundancy guard). Rejected.

## Proposal
- **Category:** tuning within constraint — add a potential-based (PBRS), velocity-coupled clearance/braking reward TERM to the confirmed champion recipe.
- **Motivation:** the champion's δ0.16 residual is collision-dominated (0% timeouts) and d10-B1 *proved* the commit law is brakeless (pre-event decel ratio >1 in every seed). Entropy/obs-noise levers are proven variance-bound at δ0.16; the only mechanism-targeting §12.7-legal lever left is an explicit velocity-coupled braking term. PBRS makes it optimality-preserving, so it is a shaping/tuning knob, not a new loss/paradigm.
- **Concrete config:** verbatim champion `privileged_rl-B2` recipe (asymmetric actor-critic, `goal_progress=100`, `collision=-10`, `boundary=-0.5`, `entropy_cost=0.0112` KEPT, `max_velocity=[1.5,0.8,1.2]`, restore=None, `num_timesteps=5e8`, core MLP (512,256,128)) PLUS one new reward component `clearance_braking` = `discounting·Φ(c′) − Φ(c)`, `Φ` normalized `[−1,0]` exponential (`τ=0.25`) gated to `c<b=0.5 m`, `reward_config.scales.clearance_braking = 2.0`. Implemented by mirroring the existing potential-based `goal_progress` idiom (store `previous_min_clearance` in `info`). Env edit is confined to the d10 worktree (worktree isolation → no cross-stream contamination); the new scale key defaults such that other configs are unaffected. venv_rl (brax 0.13.0 + jax 0.8.1); eval pins L40S + absolute loco checkpoint + det flags. 1+2 seed staging (§4.4).
- **Expected outcome:** the braking term installs a decelerate-near-contact primitive → braking-probe brake ratio and pre-event decel ratio drop **below 1** at δ0.16, cutting the collision-dominated δ0.16 losses and their cross-seed variance. δ0.16 success rises from 77.33% toward **~82–86%**; in-distribution cells (δ≤0.04) hold ≥95%; timeouts stay ~0. 3-seed weighted composite rises from 88.80 to **~90–92**, with **CI-lower clearing the champion CI-lower 87.22** (the improvement bar).
- **Expected falsification:** The hypothesis that a potential-based velocity-coupled clearance/braking reward term installs a decelerate-near-contact primitive that improves the champion's δ0.16 OOD survival is FALSIFIED if, across ≥3 det-flag seeds, the weighted composite does not exceed the champion CI-lower (87.22), OR the braking probe shows pre-event decel ratio ≥1 at δ0.16 (no deceleration installed), OR the δ0.16 timeout rate rises materially above ~0 (over-caution regression trading collisions for timeouts).
- **Anchor reference:** `"privileged_rl-B2"` (later-batch tuning re-targets the current confirmed champion card, ADR 0009/0012; composite 88.80, CI-lower 87.22).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Immutables self-check: pass — see below

## §4.5 Immutables self-check (positive evidence, all 8)
1. **Perception LIDAR only:** the LIDAR-only 75D actor observation is unchanged; the braking term is computed from ground-truth `global_min_clearance` in the REWARD (same privileged geometry the existing `boundary`/`collision` costs and the +16D critic already use) — the actor still sees LIDAR only — OK.
2. **Locomotion frozen:** no change to the frozen loco checkpoint (`000100270080`); no gradients into it — OK.
3. **Environment fundamentals fixed:** physics, 30×30 m room, and obstacle-generation logic are untouched; only a reward *shaping* term is added (§5 explicitly permits "Reward structure (RL only) — shaping terms"); same env class, no new variant — OK.
4. **Evaluation pipeline fixed:** identical six-density sweep, fixed composite weighting, det flags, and per-stream eval config; nothing in eval changes — OK.
5. **Training-data scale fixed:** RL stream, no demo dataset; the term reuses existing runtime geometry — NO data regen, no 10× scale-up — OK.
6. **Core MLP (512,256,128) immutable:** `network_factory` policy/value hidden sizes stay `(512,256,128)`; a reward-term addition is not an architectural change — OK.
7. **Env = Go1NavigationForestEnvV5:** unchanged; not V3, not a new variant — OK.
8. **No curriculum:** training δ stays fixed at 0.04; the clearance potential is a fixed function of state and the term's weight (2.0) and entropy (0.0112) are constant across all training steps (NOT ramped/scheduled); the term's runtime activation depends on state clearance, not on training step — this is state-dependent shaping, not a time-varying training distribution — OK.
