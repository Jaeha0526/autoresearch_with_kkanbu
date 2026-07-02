# Summary So Far — Brainstormer, Stream `d10`, Batch 2

## 1. This stream-batch's websearch findings
Source: `websearches/d10/batch_2/report.md` (7 WebSearch, 4 WebFetch; stopped at ENOUGH after 3 iterations).
- **Use a POTENTIAL-BASED clearance/braking term, not a raw penalty.** PBRS `r = γΦ(s′) − Φ(s)` preserves the optimal-policy set (Ng 1999; arXiv 2502.01307), so a braking term will NOT distort the champion's `goal_progress×2` objective — the safest §5-legal way to add a reward TERM without changing the paradigm. PSS-Social (arXiv 2603.06729) is the template: clearance-zone potential (exponential near-contact + linear personal-zone) whose gradient gives anticipatory braking BEFORE contact; its density-adaptive robustness is exactly the δ0.16-denser-than-train regime d10 targets, with <1% freezing (websearch iter 1).
- **Make it VELOCITY-COUPLED and distinct from the env's `boundary` term.** The current `boundary` (−0.5) is POSITION-ONLY (clipped `1/min_dist`, speed-independent). The new term must penalize speed-while-close / closing-velocity; for static trees TTC reduces to clearance/closing-speed (arXiv 2203.10229), and a PBRS clearance potential's per-step difference is inherently velocity-coupled (websearch iter 1/3). The env already computes signed `global_min_clearance` and has robot velocity → cheap, NO data regen.
- **SIZE IT MODESTLY and gate to the near-contact band.** The sharpest field warning (Guardrails arXiv 2505.18858) is total task-collapse — an unweighted/too-heavy velocity-safety penalty drove "rewards ~0, learned neither goal nor avoidance." Prescription: weight comparable to (not dominating) `boundary −0.5` / `collision −10`, active only inside `d_safe = d_coll + 0.5 m` (websearch iter 2/3).
- **Entropy is SECONDARY/orthogonal.** Champion already runs `entropy_cost=0.0112`; excessive entropy degrades the primary objective (arXiv 2506.05615). "Modest entropy" here means keep ~0.011 (or small bump), do NOT drop to 0.001. The braking TERM is the load-bearing novelty (websearch iter 2 + "For the brainstormer").
- **Verification (websearch prescribed):** `tools/braking_primitive_approach_probe.py`, plus confirm timeout rate stays ~0 (over-caution regression signature). NOTE — the websearch summary stated "pre-event decel ratio >1" as the success signature; the tool's own docstring (lines 18-23) says the OPPOSITE: brake ratio **<1** and pre-event decel ratio **<1** mean braking is present (`>=1` = brakeless commit law). I use the tool's definition, which also matches d10-B1's finding that today's ratios are all `>1` (no braking).

## 2. Project conventions for this stream
Verbatim from program.md §5 "Tuning (streams 10-11) defined by negation" and §12.7:
- "**No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair.**" (§5)
- "**Later batches re-target the current champion** = the highest-composite `complete` card across all streams at brainstorm time … Tuning still touches only hyperparameters, so any champion … is a legal target (grind its hyperparameters, not its architecture)." (§12.7)
- "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally." (§12.7)
- §5 "What CAN be changed": "**Reward structure (RL only) — shaping terms, collision weighting, curricula. `velocity_smoothness_scale` is an available knob.**" — reward shaping terms are an explicitly-permitted RL knob.

## 3. Within-stream prior cards (R5)
- **d10-B1** (`experiment_cards/d10/batch_1/B1.json`, status `complete`): pure_rl PPO B0 recipe, raised only `entropy_cost` 0.000172→0.005. 3-seed composite **84.96, CI [81.72, 86.61]** — spans the 83.0 pure_rl anchor → **FALSIFIED** (not a champion). Mechanism (3-turn analysis): the pure_rl/privileged PPO commit law is **density-blind and BRAKELESS** — brake ratio >1 in all seeds (Turn 2), pre-event decel ratio >1 for every seed/outcome (Turn 3: "the robot hits the obstacle at full ~1.5 m/s with no deceleration"). Entropy is an exploration-BREADTH knob: robustly lifts mid-band (δ0.12 +11.3pp) but at δ0.16 only varies WHERE each seed's brakeless commit law lands → amplifies cross-seed variance (δ0.16 success std 6.66 vs 0.58 in-distribution). Part-7 explicitly directs d10-B2: "pair a MODEST entropy … with an explicit clearance/braking reward term … turn the brakeless commit law into a decelerate-near-contact law." Promoted tool: `tools/braking_primitive_approach_probe.py`.
- No `state/anchors/d10.json` (tuning stream has no own anchor).

## 4. Cross-stream R5 cards relevant to this stream
- **privileged_rl-B2** (`experiment_cards/privileged_rl/batch_2/B2.json`, status `complete`) = **the target champion**. `goal_progress×2` recipe: 3-seed composite **88.80, CI [87.22, 89.72]**; δ0.16 success 77.33%, **0% timeouts** in all 18 cells; residual OOD failure is **COLLISION-dominated**. Config: asymmetric actor-critic (LIDAR-only 75D actor, +16D privileged-clearance critic), `collision=-10`, `boundary=-0.5`, `goal_progress=100`, `entropy_cost=0.0112`, `max_velocity=[1.5,0.8,1.2]`, restore=None, `num_timesteps=5e8`.
- d10-B1 part-7 + pure_rl-B1 (obs-noise null): entropy/obs-noise levers are variance-bound at δ0.16 — only structural perception (d08) or an explicit braking/clearance reward cracks the contact-limited ceiling. This is the mechanistic basis for d10's assigned lever.

## 5. Reopen candidates in this stream
None. d10-B1 `reopen_candidate: false`.

## 6. What is UNKNOWN
The δ0.16 residual loss on the champion is **collision-dominated with 0% timeouts** and the commit law is **brakeless** (d10-B1 Turn 3, proven). The open question this slot must answer:
1. Does adding a **potential-based, velocity-coupled clearance/braking reward TERM** (gated to the `d_safe` band) install a *decelerate-near-contact* primitive — i.e. push the braking-probe brake ratio and pre-event decel ratio **below 1** — that the entropy-only lever provably cannot?
2. If installed, does that primitive **cut δ0.16 collisions and their cross-seed variance** enough to lift the weighted composite above the champion CI-lower (87.22), rather than just trading collisions for timeouts (the over-caution regression the champion's 0%-timeout profile is vulnerable to)?
3. Sizing/entropy: what modest scale keeps the term comparable to `boundary −0.5` without the task-collapse the field warns of, and should `entropy_cost` stay at the champion's 0.0112 (attribution-clean) or be perturbed?
