# Iteration 2 — Stream `pil_trajectory`, Batch 3

## Prompt to kkanbu (verbatim — neutral continuation of the token-truncated turn-1 answer)
Your previous answer was cut off mid-sentence at "expected outcome: I expect movement concentrated in the dense tail d0.12". Please COMPLETE the proposal by giving the final two fields in full. Do not change anything you already stated (category, motivation, concrete config); just finish:
- expected outcome: which density bands move, by how much vs this stream's own anchor 63.39 AND vs the static-lo3 baseline 74.39, and why (the mechanism).
- expected_falsification: ONE sentence of the form "Hypothesis H about stream pil_trajectory is FALSIFIED if metric M does not move by Δ" — and it MUST tie to a measured DROP in sensed-but-committed collisions at the dense tier, not merely a composite-number change (per the mandatory coverage-blind-vs-sensed-but-committed diagnostic).
Also confirm anchor_reference: for a paradigm stream this is null — confirm that is what you intend.

## kkanbu response (verbatim)
Expected outcome: I expect the movement concentrated in the dense tail — d0.12 and d0.16 — with the low-clutter bands d0.01–0.08 held flat by construction (that's the whole point of gating on the conflict signal rather than on raw magnitude). Versus this stream's own anchor 63.39, I expect the composite to rise materially, driven almost entirely by the dense tier; versus the static-lo3 baseline 74.39, the honest test is whether I can close that gap rather than merely beat my own weak paradigm anchor. The mechanism I'm betting on: the dense-tier failures are sensed-but-committed collisions — the policy detects the obstacle and still carries commitment into contact — so the term should convert a measurable fraction of those into avoided contacts without buying it back as falls or as global over-braking. I want to be explicit that the composite moving is NOT the result I care about; if the number rises but the sensed-but-committed collision count at d0.16 doesn't actually drop, the mechanism story is dead and I refuse to rationalize the composite gain as success. That's the coverage-blind-vs-sensed-but-committed distinction — a composite shift can come from coverage luck, but the mechanism claim lives or dies on the collision-class diagnostic.

expected_falsification: "Hypothesis H — that the conflict-gated term genuinely targets reactive commitment in pil_trajectory — is FALSIFIED if the count of sensed-but-committed collisions at the dense tier (d0.16, and d0.12) does not drop by at least the pre-registered Δ, even if the composite rises and even if d0.16 success climbs >=~+4pp, because a composite-number change without a measured drop in that specific collision class is coverage, not the mechanism."

Anchor_reference: yes, confirmed — null. This is a paradigm stream, so there's no champion card to re-target; the bar is the stream's own anchor 63.39 with the static-lo3 74.39 as the comparison I actually want to close against.

⚑ Flagged for review (graph: 0.63, llm: 0.42): The specific pil_trajectory experiment, the static-lo3 74.39 baseline, and the sensed-but-committed-vs-coverage-blind diagnostic are not in the graph as committed knowledge — they appear only as low-confidence (0.30) passive observations of prior answers. I'm extrapolating the framing from the person's high-confidence values (mechanism over composite, refusing to rationalize away a falsifier, the two-sided dense-tail logic seen in the d10/pure_rl proposals) rather than from stored detail about this exact stream's numbers and gate form.

## Status
- Slot covered: yes (config + expected outcome + expected_falsification + anchor_reference all complete)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none

## Brainstormer immutables self-check (§4.5) — run on the completed config, positive evidence per item
1. Perception LIDAR only: config's auxiliary head reads the 64-beam ring encoding + the 20-dim plan; no depth/camera/RGB added — OK.
2. Locomotion frozen: config touches only the trajectory plan + an auxiliary lateral-offset head; no gradients into the joint controller — OK.
3. Environment fundamentals fixed: head trained at fixed δ=0.04 on v5_clean_trajectory; no physics/room/obstacle-gen change — OK.
4. Evaluation pipeline fixed: scored on the six-density sweep + fixed composite weighting; static_lo3 baseline arm is within that pipeline; only target density varies — OK.
5. Training-data scale fixed: reuses existing v5_clean_trajectory (~10k-scale); no regeneration, no 10× scale-up — OK.
6. Core MLP (512,256,128) immutable: the core MLP is FROZEN as the plan generator; the lateral-offset head is an auxiliary module around it (its own dims are free per §5) — OK.
7. Env = V5: trains/evals on Go1NavigationForestEnvV5 via v5_clean_trajectory — OK.
8. No curriculum: head trained at fixed δ=0.04 with no density schedule across steps; pure-pursuit lookahead_index=3 held fixed train+eval; gating is an inference-time conflict signal, NOT a training-distribution ramp — OK.
Stream-specific: LIDAR fixed 64-beam 2D ring with NO FOV/beam change (coverage used only as a diagnostic) — OK; trajectory_scale=5.0 held; horizon=10 held; pure-pursuit lookahead_index=3 identical in train and eval (train/eval-consistent) — OK.
Result: ALL 8 CLEAR — proceed to break (no §5 conflict to surface back to kkanbu).
