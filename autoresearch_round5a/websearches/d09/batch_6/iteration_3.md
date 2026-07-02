# Iteration 3 — Stream `d09`, Batch 6

## ENOUGH (kkanbu closing statement)
(session d672f9e3-9ad6-49a7-a321-5d7149a4f869, learn=False, turn 3, verbatim; confidence 0.873, llm_confidence 0.86, not flagged)

"ENOUGH. Both gaps I flagged are closed well enough to design against, and the shape of the slot is now clear to me. The copycat paper (2010.14876) is the near-exact precedent I wanted — it confirms the previous-action channel is a nuisance correlate that distribution shift amplifies, which is precisely why our OFF run gets the lowest val-loss and the worst closed-loop behavior. That's the mechanism, and I care about the mechanism, not just the score. So I want the three decoupling arms lined up as a controlled comparison: stop-gradient (the plain no-new-loss move), bottleneck, and adversarial removal — each severing the same channel by a different route, so surviving generalization has to come from a genuinely learned invariant rather than from the method smuggling in coverage. I'd keep 2507.22380's causal-structural loss out of the core ablation since it likely violates our no-new-loss/arch constraint; it's a fine outer comparison but it muddies the control. And I'm glad the jacobian distance-invariance selection protocol has no direct precedent — that's ours, and it's exactly the right selection criterion because it operationalizes my real test: does competence hold as the world gets denser or sparser than trained. History-dropout as the cheapest channel-severing baseline anchors the low end. That's the field context I need — propose the slot."

## No searches run after the ENOUGH token.

## Loop closed
Iteration loop closed at turn 3 of 5 (cap NOT hit). All 3 kkanbu turns used session d672f9e3-9ad6-49a7-a321-5d7149a4f869, learn=False. Proceeding to report.md.
