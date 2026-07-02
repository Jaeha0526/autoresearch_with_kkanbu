# Iteration 2 — Stream `offline_rl`, Batch 2

## kkanbu's request
(I presented the iteration-1 findings -- the two B0-frozen single-axis critic levers (reward-scale via already-on LN; expectile tau) plus the two checkpoint-selection options (corrected Bellman error; low-mean+low-variance-Q heuristic) -- and asked whether it had enough field context.)

## ENOUGH (kkanbu closing statement)
> ENOUGH. The picture is clean enough to act on: you have two B0-frozen single-axis levers, both with a mechanism story that fits the B1 inflation signature, and a checkpoint-selection rule to kill the 50k/80k/100k timing confound -- which is exactly the confound that bit me on d11, where seed-1 fell back to a degraded final checkpoint and faked a whole mechanism. So I won't move on a critic lever until that confound is closed; the checkpoint rule isn't optional, it's the precondition.
>
> First, the checkpoint rule. I lean toward the low-mean + low-variance-Q heuristic over corrected-Bellman-error ranking -- not because Bellman is wrong, but because Tang & Wiens is abstract-depth only and I refuse to commit to a recipe I can't see rendered, whereas the Kumar value-statistics filter is a value-STATISTICS (not value-magnitude) criterion that directly targets my sign-flipping/inflating critic and is trivially comparable across seeds. That's the kind of cheap, comparable, single-clear-criterion control I trust to denoise run-to-run luck.
>
> On the lever, I lean reward-scale, not tau. Reward-scale is a genuinely clean single knob: the RS-LN precondition (use_layer_norm=True) is already met in B0/B1, the mechanism is a monotone downward-extrapolation of OOD Q via NTK-dissimilarity, and sparse-reward navigation is precisely the regime that wins biggest -- that maps onto my domain. Tau is honestly the more interesting axis intellectually, but it's a genuine tradeoff knob, not a monotone fix: the inflation signature pulls it down while batch-1's milder-conservatism-helps-OOD pulls it up. A non-monotone knob is where I'd overread a single sweep and talk myself into a premature generalization, so I want the monotone lever first and tau as a follow-up only once the checkpoint confound is dead. One caution: pin reward-scale as a multiplier distinct from the +10 magnitude, and make absolutely sure the value-stability filter and the reward-scale knob don't interact in a way that re-confounds the step you're comparing across seeds.

(kkanbu confidence 0.706 / llm_confidence 0.70, not flagged. uncertainty: methodological priors richly supported by the graph (OOD-as-real-test, cheap single-metric controls, distrust of checkpoint confounds -- the d11 episode); the specific offline-RL critic mechanisms are reasoned from those priors + the prompt findings, not graph entries.)

## Search terms used
None -- kkanbu signaled ENOUGH; no further searches requested.

## Interpretation (1-3 sentences)
kkanbu converged on a clear two-part batch-2 recommendation: (1) a MANDATORY precondition -- replace value-magnitude best-step selection with the low-mean+low-variance-Q value-statistics checkpoint filter to kill the cross-seed timing confound; then (2) a single monotone lever -- reward-scale (RS-LN, already-on LN), preferred over the non-monotone expectile-tau tradeoff which is held as a follow-up. It added a sharp design caution: keep reward-scale a multiplier distinct from the +10 magnitude, and ensure the checkpoint filter and the reward-scale knob do not interact to re-confound the comparison step.
