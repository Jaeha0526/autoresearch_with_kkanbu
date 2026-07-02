# Iteration 2 — Stream `offline_rl`, Batch 1

## kkanbu's request
(Turn-2 prompt fed kkanbu the Iteration-1 findings and asked: ENOUGH, or up to 3 more terms.)

## ENOUGH (kkanbu closing statement)
> ENOUGH. The two architecture-neutral levers you surfaced map cleanly onto what I actually
> care about, and they respect my hard constraints — (512,256,128) core fixed, 3D-velocity
> action space, the focus on training scheme rather than architecture. Of the two, lever (b)
> — milder conservatism targeting the OOD-density tail — is the one I'm genuinely drawn to,
> because my whole research question lives in that tail. I train at a single density precisely
> as a control so that surviving OOD generalization can't be dismissed as 'it just saw enough
> variety,' and the MCQ insight that strict conservatism restricts generalization beyond
> support is speaking directly to the 0.12/0.16 failures. That's the real lever. Lever (a),
> the trajectory reweighting, is attractive and low-risk, but I want to be honest with myself
> about a trap there: reweighting toward high-return demos is closer to engineering coverage
> of the success regime than to inducing the invariant circuit. It might lift the number
> without telling me why the policy generalizes — and a score I can't explain mechanistically
> isn't a real result to me. So I'd run it, but as a diagnostic, watching whether it actually
> changes the OOD tail or just the in-distribution mean. I'd deliberately set Cal-QL aside for
> batch-1 — an online finetuning phase is a scope jump away from my fixed-distribution,
> offline-data-driven loop, and it muddies the clean control I built the experiment around.
> No further searches needed; propose the slot around the mild-conservatism objective as the
> primary, reweighting as the secondary probe.

## Interpretation (1-3 sentences)
kkanbu signaled ENOUGH at turn 2: the field context resolves its open questions. It picks
milder conservatism (MCQ-style / CQL-alpha) as the PRIMARY batch-1 lever (the OOD-density tail
is the research question), return reweighting as a SECONDARY diagnostic probe (watch tail vs
in-distribution mean), and explicitly sets Cal-QL / offline->online aside as out-of-scope for
batch-1. Loop terminates at 2 iterations (well under the 5-iteration cap).
