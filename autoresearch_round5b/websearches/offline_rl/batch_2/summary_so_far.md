# summary_so_far — Stream `offline_rl`, Batch 2

## Current state relevant to this stream

**Bar to beat.** Own-stream anchor `state/anchors/offline_rl.json`:
`composite_weighted = 62.98`, CI **[60.44, 65.94]** (3-seed [1,7,42], non-provisional,
WEIGHTED composite per §2, divisor 9.0). Any claim inside that CI is seed/GPU noise,
not improvement. Per-density anchor means: 0.01:98.7 | 0.02:97.7 | 0.04:92.7 |
0.08:67.3 | 0.12:44.7 | 0.16:35.0 — the up-weighted OOD tail (0.08/0.12/0.16) is the
bottleneck.

**Batch-1 was FALSIFIED** (`experiment_cards/offline_rl/batch_1/B1.json`). B1 made TWO
simultaneous changes to the B0 IQL recipe: (i) ported the actor onto the immutable
`(512,256,128)` core (discharging the §5/§12.3 mandate), and (ii) raised IQL expectile
tau 0.7->0.8. Result: 3-seed composite **63.39 +/- 3.86** (CI [60.39, 68.11]) ~= anchor
(+0.41pp). The two mechanism findings (B1 parts 5-7):

1. **Actor training INSTABILITY.** The IQL actor's *validation loss DIVERGED on all 3
   seeds*. Only seed_1 caught a transient step-10k minimum (-> the 68.11 high outlier,
   evaluated off-step); seeds 2,3 never beat initialization (best_step=0) and were
   eval'd at step_150000. A matched-step comparison would collapse all seeds to ~60-61
   (at/below anchor). The wide-core x tau=0.8 interaction is the suspected driver but
   the two changes are confounded.
2. **Intrinsic EXPERT-DATA OOD FREEZE.** Even the best-trained seed FREEZES at high
   density (frozen-open episodes 27% @0.12, 44% @0.16, mostly OPEN space). Failures
   stall (fwd ~0.25-0.33 m/s vs success ~0.8) and oscillate yaw (sign-flip rate
   13-15% vs success ~2%) rather than committing. This is the §12.3 expert-only-data
   limitation / §13.6 indecision-freeze signature - NOT collide-at-speed like RL
   streams. Training quality modulates SEVERITY only; the freeze is orthogonal to
   actor width and expectile.

**B1 part-7 recommendation:** hold the `(512,256,128)` core fixed; STABILIZE the actor
(lower actor LR and/or revert tau=0.7); DISENTANGLE the two simultaneous changes; AND
add a DATA/FORMULATION lever against the freeze (not another value-side knob).

## Relevant prior websearch (batch_1 report.md)

Batch-1 already established: keep IQL over CQL (pessimism suppresses the OOD value
generalization the tail needs - GOAT); preserve LayerNorm on actor+critic (DR3/RLPD);
expectile is the cheap value knob (now RULED OUT as a tail lift); offline->online is
the sanctioned escape hatch but changes paradigm surface (better as d06/d07). Those
grounds are settled - batch-2 should NOT re-tread IQL-vs-CQL or expectile. The NEW
questions below are the wide-core actor divergence and the intrinsic freeze, neither of
which batch-1 searched.

## Known open questions (batch-2 targets)

- **Actor stability on a wider net.** Why does the IQL/AWR policy-extraction step
  (weighted regression) overfit / diverge in validation when the actor MLP is widened
  to (512,256,128)? What stabilizes it WITHOUT a value-side change - actor LR, dropout,
  weight decay, target-policy / EMA, gradient clipping, AWR-weight clipping/temperature,
  early-stop on a proper offline metric? Is offline-RL actor val-loss even a meaningful
  early-stop signal?
- **Beating expert-only-data OOD limits within the slice-only / ~10k demo constraint.**
  State/observation augmentation of demos (noise injection, LIDAR perturbation),
  conservatism re-targeting, support-aware augmentation - what lifts OOD generalization
  without re-collecting data?
- **The freeze/stall itself.** Why do BC-like / offline policies freeze & oscillate OOD,
  and what commitment mechanisms break it: action-history (k in {0,1,2,3} is a permitted
  §12.3 lever - B1 ran k=0!), recurrent/memory, anti-oscillation regularizers, filtered
  / temporally-smoothed actions, or an explicit "commit" inductive bias (§13.6 fix was
  literally action history).
