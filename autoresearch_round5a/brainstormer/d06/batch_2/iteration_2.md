# Iteration 2 — Stream `d06`, Batch 2

## Prompt to kkanbu
Your previous answer was cut off mid-sentence at "...because if the tail is reactive over-commitment, braking-at". Please COMPLETE the structured fields you had left, verbatim and self-contained (I will record them as your proposal). Specifically finish:
- expected outcome (the rest: which metric moves, by how much vs fixed_vector 79.20 and the threshold anchor, and why).
- expected_falsification (one sentence: "The hypothesis H about stream d06 is FALSIFIED if metric M does not move by Delta ..." — must test whether the d0.16 OOD tail closes by >=+3 over fixed_vector WITHOUT giving back the mid-density bands (d0.01/d0.02), disambiguating reactive-commitment vs bearing-loss).
- anchor_reference (a list of 1 or 2 paradigm stream names from {pure_rl, privileged_rl, offline_rl, pil_control, pil_trajectory}).
Do not redesign — just finish the same SCHEME-branch proposal you already committed to (pure_rl PPO restore backbone, fixed-order head feeding the immutable (512,256,128) core, single swept inverse-TTC closing-speed penalty coefficient).

## kkanbu response (verbatim)
**expected outcome**: the metric that should move is the delta0.16 OOD-tail success, which I expect to lift by roughly +3 to +5pp over fixed_vector 79.20 — pushing the composite a few points above the 79.20 anchor and clear of the threshold — because if the tail is reactive over-commitment, braking-at-conflict (the inverse-TTC closing-speed penalty fired only when range/closing-speed collapses) directly attacks the positive-vx, charge-through-clutter failure I measured at point-blank, while the gating leaves the open-field mid-density bands untouched so d0.01/d0.02 stay flat. I deliberately do NOT expect a broad composite jump: the whole point is a targeted per-density lift at the dense tail, not a window-slide. If everything below d0.12 just moves around, that's the mirror-image over-braking trap, not a genuine fix.

**expected_falsification**: The hypothesis H about stream d06 is FALSIFIED if metric M = delta0.16 success does not move by Delta >= +3pp over fixed_vector 79.20 WHILE the mid-density bands d0.01 and d0.02 hold flat (no regression beyond noise) — i.e. either the tail fails to close, or it only closes by giving back d0.01/d0.02, in which case I am seeing bearing-loss / global over-braking rather than the reactive-commitment fix the inverse-TTC term was meant to be.

**anchor_reference**: [pure_rl]

(kkanbu graph-confidence 0.62, llm_confidence 0.55; self-flagged that the exact Delta numbers and anchor choice are reconstructed from his stated reasoning patterns + sibling pure_rl/d10 proposals, not recovered verbatim. Not `flagged`. The structural reasoning — single-density training, OOD-tail as the real test, per-density falsifiers over composite, closing-speed/reactive-commitment mechanism, distrust of window-slides — was confirmed at high confidence.)

## Status
- Slot covered: yes (SCHEME branch fully specified; all structured fields present)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none
- Immutables self-check: all 8 program.md 5 immutables clear with positive evidence (see report.md) — no VIOLATION flag, no neutral clarifying iteration needed
