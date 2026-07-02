# Iteration 2 — Stream `pil_trajectory`, Batch 2

(neutral continuation — iteration_1's response was truncated at max_tokens; this turn asks kkanbu to COMPLETE the same proposal. No new design direction introduced.)

## Prompt to kkanbu
(verbatim)

> Your previous answer was cut off mid-sentence at "lo_floor=1 and lo_far=5 held fixed across the sweep; only". Please CONTINUE and COMPLETE the proposal from there. I need, verbatim and complete:
>
> 1. The tail of **concrete config**: finish the SINGLE SWEPT KNOB sentence (c_gate sweep), and confirm what is held fixed vs what varies, plus the eval procedure (which sweeps run: the static-lookahead control grid {1,3,5} and the gated sweep over c_gate {0.4,0.6,0.8,1.0}).
> 2. **expected outcome**: which density tiers should move, by how much vs the 63.39 B0 anchor and vs the best static-lookahead control, and why (mechanistically).
> 3. **expected_falsification**: one sentence in the form "Hypothesis H about stream pil_trajectory is FALSIFIED if metric M does not move by Δ" — encoding that d0.16 must genuinely lift WITHOUT giving back the d0.04/d0.08 mid-density threading gain (a window-slide falsifies), AND read against the best static-lookahead control rather than just index=5.
>
> Do not restate the parts you already gave; just complete 1-3.

## kkanbu response
(verbatim)

> 1. **concrete config (tail):** ...only c_gate — the confidence threshold that triggers the extended (lo_far=5) lookahead reach versus the floor (lo_floor=1) — is swept across {0.4, 0.6, 0.8, 1.0}. Held fixed at the B0 recipe: lo_floor=1, lo_far=5, the core MLP (512,256,128), LIDAR-only perception, the V5 env, training density δ=0.04, and the restore checkpoint; the ONLY varying scalar is c_gate. Eval procedure: two arms over the fixed six-density sweep with fixed composite weighting. First, the static-lookahead control grid {1,3,5} — fixed-reach lookahead with no gating — to establish the best static baseline. Second, the gated sweep over c_gate {0.4,0.6,0.8,1.0}. The gated arm is read against the BEST static-lookahead control, not just the index=5 static point, because the whole claim is that adaptive reach buys something a fixed reach cannot.
>
> 2. **expected outcome:** the high-density tail — d0.16 specifically — should lift, while d0.04/d0.08 hold or improve. Mechanistically: a static long reach (index=5) over-commits in dense clutter and threads worse, while a static short reach can't see far enough in sparse fields; the c_gate gate is supposed to recover the long reach only when the scene is confidently open and fall back to the floor when it's cluttered, so d0.16 gets reactive caution without sacrificing the mid-density threading that the lookahead provides. I'd expect d0.16 to move >=~+4pp above the best static control and the composite to clear the 63.39 B0 anchor — but only if that lift is genuine. If the gated curve just reproduces the best static control's per-density shape shifted up one density step, that's a window-slide, and that's exactly what I refuse to count as a real result.
>
> 3. **expected_falsification:** The hypothesis that c_gate-adaptive lookahead on stream pil_trajectory induces genuine density-invariant threading is FALSIFIED if, read against the BEST static-lookahead control (not merely index=5), d0.16 success does not rise by >=~+4pp WITHOUT giving back the d0.04/d0.08 mid-density threading gain — i.e. any configuration that lifts d0.16 only by sliding the competence window and regressing the mid-density bands counts as a window-slide, not a real lift.
>
> [kkanbu llm self-note, verbatim]: "The graph richly captures my falsification philosophy (genuine lift vs. window-slide, coverage != invariance, mechanistic-only results, the >=+4pp d0.16-without-d0.12 pattern from d10-B1) but contains NO direct entries about a pil_trajectory c_gate/lookahead config — lo_floor, lo_far, and c_gate are not in my knowledge nodes. I'm reconstructing the specific config tail and density-tier numbers by analogy to my d[...]" (graph_confidence 0.745; llm_confidence 0.7; flagged=false)

## Status
- Slot covered: yes (proposal complete)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none

## Immutables self-check (§4.5) — run on the completed config (EVAL-ONLY on frozen B0 student)
1. LIDAR only: gate reads frontal-sector min LIDAR clearance — an existing policy input; no depth/camera/new sensor — OK.
2. Locomotion frozen: eval-only, no training, no gradients into the loco checkpoint — OK.
3. Environment fundamentals: six-density sweep on V5; physics / 30×30 room / obstacle-gen untouched — OK.
4. Evaluation pipeline fixed: the six densities and composite weighting are unchanged; only the policy's control-side pure-pursuit lookahead becomes clearance-gated (§5 explicitly lists "Pure-Pursuit lookahead_index" as a control-side tunable) — the scoring pipeline is not modified — OK.
5. Training-data scale fixed: eval-only — zero new or scaled demos — OK.
6. Core MLP (512,256,128): frozen B0 student; network weights and hidden sizes untouched; the gate lives in the trajectory→velocity wrapper — OK.
7. Env = Go1NavigationForestEnvV5: the B0 student is a V5 student; eval runs on V5 — OK.
8. No curriculum: eval-only, zero training, so no training-time density schedule; the density sweep is the (immutable) evaluation, not curriculum — OK.
All 8 clear → proceed to break.
