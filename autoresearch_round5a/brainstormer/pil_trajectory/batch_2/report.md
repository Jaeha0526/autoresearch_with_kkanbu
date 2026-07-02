# Brainstormer Report — Stream `pil_trajectory`, Batch 2

**Stream**: pil_trajectory
**Batch**: 2
**Total iterations**: 2 (iteration_2 was a neutral continuation to complete a max_tokens-truncated response; no new design direction)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: pursuit-conversion / clearance-gated lookahead (eval-time, frozen-student isolation)
- **Motivation** (kkanbu, verbatim): "B1 told us the dense-tier failure is premature avoidance release under goal-pull — the 10-waypoint plan bends early then re-commits to goal-bearing, and pure-pursuit chases that re-commitment straight into a still-closing obstacle. The cleanest, most isolating thing I can do is sever the re-commitment at the conversion layer without touching the plan: shrink lookahead exactly when clearance is small so pursuit physically can't lock onto goal-bearing inside the danger window. This is the lowest-cost lever, and — critically — it's a control. If gating lookahead recovers d0.16, the deficit was a conversion artifact; if it doesn't, the bend-then-release is baked into the committed waypoint plan and the next move is collision-aware replanning. Either result is informative, which is exactly why I want it run before anything more expensive."
- **Concrete config** (kkanbu, verbatim across iterations 1+2):
  - **Mode**: EVAL-ONLY on the FROZEN **pil_trajectory-B0** student (k=0/66D — the clean single-seed 63.39 anchor). kkanbu gates B0 not B1 "because B0 is the clean single-seed anchor and I don't want B1's k=1 confound polluting attribution." Waypoint network, trajectory_scale=5.0, horizon=10 all held fixed; only the trajectory→velocity wrapper changes.
  - **Gating functional form**: read the **frontal-sector minimum clearance** `c` (min LIDAR range over a forward arc — "not a single nearest beam — single-beam is too noisy and would chatter the lookahead"). Map `c` to an effective lookahead index via a continuous monotone floor:
    `lookahead_index_eff = clamp( round( lo_floor + (lo_far - lo_floor) * min(1, c / c_gate) ), lo_floor, lo_far )`, with `lo_far = 5` (current eval value) and `lo_floor = 1`. At open clearance pursuit chases waypoint 5 (smooth); as the frontal sector closes below `c_gate` it shrinks monotonically to a hard floor of waypoint 1.
  - **SINGLE SWEPT KNOB**: the clearance gate threshold `c_gate ∈ {0.4, 0.6, 0.8, 1.0}` m (the distance at which shrinking begins). `lo_floor=1` and `lo_far=5` held fixed across the sweep; the ONLY varying scalar is `c_gate`. Also held fixed: core MLP (512,256,128), LIDAR-only perception, V5 env, training density δ=0.04, restore checkpoint.
  - **Eval procedure (two arms, fixed six-density sweep + fixed composite weighting)**: (1) static-lookahead **control grid** B0 at static `lookahead_index ∈ {1,3,5}` (no gating) to establish the best static baseline; (2) the **gated sweep** over `c_gate ∈ {0.4,0.6,0.8,1.0}`. The gated arm is read against the BEST static-lookahead control, NOT merely the incumbent index=5 — "the gate only earns a verdict if it beats the best static index." This neutralizes the known train(=1)/eval(=5) lookahead confound by making the static reach a measured control rather than an assumption.
- **Expected outcome** (kkanbu, verbatim): "the high-density tail — d0.16 specifically — should lift, while d0.04/d0.08 hold or improve. Mechanistically: a static long reach (index=5) over-commits in dense clutter and threads worse, while a static short reach can't see far enough in sparse fields; the c_gate gate is supposed to recover the long reach only when the scene is confidently open and fall back to the floor when it's cluttered, so d0.16 gets reactive caution without sacrificing the mid-density threading that the lookahead provides. I'd expect d0.16 to move >=~+4pp above the best static control and the composite to clear the 63.39 B0 anchor — but only if that lift is genuine."
- **Expected falsification** (kkanbu, verbatim): "The hypothesis that c_gate-adaptive lookahead on stream pil_trajectory induces genuine density-invariant threading is FALSIFIED if, read against the BEST static-lookahead control (not merely index=5), d0.16 success does not rise by >=~+4pp WITHOUT giving back the d0.04/d0.08 mid-density threading gain — i.e. any configuration that lifts d0.16 only by sliding the competence window and regressing the mid-density bands counts as a window-slide, not a real lift."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item, recorded verbatim in iteration_2.md). It is EVAL-ONLY on a frozen V5 student with zero training: (1) LIDAR-only gate input; (2) loco frozen, no gradients; (3) V5 physics/room/obstacle-gen untouched; (4) six densities + composite weighting unchanged, only the control-side pure-pursuit lookahead is gated (§5 lists `lookahead_index` as a control-side tunable); (5) no new/scaled demos; (6) core MLP (512,256,128) frozen, gate lives in the wrapper; (7) V5 student/eval; (8) no training → no curriculum, the density sweep is the immutable eval. No immutable was flagged; no kkanbu revision needed.
- **Anchor reference**: `null` — pil_trajectory is a paradigm stream (per ADR 0009, paradigm streams are anchorless in the slot's `anchor_reference` field and judged vs their own-stream anchor, 63.39 B0). kkanbu did not assign one. Note: the gated arm is additionally read against an in-experiment best-static-lookahead control, which is an internal control, not the slot anchor_reference.
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal opened) + [iteration_2.md](iteration_2.md) (proposal completed)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — pil_trajectory-B1 `reopen_candidate: false`; no prior skipped cards) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | pursuit-conversion / clearance-gated lookahead (eval-time, frozen-B0) | EVAL-ONLY on frozen pil_trajectory-B0: clearance-gated pure-pursuit lookahead (lookahead_index_eff shrinks 5→1 as frontal-sector LIDAR clearance drops below threshold), single swept knob c_gate∈{0.4,0.6,0.8,1.0} m, read against a static-lookahead {1,3,5} control grid over the six-density sweep | filled |
