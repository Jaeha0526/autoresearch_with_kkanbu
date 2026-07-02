# Summary So Far — Brainstormer, Stream `d09`, Batch 2

## 1. This stream-batch's websearch findings
(source: `autoresearch_round5a/websearches/d09/batch_2/report.md` + `iteration_1.md`, `iteration_2.md`)

- **Committed territory (b): amplify/protect the COMMITTED GOAL-FOLLOWING CONTROL CIRCUIT**, not another perceptual auxiliary. d09-B1's forensics showed avoidance competence lives in a high-gain committed *control* circuit decoupled from perceptual fidelity, so density-invariance is hunted in CONTROL, not representation.
- **PRIMARY instantiation kkanbu leans to: HyRL-style hysteresis on the velocity command** — a commitment module layered AROUND the immutable core MLP (512,256,128). Preferred over generic policy-inertia (PIC) because hysteresis targets the *topological* symmetric-left/right-around-obstacle flip-flop specifically, not blanket smoothing (Chollet "coverage masks competence" guard). Precedent: HyRL (arxiv 2204.00654); PIC (2103.02287) is the fallback lever.
- **HARD design constraint (the B1 lesson, load-bearing): no shared-trunk gradient that re-steals control gain.** If the slot adds any aux objective sharing a gradient path with the control trunk, use **PCGrad gradient surgery** (2001.06782) to project away conflicting components. DAAC separate-branch composition (2505.12737-adjacent) is the isolation precedent held in reserve (it adds a confounding 2nd axis).
- **SHARP falsifier (anchorless bar): δ=0.16 OOD-tail collision/success must improve over the d09-B1 OFF arm's 69% @ δ=0.16 by ≥5 points AND the weighted composite must beat 77.6**, with the gain CONCENTRATED at the OOD tail (coverage-vs-commitment control). A/B partner = the d09-B1 OFF arm.

## 2. Project conventions for this stream
Verbatim quote, program.md §12.6 (d06–d09 — kkanbu-led exploration):
> - **d08–d09**: totally new ideas outside the 5 paradigm streams. Candidate territories: world models (DreamerV3 family), transformer policy backbones, generative obstacle prediction as auxiliary task, episode-50 universal-failure mitigations. d08-d09 slots are **anchorless** (`card.anchor_reference = null`); the bar is the card's `expected_falsification` clause, not a paradigm anchor. The mechanical cratered gate of §4.4 governs seed-2+3 launch — including the "hypothesis falsified at single-seed level" clause that lets a paradigm-discovery slot stop at seed 1 without ad-hoc orchestrator discretion.

Verbatim quote, program.md §12.8 (architecture conventions):
> Specifying a non-default LIDAR architecture is a kkanbu-available design decision in any stream's slot proposal (assuming it doesn't violate the core-MLP immutability — auxiliary perception heads around the core are free).

Verbatim quote, program.md §13.6 (MAF / oscillation case study — the commitment precedent kkanbu cited):
> MAF=0.3 had previously hidden the bug by forcing forward drift, which broke symmetry by changing the robot's position. The forced motion was acting as an **implicit commitment mechanism**, not just a smoothness prior. ... The fix that worked: 3-step action history ... The policy now sees its last 3 velocity commands ... and commits to its prior choice rather than flipping.

## 3. Within-stream prior cards (R5)
(source: `autoresearch_round5a/experiment_cards/d09/batch_1/B1.json`)

- **d09-B1** — category `predictive-local-geometry-aux / occluded-occupancy-completion`. Status: **complete** (single-seed, seed_1; seeds 2+3 on HOLD per §4.4). Verdict: **FALSIFIED, opposite sign.** Added an occluded-LIDAR-occupancy-completion predictive aux head (lambda=0.2) to a LIDAR-Attention + 3-step-action-history velocity student; OFF arm = identical params, lambda=0. Composite ON=46.1 vs OFF=77.6 (delta=-31.5); delta=0.16 success ON=20% vs OFF=69%; effect strongly OOD-tail-concentrated but NEGATIVE (OOD-tail weighted delta=-43.9), collision-dominated, monotone-worsening with density.
- **Mechanism (parts 6-7)**: the aux objective REALLOCATED shared-trunk control gain — inflated LIDAR-encoder pathway (gain x3, attention rank x9, because occupancy reconstruction demands rich beam features) while STARVING the goal-following pathway's control gain (x0.21) and lowering overall control authority (x0.33). The casualty is exactly the circuit doing the avoidance work: **OFF clears obstacles via a high-gain committed goal-vector geometry circuit, NOT instantaneous LIDAR reactivity.** Closed-loop confirm: OFF's command-change rises steeply as an obstacle looms (<1m swerve), ON stays flat -> drives into trees while "seeing" them richly.
- **Open follow-ups the card itself names (part 7)**: is this fixed-budget *capacity-theft* (any aux robs control gain) vs an optimization-path artifact? Proposed resolver = decouple pathways (stop-gradient into the control trunk, or a capacity-matched parallel/separate branch) so a secondary objective can't steal control gain; check whether the committed goal-following gain (and the <1m swerve slope) is preserved.
- **Stream anchor**: none — `state/anchors/d09.json` does not exist (d09 is anchorless by construction, §12.6).

## 4. Cross-stream R5 cards relevant to this stream
(light scan; orchestrator-flagged siblings at brainstorm time are seed-1-analyzed, not `complete`)
- **d07-B1** (seed-1-analyzed): DAgger-only beats privileged_rl anchor; an APRL invariance HEAD hurts via an angular-fidelity bottleneck. Cross-lesson surfaced by orchestrator: the delta=0.16 weak spot is an **on-policy reactive-fidelity / control problem**, not a perception or temporal-credit problem.
- **d11** (seed-1-analyzed): horizon-shorten = myopia, NOT the delta=0.16 fix — i.e. blanket temporal tweaks don't recover the OOD tail.
- These reinforce d09-B1's own conclusion (control circuit, not representation) without contributing a `complete` numeric anchor. No sibling `complete` card supersedes the d09-B1 OFF arm as the A/B partner.

## 5. Reopen candidates in this stream
none. (d09-B1 `reopen_candidate: false`; no skipped prior-batch d09 cards.)

## 6. What is UNKNOWN
The open question kkanbu's B2 proposal must address: **d09-B1 proved the density-invariant competence lives in a high-gain committed goal-following control circuit, and that a shared-trunk secondary objective starves that circuit. UNKNOWN: can a commitment/decision-stability module — layered AROUND the immutable core MLP, without re-stealing control gain — AMPLIFY that committed circuit enough to recover (and beat) the OOD tail it currently loses to collisions?**

Specific sub-unknowns for the proposal to pin down:
1. **Where the commitment lever sits**: a post-hoc module on the velocity *command* (HyRL-style hysteresis around the frozen core, no gradient into the core) vs. an added objective (which would require PCGrad to satisfy the no-gain-theft constraint). The websearch leans to the command-side module as the cleanest single-axis test.
2. **What exactly is committed**: the topological left/right-around-obstacle flip-flop (hysteresis on heading / lateral-velocity sign), vs. a blanket smoothing of the whole command (which Chollet-guard rejects as "coverage masking competence").
3. **The A/B contract**: single-axis add of the commitment module to the EXACT d09-B1 OFF baseline (LIDAR-Attention + 3-step action-history velocity student, composite 77.6 / 69% @ delta=0.16), everything else fixed — so any surviving gain is attributable to commitment, not incidental smoothing.
4. **The falsifier locus**: gain must concentrate at the OOD tail (delta=0.08-0.16) where the policy never trained. In-distribution-only improvement = hypothesis dead.
5. **Immutables**: the module must respect LIDAR-only, frozen locomotion, immutable core MLP (512,256,128), V5 env, fixed train delta=0.04 (no curriculum) — the commitment module sits AROUND the frozen core (§12.8). A hysteresis state variable is a closed-loop runtime quantity, not a training-distribution change.
