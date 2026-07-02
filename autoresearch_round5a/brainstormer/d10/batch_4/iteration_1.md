# Iteration 1 — Stream `d10`, Batch 4

## Prompt to kkanbu
(Full context relayed: summary_so_far.md sections 1-4 + champion per-density profile; the §5 immutables block VERBATIM (8 items + the tuning-by-negation rule); the d10-tailored question.)

VERBATIM §5 immutables block sent to kkanbu:
> Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
> PLUS the §5 tuning-by-negation rule that binds d10 specifically: "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."

Central-tension instruction sent: the websearch's "representation-matching weight" does NOT exist in champion armA (armA = pure BC-on-teacher-ACTIONS DAgger; the representation head was armB, FALSIFIED and architectural) → adding/reweighting it is a NEW LOSS / NEW ARCHITECTURE, forbidden by §5 tuning-by-negation. kkanbu was asked to pick a GENUINE existing sweepable scalar of armA's recipe (rounds / β mixing / bc_steps / buffer_cap / lr) that proxies the mechanism, OR to skip with a reason. Full output schema requested (category / exact knob+grid / motivation / config / expected outcome / expected_falsification / anchor_reference).

## kkanbu response (verbatim)
I'll take the tension head-on, because the legality call is the whole point. The websearch knob — a representation-matching weight, dialing privileged content down toward a latent — is genuinely illegal for d10. armA is pure BC-on-teacher-actions; it has no representation loss and no aux head. The only such head that ever existed was armB's APRL module, and it's both falsified (−11.54) and architectural. Adding or reweighting any of that is a new loss or a new module, which §5 tuning-by-negation forbids outright. So I refuse to smuggle it in under a different name. The honest move is to find an existing scalar that proxies the SAME mechanism the websearch is reaching for — how much on-policy correction the student gets versus how much it just memorizes the teacher's δ=0.04 distribution.

That mechanism lives in the β mixing schedule and the correction depth `rounds` — not in any loss. The student-driven rollouts (rounds 1+) are the only thing in armA that generates genuine on-policy corrective queries; round 0 is the teacher's δ=0.04 footprint. So I'd sweep `rounds`, the DAgger correction depth: grid {8 (champion), 16, 24}. This is a genuine existing armA scalar — it's literally a builder-chosen DAgger hyperparameter, no new loss, no new module, core MLP untouched. The hypothesis: deeper student-driven correction lets the student visit and recover from more of its OWN compounding covariate-shift states near contact (which is exactly where the δ0.16 tail is — high closing speed at minimum clearance), without the brittle teacher-distribution memorization being the only signal. Critically, this is the cleanest density-invariance test in the menu because — per immutable #8 — every rollout stays byte-fixed at δ=0.04. Density coverage does NOT change; only correction DEPTH at the SAME density changes. So any δ0.16 lift cannot be a memorized union of densities — it has to be a genuinely more-invariant circuit, which is precisely the coverage≠invariance distinction I care most about.

Concrete config: identical to armA byte-for-byte — same teacher checkpoint, rollout_envs=256, horizon=256, bc_steps/round=4000, batch=512, lr=1e-3 cosine warmup=1000, buffer_cap=600k, k=3, same single shared buffer, same β hard-switch (round-0 teacher / rounds-1+ student), ALL rollouts at δ=0.04 — only `rounds` varies across {8,16,24}. Note buffer_cap is held fixed deliberately: if I let the buffer grow with rounds I'd confound depth with coverage-volume, so the fixed cap keeps the density-coverage control honest. Expected outcome: I'd want δ0.16 to rise meaningfully (target ~+4pp toward ~78) with the composite clearing the 87.28 bar, AND — this is the part that actually decides it — the rescue must NOT reappear as falls. d10-B2 already taught the program that a δ0.16 'rescue' that converts collisions into braking tip-overs is fake, because the frozen ~9 m/s² controller can't absorb the brake. armA's falls are ≤1.3% everywhere today; any lift that breaks that is not a real lift. Honestly, my prior here is modest — three reward knobs were already exhausted and B3's own part-7 said the bottleneck isn't in the reward, it's in the distillation/density-invariance line. This is the cheapest existing-scalar probe of exactly that line, and even a clean falsification tells me depth-of-correction-at-fixed-density is NOT the lever, which narrows the search.

expected_falsification: The hypothesis that deeper DAgger correction depth (rounds 8→24) induces a density-invariant δ0.16 lift in stream d10 is FALSIFIED if, under the density-coverage-fixed control (all rollouts byte-fixed at δ=0.04, buffer_cap held constant), δ0.16 success does not rise by ≥+4pp, OR the lift is given back at δ0.12, OR any δ0.01–0.08 band regresses, OR the δ0.16 fall-rate climbs above the champion's ≤1.3% (a rescue that returns as falls).

anchor_reference: d07-B1 (armA).

(kkanbu graph confidence 0.648; llm_confidence 0.78; flagged=false. session 0fa6f50f-2623-409a-832a-35d2311f6d54, learn=false.)

## §4.5 immutables self-check (run by brainstormer on kkanbu's config, positive evidence)
1. LIDAR only: armA student input is raw 75D (2 base + 64 LIDAR + 9 action-hist); `rounds` sweep adds no perception channel — OK.
2. Locomotion frozen: training is BC on teacher actions into the student; no gradients reach the frozen joint controller; `rounds` unchanged here — OK.
3. Env fundamentals fixed: every DAgger rollout stays at δ=0.04 in the 30×30 V5 room with stock obstacle gen across all three arms — OK.
4. Eval pipeline fixed: scored on the immutable six-density sweep + fixed composite weighting — OK.
5. Training-data scale fixed: buffer_cap held at 600k across {8,16,24} (kkanbu fixes it explicitly to avoid a coverage-volume confound) → BC training set bounded at the same order of magnitude, no 10× scale-up — OK.
6. Core MLP (512,256,128) immutable: `rounds` is a DAgger loop-count, touches no layer sizes and adds no module — OK.
7. Env = V5: all rollouts/eval on Go1NavigationForestEnvV5 — OK.
8. No curriculum: density is byte-fixed at δ=0.04 across ALL rounds and steps; `rounds` is an optimization-side correction-depth count, NOT a density/reward schedule — OK (this is the design's load-bearing point).
RESULT: all 8 clear; tuning-by-negation satisfied (existing DAgger scalar, no new loss/paradigm/architecture). No flag needed.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in d10)
- Extra context kkanbu requested: none (complete proposal on turn 1)
