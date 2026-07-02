# Websearch Report — Stream `d10`, Batch 5

**Stream**: d10 (tuning-within-constraint; re-targets the cross-stream champion per §12.7 / ADR 0012)
**Batch**: 5
**Total iterations**: 2 (1 search iteration + 1 ENOUGH-close)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 5 attempted (3 usable on `/abs/`: 2508.05310, 2508.03129, 2210.07450;
2 transient domain-verify failures on `/pdf/` — the planner-cloning one never returned body text)
**Cap hit**: no (kkanbu returned ENOUGH on turn 2)

> **Honesty / tooling note:** kkanbu was reachable for both turns (profile `scientist`, learn=False,
> single session `2b4b655d-b5b1-452d-8cc1-2cd88dd036b3`). Two WebFetch calls hit a transient
> "unable to verify domain" error on arXiv `/pdf/` targets; the planner-cloning one (2005.11810) never
> returned body text, so its finding is sourced from the WebSearch snippet only (flagged inline in
> iteration_1.md), NOT fabricated. Every citation resolves to a URL surfaced by WebSearch in
> iteration_1.md. The login node was slow (shell-init latency forced several file writes to run as
> background commands); this affected file-I/O timing only, not content.

## Re-target context
d10-B5 re-targets the current cross-stream champion — the **privileged-teacher → LIDAR-student DAgger
distillation** line (d07-B1 armA base; champion **d07-B3 = 92.43**). d10-B4 (correction-DEPTH sweep
`rounds{8,16,24}`, all rollouts byte-fixed at δ=0.04) went terminal FALSIFIED/null (rounds_16 =
88.48 ± 2.44, below champion). Per-episode mechanism: closed-loop success is decided by a
~0.18%-visited high-closing/low-clearance conflict TAIL; correction-DEPTH cannot reach it (COVERAGE
GAP). B4's part-7 proposed elevated-density DAgger rollouts (δ0.12–0.16) — which collides with the §5
immutable (train ONLY at δ=0.04). This batch surfaced that tension to kkanbu for a ruling.

## Conversation trace with kkanbu

### Turn 1
**kkanbu ruled on legality + asked for 3 terms** (did NOT call ENOUGH):
- Ruling (a): elevated/mixed-density DAgger rollout collection **IS a §5 violation** — the fixed
  training density is "the load-bearing wall"; touching δ>0.04 contaminates any conflict competence
  with exposure, defeating the density-invariance control.
- Ruling (b): the legal move keeps every rollout at δ=0.04 and changes WHICH states get corrected —
  **buffer composition**: prioritized / importance-reweighted replay of the rare tail via an existing
  sampling-temperature / replay-priority scalar.
- Terms:
  - "prioritized experience replay DAgger imitation learning rare state coverage"
  - "importance sampling correction distribution shift imitation learning safety-critical tail states"
  - "on-distribution data augmentation adversarial obstacle placement fixed-density robot navigation distillation"

**Search resolution**:
- term 1 → [iteration_1.md](iteration_1.md)
  - Key finding: PER is a **scalar-controlled buffer-composition knob** (priority exponent α, IS-weight
    β); DAgger-adapted PER prioritizes aggregated samples by cross-entropy-LOSS magnitude and "never
    observed to hurt." [cite: https://arxiv.org/pdf/1511.05952 ; https://arxiv.org/pdf/2005.11810 ;
    https://arxiv.org/abs/2508.05310]
- term 2 → [iteration_1.md](iteration_1.md)
  - Key finding: MPC-SafeGIL manufactures near-failure conflict states via **agent-state/action-level**
    disturbance injection **without altering the environment** (obstacle density stays fixed); IS-weight
    + rejection sampling is the standard shift-correction primitive; Specification-Guided DAgger
    over-samples safety-critical states. [cite: https://arxiv.org/abs/2508.03129 ;
    https://verl.readthedocs.io/en/latest/algo/rollout_corr.html ; https://arxiv.org/pdf/2303.17010]
- term 3 → [iteration_1.md](iteration_1.md)
  - Key finding: ExAug derives structured geometric augmentations from EXISTING trajectory point-clouds
    with no new rollouts — a precedent for deriving conflict variants FROM legal δ=0.04 data. [cite:
    https://arxiv.org/abs/2210.07450 ; AAAI-2022 adversarial-augmentation-for-distillation]

### Turn 2 — kkanbu replied `ENOUGH`
([iteration_2.md](iteration_2.md)) Fed the two candidate families (A = reweight existing tail; B =
manufacture more tail). kkanbu's decisive ruling:
- **Family A is legal, Family B is NOT** for d10 tuning-by-negation. PER/loss-priority "is genuinely
  just re-weighting a buffer that already exists via α/β/priority-temperature scalars." MPC-SafeGIL /
  ExAug are "a new module wearing a scalar's clothing" — admitting them breaks the tuning-by-negation
  control (confounds "did the champion's existing structure generalize" with "did I manufacture the
  states"). Name them as held-fixed, do not rationalize them in.
- **Falsifier (three clauses, all non-negotiable):** (1) **held-out-tail test** — fit the priority
  scalar on one seed/split's tail, require the +δ0.16 lift to replicate on tail episodes it never
  touched, else it's overfitting a 0.18% sample not competence; (2) **two-sided δ-band guard** — δ0.16
  up WITHOUT δ0.12 giveback and no δ0.01–0.08 regression (a band-robbing lever is a coverage trick, not
  a learned invariant); (3) **net-safety fall mirror** — measure net safety across BOTH collisions AND
  falls at matched conflict states, because rescued collisions reappearing as falls is "the inverted-U
  in disguise (braking-into-boxed-in-hover)."

## Citations summary
- [Schaul 2016] "Prioritized Experience Replay" (ICLR) — priority ∝ loss^α + IS-correction β; scalar
  buffer-composition knob. https://arxiv.org/pdf/1511.05952 — used in: iter 1 term 1
- [planner cloning 2020] "Learning visual servo policies via planner cloning" — DAgger-adapted PER by
  cross-entropy-loss magnitude; never hurts. https://arxiv.org/pdf/2005.11810 — iter 1 term 1
  (WebSearch snippet only; WebFetch did not return body text)
- [ASkDAgger / PIER 2025] "Active Skill-level Data Aggregation for Interactive Imitation Learning" —
  prioritizes replay by uncertainty / novice-success / demonstration-age.
  https://arxiv.org/abs/2508.05310 — iter 1 term 1 (WebFetch abs confirmed)
- [EmergentMind] Experience-Replay / DAgger topic pages — replay as implicit planning engine for rare
  transitions. https://www.emergentmind.com/topics/experience-replay ;
  https://www.emergentmind.com/topics/dataset-aggregation-dagger — iter 1 term 1
- [MPC-SafeGIL 2025] "Safety-Aware Imitation Learning via MPC-Guided Disturbance Injection" — worst-case
  disturbance injected at agent-state/action level, environment unchanged; quadruped+nav validated.
  https://arxiv.org/abs/2508.03129 — iter 1 term 2 (WebFetch abs confirmed) — kkanbu ruled ILLEGAL for d10
- [verl Rollout Correction] IS-weights + rejection sampling for collection-vs-training shift.
  https://verl.readthedocs.io/en/latest/algo/rollout_corr.html — iter 1 term 2
- [2023] "Specification-Guided Data Aggregation for Semantically Aware Imitation Learning" — over-sample
  safety-critical states in DAgger. https://arxiv.org/pdf/2303.17010 — iter 1 term 2
- [2508.18397] "Mining the Long Tail" — long-tail under-representation is an active named problem
  (tangential). https://arxiv.org/pdf/2508.18397 — iter 1 term 2
- [ExAug 2022] "Robot-Conditioned Navigation Policies via Geometric Experience Augmentation" — geometric
  augmentation from existing trajectory point-clouds, no new rollouts. https://arxiv.org/abs/2210.07450
  — iter 1 term 3 (WebFetch abs confirmed) — kkanbu ruled ILLEGAL for d10
- [AAAI 2022] "Adversarial Data Augmentation for Task-Specific Knowledge [Distillation]" — adversarial
  augmentation + distillation. https://cdn.aaai.org/ojs/21423/21423-13-25436-1-2-20220628.pdf — iter 1 term 3

## Dead ends
- **Family B (MPC-SafeGIL agent-state disturbance injection; ExAug/adversarial geometric augmentation):**
  technically on-distribution (keeps obstacle density fixed) and would give a RICHER tail, but kkanbu
  ruled it ILLEGAL for d10 — it introduces a NEW mechanism that manufactures conflict states, breaking
  the tuning-by-negation scientific control. Carry only as an explicitly held-fixed axis, not the lever.
- **The 0.05–0.20 varied-density navigation regime** (arxiv 2509.18671 snippet): the §5-illegal
  direction; cited only as the negative boundary.

## For the brainstormer
- **The lever is Family A: prioritized / loss-weighted replay of the already-present δ=0.04 conflict
  tail, mapped onto an EXISTING scalar of the DAgger champion recipe** — a PER-style priority exponent /
  IS-correction / sampling-temperature over the DAgger buffer (precedent: PER α/β, DAgger-loss-priority
  in planner cloning, PIER, Specification-Guided aggregation). This is the ONLY family kkanbu ruled
  legal under d10 tuning-by-negation (no new loss / module / architecture; core MLP untouched).
- **Family B is OFF the table for d10** (MPC-SafeGIL disturbance injection, ExAug/adversarial geometric
  augmentation): kkanbu explicitly named these "a new module wearing a scalar's clothing." Do NOT
  propose them; note them as held-fixed axes.
- **The mechanism the lever must attack**: change WHICH states the student is corrected on — upweight
  the ~0.18%-visited high-closing/low-clearance conflict tail so its DAgger-teacher labels dominate more
  gradient, WITHOUT changing the world (every rollout stays δ=0.04). Verify with the promoted tool
  `coverage_gap_clearance_closingspeed_histogram.py` that tail visitation/gradient-weight climbs off the
  0.18% floor.
- **Bake in kkanbu's three-clause falsifier**: (1) **held-out-tail replication** — tune the priority
  scalar on one seed/split's tail, require the +δ0.16 lift to hold on untouched tail episodes (guards
  against overfitting a tiny 0.18% sample — the mirror of B4's inverted-U); (2) **two-sided δ-band
  guard** — δ0.16 up WITHOUT δ0.12 giveback and no δ0.01–0.08 low-band regression; (3) **net-safety
  fall mirror** — score net safety across BOTH collisions AND falls at matched conflict states (rescued
  collisions must not reappear as falls / boxed-in hover).
- **Open risk to resolve in the slot**: confirm the chosen priority/reweighting scalar is a genuinely
  EXISTING knob of the DAgger champion's buffer sampling (not a bolted-on prioritization module). If the
  champion recipe currently samples the DAgger buffer uniformly with no priority hyperparameter, adding a
  priority exponent may itself be a "new mechanism" — the brainstormer must verify the recipe already
  exposes (or trivially parameterizes via an existing sampler) a priority/temperature scalar before
  committing, else it risks the same §5/§12.7 legality failure this batch was convened to avoid.
