# Summary so far — Stream `d10`, Batch 5

## Current state relevant to this stream

d10 is a **tuning-within-constraint** stream (program.md §5 negation: no new losses / no new
paradigms / no architectural changes; core MLP `(512,256,128)` immutable; any *other* hyperparameter
is fair). Per §12.7 / ADR 0012 it **re-targets the current cross-stream champion**. The champion line
is the **privileged-teacher → LIDAR-student DAgger distillation** (d07-B1 armA base; champion now
**d07-B3 = 92.43**, pending confirm toward ~95). d10 has no `state/anchors/d10.json`; its benchmark is
the champion composite, not a per-stream anchor.

**d10-B4 (correction-DEPTH sweep, `rounds ∈ {8,16,24}`) just went terminal: FALSIFIED / null.**
`rounds_16 = 88.48 ± 2.44` — a tie with the old co-leaders and **below the champion 92.43**. Falsified
on the +4pp δ0.16 clause. All rollouts were byte-fixed at δ=0.04 (density-coverage-fixed control).

**Dominant failure mechanism (per-episode verified, from B4 parts 6-7,
`experiment_cards/d10/batch_4/B4.json`):** closed-loop success is decided by a **~0.18%-visited
high-closing / low-clearance conflict TAIL** (clearance<0.8 m & closing>0.22 m/s). The near-contact
braking reflex is **inverted-U in correction depth** (brake r8=0.255, r16=0.315, r24=0.255 m/s): deeper
correction minimizes visitation-weighted val_loss by overfitting the ~99.7% easy far-field while
REGRESSING the rare-state braking reflex toward the teacher's confident high-speed mean.
**Root cause = COVERAGE GAP**: δ=0.04 student rollouts never *manufacture* the conflict tail, so
correction-DEPTH (revisiting the student's own δ=0.04 states) cannot reach it. By contrast
correction-STRENGTH (d07, the champion) reweights the teacher signal *on-distribution* and CAN move the
action law. The two live negatives triangulate: **the lever must change WHICH states the student is
corrected on, not how many times or how hard on the same benign visitation.**

## Prior websearch reports for this stream

- **Batch 4** (`websearches/d10/batch_4/report.md`): established that **reward-shaping is a confirmed
  dead end** for d10 (HRL lit arXiv 1912.02368 — a frozen low-level controller structurally caps
  high-level performance; the ~9 m/s² decel ceiling is a fixed morphology property). Pivoted to the
  distillation champion. kkanbu's named knob was the teacher's **privileged-obs CONTENT / density
  coverage**, dialing the privileged signal toward a **latent/representation-matching** target
  ("Driving Beyond Privilege", arXiv 2512.04279 — distilling the teacher REPRESENTATION beats direct
  dense reward-shaping OOD; excess privileged content can HURT). d10-B4 instead swept correction-DEPTH
  as the cheapest existing-scalar probe of that line — and it came back null (above).

## The legality tension d10-B5 must resolve (surface to kkanbu explicitly)

B4's part-7 proposes the next lever: **run DAgger student rollouts at elevated/mixed density
(δ≈0.12–0.16) so the buffer contains the conflict states; sweep rollout-density.** BUT program.md §5
(lines 358-361) is an immutable: *"Training distribution is fixed throughout training (no curriculum
learning). The training-time obstacle density (δ=0.04) … must not vary across training steps within a
single run."* Training exposure to δ>0.04 states is **exactly the violation class that halted Round 4**.
So B5 must decide: (a) is elevated-density DAgger rollout-collection a §5 violation? and (b) if so, what
is a **LEGAL** way to attack the coverage gap while every training rollout stays at δ=0.04?

## Known open questions

1. Is there a published, principled way to raise visitation of the rare high-closing/low-clearance tail
   **without changing the training obstacle density** — e.g. importance-reweighting / prioritized replay
   of the rare tail states inside δ=0.04 rollouts?
2. Can conflict states be **synthesized/derived from the canonical δ=0.04 data** (derived datasets are
   legal) — geometric augmentation, teacher-side adversarial obstacle placement *within* the δ=0.04
   budget — to manufacture the tail on-distribution?
3. Which of these maps to an **existing tunable scalar** of the DAgger champion recipe (no new
   loss/module/architecture) rather than a new mechanism?
4. Verification: the promoted tool `coverage_gap_clearance_closingspeed_histogram.py` can check whether
   any candidate actually lifts tail visitation off the 0.18% floor.
