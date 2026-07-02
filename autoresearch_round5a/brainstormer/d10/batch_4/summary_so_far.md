# Summary So Far — Brainstormer, Stream `d10`, Batch 4

## 1. This stream-batch's websearch findings
(`autoresearch_round5a/websearches/d10/batch_4/report.md`)
- **Reward-shaping is a CONFIRMED dead-end for d10.** HRL literature (arXiv 1912.02368) backs B3's pivot: a truly frozen low-level controller structurally caps high-level performance, so no high-level penalty closes the δ0.16 tail; the ~9 m/s² decel ceiling is a fixed morphology/actuation property (no borrowable legged constant). Stop searching the penalty geometry.
- **PIVOT per §12.7: re-target the cross-stream CHAMPION = d07-B1 armA (87.28 ± 0.56).** The champion IS itself a privileged-teacher → LIDAR-student DAgger distillation, so re-targeting one of ITS existing knobs keeps d10 inside tuning-by-negation.
- **kkanbu's named knob (websearch):** the teacher's privileged-observation CONTENT / a representation-matching weight — "dial the privileged signal DOWN toward a latent/representation." Precedent "Driving Beyond Privilege" (arXiv 2512.04279): distilling the teacher's REPRESENTATION (not actions/values) beats dense reward-shaping OOD; EXCESS privileged content can hurt the student.
- **Falsifier (websearch, non-negotiable):** a density-coverage-FIXED control (hold teacher/DAgger training-density coverage byte-fixed while toggling the knob, so any δ0.16 lift is genuinely density-invariant, not a memorized union of densities) + two-sided δ-band guard (δ0.16 rises, NO δ0.12 giveback, NO δ0.01-0.08 regression) + FALL-RATE guard (a rescue that reappears as falls is fake — frozen controller can't absorb the brake).

## 2. Project conventions for this stream (program.md §5 + §12.7, verbatim)
- §5 tuning-by-negation: "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
- §12.7: "**Batch-1** tunes a fixed baseline paradigm assigned upfront ... **Later batches re-target the current champion** = the highest-composite `complete` card across all streams at brainstorm time (read from the maintainer's `index.md`). Tuning still touches only hyperparameters, so any champion — including a d08/d09 exotic — is a legal target (grind its hyperparameters, not its architecture)."
- §12.7: "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."
- §5 immutable #8: "Training distribution is fixed throughout training (no curriculum). ... Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
- **d10-B1** (entropy bump): ~83 composite. Reward-lever, flat vs unshaped pure_rl.
- **d10-B2** (hard-gated closing-speed penalty, 3-seed 84.30 ± 0.42): penalty REAL but UNTARGETED — at δ0.16 raising k drove collisions down but FALLS up, success flat ~68.
- **d10-B3** (smooth inverse-TTC braking penalty, 3-seed 83.26 ± 0.92): **FALSIFIED** on all OR-branches. δ0.16 +0.7 vs B2 (not +4), δ0.12 giveback -3.3, low-band regression, fall@0.16 8.3% > 5.7%. Mechanism: coverage-window SLIDE, not density-invariant lift. **Part 7 verdict: the reward-shaping lever is EXHAUSTED on this lineage** across three knobs (entropy / hard-gate / smooth-TTC); the bottleneck "is not in the reward." Part 7 explicitly names the next direction: "the cross-paradigm direction (the d07 teacher-distillation / density-invariant-encoding line) ... run as a clean control that holds density coverage fixed so I can tell a genuinely invariant circuit from a memorized union of densities." — This is exactly the B4 pivot.

## 4. Cross-stream R5 cards relevant to this stream (the champion + its tuning history)
The re-target = **d07-B1 armA = 87.28 ± 0.56** (3-seed complete; `index.md` Cross-Stream Champion). d07-B3 tau_1p5 = 93.28 is **single-seed only, NOT promoted** → 87.28 is the bar.

**CRITICAL — the actual d07-B1 armA recipe (from card build_notes), i.e. the EXISTING knob menu:**
- armA = **raw-75D-LIDAR DAgger distillation**: privileged_rl-B0 brax PPO teacher → LIDAR student on the immutable core MLP (512,256,128). Student returns raw 3D logits (tanh at action time). **Loss = pure BC on the teacher's actions over the DAgger buffer. There is NO representation-matching loss and NO aux head in armA.**
- DAgger hyperparameters (ALL builder-chosen, grounded in PIL prior-best): `rounds=8`, `rollout_envs=256`, `horizon=256`, `bc_steps/round=4000`, `batch=512`, `lr=1e-3 cosine warmup=1000`, `buffer_cap=600k`, `k=3 (75D, FORCED by teacher's 75D actor obs)`.
- DAgger mixing (β): **round 0 teacher-driven; rounds 1+ armA-student-driven**; single shared buffer; ALL rollouts at δ=0.04 (immutable #8 respected — no OOD rollouts).
- The APRL invariance/representation head was **armB** — it was **DECISIVELY FALSIFIED (Δ=−11.54, hurt by ~11.5 pts)** and is an **architectural** module → dead AND forbidden for d10.

**d07 tuning history (so d10-B4 doesn't duplicate):**
- **d07-B2**: tuned WHICH scene-motifs the buffer samples (coverage holdout) — a data/coverage axis.
- **d07-B3**: τ is an **inference-time** collision-cone filter wrapped on the FROZEN student (post-hoc, a new mechanism) — NOT a training knob, and forbidden for d10 (tuning-by-negation).

## 5. Reopen candidates in this stream
None (d10-B3 `reopen_candidate: false`; B1/B2 not flagged).

## 6. What is UNKNOWN — the question the slot must address
**THE CENTRAL TENSION (must be resolved before fixing the slot):** the websearch's literal named knob — a "representation-matching weight" / "dial privileged content down toward a latent" — **DOES NOT EXIST in the champion armA recipe.** armA distills the teacher's ACTIONS via pure BC; it has no representation-matching loss term and no aux head. The representation head was armB, which is (a) FALSIFIED and (b) an architectural change. Therefore, taken literally, the websearch knob would require **adding a new loss term or re-introducing the aux head → a NEW LOSS / NEW ARCHITECTURE, forbidden by §5 tuning-by-negation.**

So the open questions for kkanbu:
1. Which GENUINE existing sweepable scalar of armA's DAgger recipe best proxies the websearch's mechanism ("how much density-invariant on-policy correction vs memorized teacher-distribution")? Candidates that are real existing knobs: **DAgger correction depth `rounds`** (more on-policy iterations = more correction of the student's OWN induced state distribution = the coverage-vs-invariance lever), the **β teacher/student mixing schedule** (currently a hard switch), `bc_steps/round`, `buffer_cap`, lr schedule. None of these is a new loss or architecture.
2. How to instantiate the **density-coverage-FIXED control**: all DAgger rollouts stay at δ=0.04 (already true in armA per immutable #8); hold query budget / rollout_envs / horizon fixed across arms so any δ0.16 lift is attributable to the swept scalar, not broader coverage.
3. The two-sided δ-band guard + fall-rate guard thresholds (vs the champion's own per-density profile: δ0.16 armA = 74.3%, fall ≤1.3% at every density).

