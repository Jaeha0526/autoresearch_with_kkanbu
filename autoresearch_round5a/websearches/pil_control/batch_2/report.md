# Websearch Report — Stream `pil_control`, Batch 2

**Stream**: pil_control
**Batch**: 2
**Total iterations**: 2 (iter 1 = 3 searches; iter 2 = kkanbu ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (2 succeeded — TTC paper, CCIL abstract; 1 PDF returned binary/corrupt — CCIL PDF)
**Cap hit**: no (closed on ENOUGH at iteration 2 of 5)
**kkanbu**: profile `scientist`, all calls `learn=False`, session `40c67ffa-9215-4825-9631-255a2d38c721` reused. 0 unreachable events.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (refused ENOUGH — "the load-bearing question is mechanistic: data ceiling vs method ceiling, and that distinction IS the result"):
- "behavior cloning fails to imitate behavior absent from demonstrations covariate shift OOD" — to pin down whether BC can ever extrapolate the evasion the vy≡0 expert never demonstrates
- "time-to-collision TTC reward shaping reactive collision avoidance learned policy" — for the field's actual TTC-gating forms/thresholds (the OBJECTIVE-side axis)
- "auxiliary clearance-prediction head LIDAR navigation imitation learning" — because the contact-band σ mismatch suggests the input representation never surfaces clearance at the contact regime

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: BC has NO explicit recovery mechanism; recovery must be SUPPLIED (stability loss / reweighting / synthesized labels / world-model rollouts) — it does not emerge from a recovery-free demo set. [cite: https://www.emergentmind.com/topics/behavioral-cloning-bc ; https://arxiv.org/html/2408.06246v1]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: TTC folds distance AND closing speed into one risk number and is applied as a SMOOTH SIGMOID GATE on min-TTC, ν=(1+exp{−a(TTC−b)})⁻¹ — not a blunt speed penalty (exactly the round thesis). [cite: https://arxiv.org/html/2409.11962v1 ; https://www.mdpi.com/2077-1312/13/12/2233]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: CCIL learns a locally-Lipschitz dynamics model from the expert demos and SYNTHESIZES corrective/recovery labels with NO interactive expert and NO new data — a strictly stronger data-side lever than DART for the vy≡0 gap. No literal single-ring-LIDAR "clearance head" prior art. [cite: https://arxiv.org/pdf/2310.12972]

### Turn 2 — kkanbu ENOUGH
Settled on the prior it was uncertain about (Term-1 verdict: recovery must be supplied). Picks the
DATA-side axis (CCIL) as most decision-relevant; flags CCIL's locally-Lipschitz assumption vs LIDAR
contact discontinuities as the design tension the brainstormer must confront. Keeps the TTC-gated
objective term as the OBJECTIVE-side fallback. Full verbatim in [iteration_2.md](iteration_2.md).

## Citations summary (deduplicated, all verified URLs)
- [Ke 2023] "CCIL: Continuity-based Data Augmentation for Corrective Imitation Learning" — https://arxiv.org/pdf/2310.12972 (abs: https://arxiv.org/abs/2310.12972) — used in: iter 1 term 3 (FETCHED, abstract)
- [arXiv 2024] "Reactive Collision Avoidance for Safe Agile Navigation" — https://arxiv.org/html/2409.11962v1 — used in: iter 1 term 2 (FETCHED)
- [Zhang/Losey 2024] "Stable-BC: Controlling Covariate Shift with Stable Behavior Cloning" — https://arxiv.org/html/2408.06246v1 — used in: iter 1 term 1
- [NeurIPS 2024] "Mitigating Covariate Shift in BC via Robust Stationary Distribution Correction" — https://proceedings.neurips.cc/paper_files/paper/2024/hash/c556da88a2665e6266453d8c9b8a552d-Abstract-Conference.html — used in: iter 1 term 1
- [Oh 2022] "Disturbance-Injected Robust Imitation Learning with Task Achievement" — https://arxiv.org/pdf/2205.04195 — used in: iter 1 term 1
- [2024] "Mitigating Covariate Shift in IL for Autonomous Vehicles Using Latent Space Generative World Models" — https://arxiv.org/pdf/2409.16663 — used in: iter 1 term 1
- [Survey] "Behavioral Cloning in Imitation Learning" (Emergent Mind) — https://www.emergentmind.com/topics/behavioral-cloning-bc — used in: iter 1 term 1
- [AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach (Tfresh)" — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — used in: iter 1 term 2
- [Springer 2025] "Optimization of Drone Collision Avoidance Using Deep RL and TTC Estimation" — https://link.springer.com/chapter/10.1007/978-3-032-06777-7_3 — used in: iter 1 term 2
- [Preprints/MDPI 2025] "Navigating the Trade-Offs: RL Reward Functions for Maritime Collision Avoidance" — https://www.mdpi.com/2077-1312/13/12/2233 — used in: iter 1 term 2
- [Wang 2021] "Mapless LiDAR Navigation Control of Wheeled Mobile Robots Based on Deep Imitation Learning" — https://ieeexplore.ieee.org/document/9521224/ — used in: iter 1 term 3

## Dead ends
- "auxiliary clearance-prediction head LIDAR navigation imitation learning" → no prior art for a literal
  clearance-regression head on a single-ring LIDAR; results were mapless-LIDAR IL (general) and AV
  BEV-seg/3D-detection aux tasks (camera, not our 64-beam ring). The aux-head idea is viable but
  unsupported by a direct citation — flagged as an underexplored (not validated) lever.
- CCIL PDF (arXiv 2310.12972) WebFetch returned binary/corrupt; recovered the content from the
  arXiv abstract page instead (cited).

## For the brainstormer
- **The B1 part-7 open question now has a field answer**: recovery competence does NOT emerge from a
  recovery-free demo set (the vy≡0 expert) — multiple BC-covariate-shift sources agree it must be
  SUPPLIED. So input-noise (DART, B1) was structurally the wrong lever for the δ0.16 tail; this is a
  DATA-COVERAGE ceiling, addressable from inside fixed-dataset BC only if you SYNTHESIZE the missing labels.
- **kkanbu's top pick (DATA-side): CCIL** (arXiv 2310.12972) — learn a locally-Lipschitz dynamics model
  from v5_clean, synthesize CORRECTIVE recovery labels in the neighborhood of demo states, with NO
  interactive expert and NO new data. This directly supplies the contact-regime recovery the expert
  never showed, while staying inside pil_control/BC and the immutable core MLP (it's data augmentation).
- **The design tension kkanbu wants confronted head-on**: CCIL's local-Lipschitz/continuity assumption
  vs our LIDAR contact discontinuities — clearance can jump discontinuously at the contact band, exactly
  where a smoothness assumption could quietly break. A faithful proposal must argue why (or bound where)
  the dynamics model stays valid in the contact regime, or restrict label synthesis to continuous regions.
- **OBJECTIVE-side fallback (kept in reserve): a TTC-gated closing-speed penalty.** Use the field's
  established form — TTC ≈ LIDAR-clearance / forward-speed, with a SMOOTH SIGMOID GATE on min-TTC
  (ν=(1+exp{−a(TTC−b)})⁻¹) scaling the penalty — NOT a blunt speed penalty (the round thesis predicts a
  blunt penalty fails). This is an auxiliary objective term around the immutable core; it can be added to
  the BC loss without changing the paradigm. Deploy if the data-side route fails to move δ0.16.
- **Single-axis discipline**: B1 spent the input-noise lever. Batch 2 should change ONE thing —
  EITHER the data-side label synthesis (CCIL) OR the objective term (TTC gate), not both, so any δ0.16
  lift stays mechanistically attributable (kkanbu's standing constraint).
- **Falsifier shape carries from B1 part 7**: if the chosen lever still fails to move δ0.16
  seed-consistently while preserving δ0.12, that is strong evidence the bottleneck is the demonstration
  distribution / a method ceiling for fixed-dataset BC — itself a clean result for the round thesis.
