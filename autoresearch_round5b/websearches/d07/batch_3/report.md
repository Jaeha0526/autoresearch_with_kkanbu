# d07 / batch_3 — websearcher report

> Persisted by the orchestrator from the websearcher's inline return (the background
> agent's Write to this path was permission-blocked; content is authoritative).
> Status: SUCCESS, 4 iterations, 11 WebSearch + 1 WebFetch (PDF unparsable), ENOUGH at iter 4.

## summary_so_far (d07 / batch 3)

**Stream**: d07 = PIL-Control/velocity-BC hybrid, `anchor_reference=['pil_control']`. Benchmark = `state/anchors/pil_control.json`: `composite_weighted = 78.72` (single-seed → meaningful-improvement floor is eval noise, ±0.3 pp with XLA-det flags / ~±1.4 pp without, not a seed CI). Anchor tail: δ0.12=70%, δ0.16=62%. Composite up-weights the δ0.12/0.16 OOD tail.

**Lineage (both prior batches falsified; loss-side + perception-side levers exhausted):**
- B1: same-scene consistency loss → −4.76; bought invariance by *desensitization* (halved LIDAR→command Jacobian, damped LIDAR→yaw 0.45×, killing the expert's sole evasive primitive) → 67% straight-in collisions.
- B2 (parts 6/7): d08-B2 global-attention head + §5-legal near-obstacle BC reweighting on the PIL-Control base. Falsified. Measured: (1) perception capacity transfers cleanly (LIDAR→yaw Jacobian ~28× as obstacles close) — NOT a perception failure; composite recovers to the ~70 B1/d08-B2 band; (2) reweighting too weak to bite (uniform clutter → ~1.2× near-frame over-representation); (3) decisively, the **A*/PIL-Control EXPERT has no evasive primitives** — `vy≡0` (no strafe), flat `vx` (no brake), only a 0.75-capped yaw. Re-weighting just re-fits the same non-evasive yaw-only repertoire.

**Failure mechanism carried in**: density-blind "commit-and-weave" yaw-only law; at high density the gap shrinks below what a non-braking/non-strafing weaver can thread → late collisions (path-frac ~0.95, success-clearance → 0.885 m, timeouts 2–3%). Round's δ0.16 collision-ceiling thesis: breaking it needs an **evasive primitive (brake/strafe/speed-modulation)** the demos lack.

**Mechanism-analyzer's B3 mandate**: route to the **EXPERT/DATA-GENERATION track**, not another BC-loss lever. Re-collect/augment the forest expert with a clearance-seeking controller that strafes/brakes near obstacles, then re-train the SAME confirmed `lidar_attention` BC student and re-run the six-density sweep.

**§5 legality frame**: §5 CAN-change explicitly permits "Data — regenerate for new observation or **expert variants** when an experiment explicitly requires it." The expert *controller* is not part of the env immutables. IMMUTABLE: env physics, obstacle-generation logic, six-density eval, frozen loco, (512,256,128) core, **training density fixed at δ=0.04 (no curriculum)**, **demo scale ~10k (not 10×)**. Action space is already 3D body-frame velocity `(vx,vy,vyaw)` → a strafe/brake expert is *representable* in the existing interface and student net.

**Open questions B3 must resolve**: (1) which expert/planner emits velocity-modulated + strafe + brake evasion cheaply at demo scale; (2) can the existing A* global path be kept with a local reactive layer added; (3) how IL generates demos containing evasive primitives and whether the student then acquires them; (4) feasibility/observability risk (does the frozen Go1 loco track lateral `vy`; can a LIDAR student imitate strafe).

## Iteration 1 — reactive controllers that emit strafe/brake velocity
- **DWA** searches velocity space directly; Global DWA applies to holonomic robots "capable of strafing," modulates translational speed by proximity → natural `vy`/brake expert. [Brock & Khatib 1999 https://khatib.stanford.edu/publications/pdfs/Brock_1999_ICRA.pdf ; Fox/Burgard/Thrun https://www.researchgate.net/publication/3344494]
- **VO/ORCA**: optimal collision-avoiding velocity for holonomic robot. [https://gamma.cs.unc.edu/ORCA/ ; https://arxiv.org/pdf/2102.13281]
- **TEB**: time-optimal local trajectory modulating speed + clearance. [https://github.com/rst-tu-dortmund/teb_local_planner ; https://www.mdpi.com/1424-8220/21/24/8312]

## Iteration 2 — clearance-aware global planning + APF + MPC expert
- **APF**: lateral repulsion + longitudinal speed reduction near obstacles → strafe+brake emerge from a reactive layer atop a global guide path. [https://www.emergentmind.com/topics/artificial-potential-field-apf ; https://link.springer.com/article/10.1007/s12555-022-0183-8]
- **Voronoi/clearance A***: redesign A* cost with a Voronoi field for maximal obstacle distance — near-drop-in upgrade of the current `boundary_safety_margin` A*. [https://arxiv.org/html/2201.12981 ; https://arxiv.org/html/2505.23197]
- **MPC-as-expert**: standard IL recipe; MPC generates smooth speed-modulated demos. [https://www.sciencedirect.com/science/article/abs/pii/S0921889023000209 ; https://www.sciencedirect.com/science/article/pii/S0921889025001137]

## Iteration 3 — how BC acquires evasive primitives; DAgger; quadruped feasibility
- **DAgger collision-recovery**: clean demos rarely include collisions → supplement with specialized collision-recovery data (≈25k step pairs). Mirrors d07's success-only gap. [https://arxiv.org/html/2303.00638v3 ; https://arxiv.org/pdf/2301.01348 ; https://arxiv.org/pdf/2309.02473]
- **Quadruped BC learns velocity changes** (braking) when the expert demonstrates them. [https://arxiv.org/pdf/2007.14290]
- **Holonomic legged nav**: hierarchical velocity-command → loco; lateral `vy` within joystick-velocity loco scope (verify vs frozen Go1JoystickFlatTerrain). [https://pmc.ncbi.nlm.nih.gov/articles/PMC10256005/]

## Iteration 4 — cheapest construction: hybrid global+local expert; DART
- **Hybrid global+local is the standard nav stack**: non-learned global planner → waypoints; local reactive controller emits the velocity command; reactive controllers used as IL experts. [https://arxiv.org/html/2506.02593v1 ; https://arxiv.org/html/2410.03066]
- **DART** (Laskey et al. 2017): inject optimized noise into the expert during collection → demonstrates recovery from perturbed near-obstacle states; off-policy, no student-in-the-loop, provably cuts covariate shift. Cheapest way to populate evasive/near-collision frames. [https://arxiv.org/abs/1703.09327 ; https://bair.berkeley.edu/blog/2017/10/26/dart/]

## Dead ends
- Holonomic strafing for *legged* robots specifically → mostly hierarchical jump/foothold work; `vy`-tracking feasibility must be checked against the actual frozen Go1JoystickFlatTerrain loco, not literature.
- Multi-agent/dynamic ORCA/VO/RVO → d07 obstacles are static; only the single-agent holonomic VO core (or DWA/APF) is needed.
- Hard-negative/counterfactual demo SYNTHESIS (BeyondDrive, CF-Driver) remains §5-suspect as a loss/data-synthesis trick; a legitimate reactive expert that genuinely avoids is a different, legal mechanism.

## For the brainstormer (actionable signal)
1. **The unlock is in the expert's velocity targets, not the loss.** B2 proved the student faithfully copies the expert's repertoire and the expert is yaw-only (`vy≡0`, flat `vx`). Breaking δ0.16 requires the re-collected demos to *contain* strafe (`vy≠0`) and/or brake (proximity-modulated `vx`). BC is support-bound — adding the primitive to data is necessary and (per quadruped-BC evidence) sufficient for the student to acquire it.
2. **Cheapest §5-legal build = keep A* global, add a local reactive layer emitting full `(vx,vy,vyaw)`.** Cheapest-first: **APF** (lateral repulsion + speed-reduction for free), **DWA** (velocity-space, holonomic, speed-modulating), VO/ORCA single-agent core, or TEB/MPC (heavier). Alternatively/additionally upgrade A* cost with a Voronoi/clearance field.
3. **Populate near-collision/evasive frames without curriculum or 10× data via DART noise injection** (off-policy, no student-in-loop) or collision-recovery DAgger (heavier). DART is the lower-complexity first cut.
4. **Hold everything else fixed**: re-train the *same confirmed* `lidar_attention` BC student, same ~10k scale, same δ=0.04 training density, same six-density eval. Single new variable = the expert controller. Clean test of the "evasive-primitive" thesis vs B1/B2.
5. **Pre-register two risks in `expected_falsification`**: (a) **loco feasibility** — verify the frozen Go1JoystickFlatTerrain loco tracks lateral `vy`; if it cannot strafe, fall back to proximity-modulated **braking** (`vx` reduction) as the primary primitive (unambiguously trackable). (b) **observability/covariate-shift** — a holonomic reactive expert may visit states the clean A* never did and emit actions weakly cued by 64-beam LIDAR; budget for the student possibly failing to imitate strafe even when demonstrated. Frame the win as δ0.12/0.16 tail success-lift / high-density collision-rate reduction vs the 78.72 anchor, with the brake-only variant as the safe fallback hypothesis.
