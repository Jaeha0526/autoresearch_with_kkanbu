# summary_so_far — stream `pil_control`, batch 2

## Current state relevant to this stream

**Anchor (number to beat).** `state/anchors/pil_control.json`: `composite_weighted` = **78.72**
(WEIGHTED, weights [1,1,1,1.5,2,2.5] / 9.0, per program.md §2; each density's central
tendency is the mean per ADR 0003). Single-seed (2024), non-provisional, obs_dim 66 (k=0).
Per-density success: δ0.01:99 | δ0.02:98 | δ0.04:92 | δ0.08:83 | **δ0.12:70** | **δ0.16:62**.
ID cells near-saturated; failure concentrates in the OOD high-density tail (the heaviest
weights). Any composite claim inside the anchor band is seed noise, not improvement.

**B1 result (COMPLETE) — what we just learned** (`experiment_cards/pil_control/batch_1/B1.json`).
B1 = DART-style per-feature Gaussian input-noise augmentation (σ_rel=0.10) on the fixed
v5_clean 66D dataset, single mutation off B0. 3-seed composite **79.96 ± 2.47** (CI [76.89,
81.83]); Δ vs anchor +1.24 but **CI OVERLAPS the anchor** → not statistically distinguishable.
Lift came from the δ0.12 shoulder (+4.3, seed-consistent) and mid-band (δ0.04 +3.7, δ0.08 +1.7),
**NOT** the heaviest cell: **δ0.16 flat-to-down (60.7 vs 62, seeds 51/64/67 — variance wash)**.

**Dominant failure mechanism for this stream** (B1 parts 6-7).
The δ0.16 tail is **collision-dominated** (28-41% collision, ≤8% timeout; 0% falls everywhere).
collision_reaction_geometry: the policy drives into impact at preVx ~0.82 with **near-zero braking**
and straight-in trajectories — a reactivity/closing-speed deficit, not detection latency. The expert
demonstrator has **vy ≡ 0** (steers via vyaw only, never strafes), so there is **no lateral-evasion
behavior in the data** for any augmentation to amplify at the contact regime. DART's per-beam σ
(~0.026) is an order of magnitude smaller than the contact-band LIDAR width (~0.127), so the noise
only reshaped the data-dense mid-range (60% of demo states) the demos already cover — a coverage-window
effect, not a density-invariant circuit. Jacobian probe: DART STEEPENED mid-range braking sensitivity
but FLATTENED the contact regime.

## B1 part-7 open question (the real thread)
Is the δ0.16 tail an **imitation-DATA ceiling** (the expert can't show what it doesn't do —
vy≡0, never brakes hard) or a **METHOD ceiling** (BC can't be made to extrapolate evasion the
demos lack)? This cuts straight to the round thesis (when imitation suffices vs when you need learning).
kkanbu's stated next single-axis options: (a) **σ matched to the contact-band width ~0.127** (not
0.026) so the perturbation actually lands in the contact regime — isolates "was it just the wrong σ";
(b) if that fails, **leave the fixed-BC-dataset axis** — a correction signal (DAgger-family) or an
**objective term penalizing carried closing-speed at short range (TTC-gated)**, since no input noise
can amplify an evasion the expert never performed.

## Round thesis context (team-lead)
The δ0.16 tail needs clearance-awareness + forward-/closing-speed control; a blunt speed penalty
fails → needs TTC (time-to-collision) gating. pil_control is a BC student whose specific bottleneck
is the demonstrator ceiling (expert vy≡0, never brakes hard). Current champion across streams: d07-B1 = 87.28.

## Relevant prior websearch (batch_1, `websearches/pil_control/batch_1/report.md`)
Covered: DART [Laskey 2017], Stable-BC [2024 arXiv 2408.06246], robust stationary-distribution
correction [NeurIPS 2024], causal confusion [de Haan 2019], copycat [Wen 2020], LIDAR attention.
B1 implemented the DART lever; it is now spent for the tail. NOT yet covered: contact-band/large-σ
noise scheduling, **DAgger / interactive correction for BC**, closing-speed / **TTC-gated objective
terms** in learned navigation, and the **imitation-data-ceiling vs method-ceiling** diagnostic framing.

## Known open questions for batch 2
1. Can matched-σ (contact-band-scale) input noise move δ0.16, or is large input noise on a vy≡0
   dataset structurally incapable (degrades ID)?
2. DAgger / interactive expert correction as the minimal departure from fixed-dataset BC — does it
   supply the missing contact-regime recovery the static demos lack?
3. TTC-gated / closing-speed objective terms added to the BC loss (auxiliary, core MLP fixed) — prior
   art on penalizing closing speed at short range in learned navigation.
4. Diagnostics that distinguish a data ceiling from a method ceiling for a BC policy.
