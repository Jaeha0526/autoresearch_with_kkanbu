# Iteration 1 — Stream `pil_trajectory`, Batch 5

## kkanbu's request
(session cfd803fa-a730-4ffb-913b-814a77568973, turn 1, learn=False; did NOT return ENOUGH)

Verbatim: "Three terms, mapped one-to-one onto the three open questions, because
the whole point here is that the LABEL is the arbitrary thing and I want to
ground the relabel-vs-reweight distinction properly — reweighting is already
proven dead in this stream, so I won't waste a slot re-litigating it. (1)
\"label correction behavioral cloning arbitrary expert supervision geometry-aware
target relabeling\" — I want to know whether relabeling a BC target that is
arbitrary w.r.t. local geometry is a recognized fix, distinct from loss
reweighting, because that's the exact defect the forward-pass probes isolated.
(2) \"minimum clearance waypoint target LIDAR ring local goal reachability
obstacle avoidance no map\" — for how you derive the 88%-learnable
clearance-optimal offset straight from the ring, since the immutable is
LIDAR-only, no privileged obstacle map. (3) \"pure pursuit obstacle avoidance
dynamic window trajectory reroute learned waypoint composition\" — for precedent
on composing an inference-time geometric reroute with a learned waypoint head,
which is exactly the diagnostic ceiling I want to stage. That third one is the
diagnostic decoupler: if relabel plus reroute drops frac_sensed_but_committed,
the label was the whole defect; if it stays pinned near 1.0, the frozen
forward-committed core is the real ceiling and the lever moves up-plan. I'd keep
all three orthogonal so each search resolves one open question cleanly rather
than smearing them."

(graph confidence 0.817; llm_confidence 0.62; flagged=false)

## Search terms used
1. "label correction behavioral cloning arbitrary expert supervision geometry-aware target relabeling"
2. "minimum clearance waypoint target LIDAR ring local goal reachability obstacle avoidance no map"
3. "pure pursuit obstacle avoidance dynamic window trajectory reroute learned waypoint composition"

## Findings

### Term 1: label correction / target relabeling in BC (vs loss reweighting)
- [Ke et al. 2024] "Data Efficient Behavior Cloning for Fine Manipulation via
  Continuity-based Corrective Labels" (CCIL) — generates corrective labels via a
  learned locally-continuous DYNAMICS MODEL that steers the agent back toward
  expert states; label-FILTERING on model error selectively applies them. This
  is target CORRECTION, not loss reweighting — but it targets covariate shift /
  compounding error, NOT an intrinsically-arbitrary expert label. URL: https://arxiv.org/abs/2405.19307
- [CLIC] "From Action Labels to Sets: Rethinking Action Supervision for
  Imitation Learning from Corrective Feedback" — reframes the supervision target
  as a SET of semantically-equivalent acceptable actions and places probability
  mass over the set, instead of matching one arbitrary demonstrated action. It
  explicitly "aligns with task geometry rather than arbitrary demonstration
  choices" — the closest field precedent to our exact defect (expert-lateral
  label arbitrary w.r.t. clearance). URL: https://arxiv.org/pdf/2502.07645
- [Ding et al. 2019] "Goal-conditioned Imitation Learning" + [Eysenbach et al.
  2020] "Rewriting History with Inverse RL (hindsight relabeling)" — hindsight
  relabeling of the TARGET/goal is a recognized supervision-correction family
  (distinct from reweighting). URLs: https://arxiv.org/pdf/1906.05838 , https://arxiv.org/pdf/2002.11089
- [Wang & Fazlyab 2023] "Improving Behavioural Cloning with Positive Unlabeled
  Learning" — treats non-expert data as PU labels; another target-treatment (not
  loss-weight) lever. URL: https://arxiv.org/html/2301.11734.pdf

### Term 2: min-clearance / reachability local goal from a LIDAR ring (no map)
- [Wang et al. 2020] "A real-time multi-constraints obstacle avoidance method
  using LiDAR" — cost function over the LiDAR scan (current pose + collision-free
  space + goal position) picks a local goal; divides the scan into SECTORS,
  free-space sectors define admissible headings. (WebFetch could not parse the
  PDF; taxonomy from the search abstract.) URL: https://arxiv.org/pdf/2006.00142
- [Sánchez-Ibáñez et al. 2021] "OpenStreetMap-based Autonomous Navigation With
  LiDAR Naive-Valley-Path Obstacle Avoidance" — the "valley" (widest LiDAR gap)
  IS the max-clearance local heading; a gap-following / min-clearance-margin
  target derived straight from the ring, no obstacle map. URL: https://arxiv.org/html/2108.09117v5
- Sector/gap-following (VFH / follow-the-gap lineage) is the standard recipe for
  a clearance-optimal LIDAR local goal — directly supports deriving the
  88%-learnable ring-clearance target as a DERIVED relabel from canonical LIDAR.

### Term 3: inference-time reroute composed with pure-pursuit / learned waypoints
- [DWPP 2026] "Dynamic Window Pure Pursuit Considering Velocity and Acceleration
  Constraints" — reformulates PP in velocity space so the chosen command is
  inside a dynamic window of velocities on which the robot can STOP SAFELY.
  BRAKE-capable path tracking — but it is a tracker, NOT a separate avoidance
  layer (inherits RPP's proximity heuristic). Directly relevant to the
  "can a lateral head express a brake?" ceiling question. URL: https://arxiv.org/html/2601.15006
- [Macenski et al. 2023] "Regulated Pure Pursuit for Robot Path Tracking" (Nav2
  RPP) — regulates PP linear velocity down on high curvature AND on proximity to
  obstacles (a clearance-driven SPEED reduction = the geometric brake). The
  canonical inference-time "slow near obstacles" layer to compose over a waypoint
  head. URLs: https://docs.nav2.org/configuration/packages/configuring-regulated-pp.html , https://www.researchgate.net/publication/371176216_Regulated_Pure_Pursuit_for_Robot_Path_Tracking
- [MathWorks] "Path Following with Obstacle Avoidance" + [Duckietown] adaptive
  pure-pursuit — an enhanced PP dynamically adjusts its target to select a
  collision-free path at each step: precedent for the inference-time geometric
  reroute staged over a fixed waypoint follower. URLs: https://www.mathworks.com/help/nav/ug/path-following-with-obstacle-avoidance-in-simulink.html , https://duckietown.com/pure-pursuit-lane-following-with-obstacle-avoidance/

## Interpretation (2-3 sentences)
The relabel-vs-reweight distinction is well-grounded: CLIC (set-valued targets)
is the closest precedent to our exact defect (an expert label arbitrary w.r.t.
clearance), and hindsight/goal-conditioned relabeling confirms target correction
is a recognized family distinct from loss reweighting. The clearance-optimal
LIDAR target is derivable from the ring via VFH/follow-the-gap (valley = max
clearance), supporting the DERIVED relabel as legal-in-kind. For the diagnostic
ceiling, Regulated Pure Pursuit (clearance-driven speed regulation) and DWPP
(safe-stop velocity window) are the precedents for an inference-time brake/reroute
layer — and crucially they show the BRAKE lives in the pure-pursuit velocity
stage, which sharpens kkanbu's up-plan question (a lateral-only waypoint nudge
may be structurally unable to express the brake).
