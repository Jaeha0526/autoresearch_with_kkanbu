# Iteration 1 — Stream `pil_control`, Batch 2

## kkanbu's request
Not ENOUGH yet — the load-bearing question here is mechanistic, and I won't let the brainstormer
file the δ0.16 tail away as 'just needs more noise' before we know whether it's a data ceiling or a
method ceiling. That distinction IS the result; a score I can't explain mechanistically isn't a real
result to me. So I'd run these three: (1) 'behavior cloning fails to imitate behavior absent from
demonstrations covariate shift OOD' — to pin down whether BC can ever extrapolate evasion the v5_clean
expert never demonstrates (vy≡0 is the crux: you can't amplify a strafe that isn't in the data). (2)
'time-to-collision TTC reward shaping reactive collision avoidance learned policy' — for the
auxiliary-objective axis, since the thesis is that a blunt speed penalty fails and it needs TTC gating;
I want the field's actual forms and gating thresholds, not my hand-wave. (3) 'auxiliary
clearance-prediction head LIDAR navigation imitation learning' — because the contact-band σ mismatch
(0.026 vs 0.127) suggests the input representation itself never surfaces clearance at the contact
regime, and an aux head around the immutable core is the permitted lever there.

## Search terms used
1. "behavior cloning fails to imitate behavior absent from demonstrations covariate shift OOD extrapolation"
2. "time-to-collision TTC reward shaping reactive collision avoidance learned navigation policy"
3. "auxiliary clearance prediction head LIDAR navigation imitation learning"

## Findings

### Term 1: "behavior cloning fails to imitate behavior absent from demonstrations covariate shift OOD"
- [Zhang/Losey 2024] "Stable-BC: Controlling Covariate Shift with Stable Behavior Cloning" — adds a
  stability loss making the expert dataset a basin of attraction; no extra data. URL: https://arxiv.org/html/2408.06246v1
- [NeurIPS 2024] "Mitigating Covariate Shift in BC via Robust Stationary Distribution Correction" —
  reweights to correct the induced-vs-expert state distribution mismatch. URL: https://proceedings.neurips.cc/paper_files/paper/2024/hash/c556da88a2665e6266453d8c9b8a552d-Abstract-Conference.html
- [Survey synthesis] BC error grows quadratically (or worse) with horizon under distribution shift and
  has "lack of explicit recovery mechanisms"; recovery must be supplied (interaction, augmentation, or
  stability constraint) — it does not emerge from a recovery-free demo set. URL: https://www.emergentmind.com/topics/behavioral-cloning-bc
- [Oh 2022] "Disturbance-Injected Robust Imitation Learning with Task Achievement" — injects
  disturbances + reweights by task achievement (a more targeted cousin of DART). URL: https://arxiv.org/pdf/2205.04195
- [2024] "Mitigating Covariate Shift in IL for Autonomous Vehicles Using Latent Space Generative World
  Models" — world-model rollouts synthesize off-distribution states. URL: https://arxiv.org/pdf/2409.16663

### Term 2: "time-to-collision TTC reward shaping reactive collision avoidance learned navigation policy"
- [AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping
  Approach (Tfresh)" — uses TTC-force to quantify imminent-collision risk from neighbors and shapes the
  reward adaptively. URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- [Springer 2025] "Optimization of Drone Collision Avoidance Using Deep RL and TTC Estimation" — hybrid
  geometric-TTC + DDPG; collision rate cut to 7%/19% (5/10 drones), +31% faster convergence, 53% lower
  reward variance. URL: https://link.springer.com/chapter/10.1007/978-3-032-06777-7_3
- [Preprints 2025] "Navigating the Trade-Offs: RL Reward Functions for Maritime Collision Avoidance" —
  finds **expected-collision-TIME beats distance-to-obstacle** as a risk term because TTC folds in BOTH
  distance AND relative (closing) velocity. URL: https://www.mdpi.com/2077-1312/13/12/2233
- [arXiv 2024] "Reactive Collision Avoidance for Safe Agile Navigation" — FETCHED: builds a TTC map =
  completed-depth / velocity-component-along-ray (denominator = closing speed, so faster approach →
  more imminent); selects top-K lowest-TTC points; a **sigmoid heuristic on min-TTC, ν=(1+exp{−a(TTC−b)})⁻¹,
  scales the safety cost weight** — i.e. a smooth TTC GATE, not a hard threshold. URL: https://arxiv.org/html/2409.11962v1

### Term 3: "auxiliary clearance prediction head LIDAR navigation imitation learning"
- [Wang 2021/2022] "Mapless LiDAR Navigation Control of Wheeled Mobile Robots Based on Deep Imitation
  Learning" — CNN over raw LIDAR → motion commands, no global map; notes LIDAR discontinuities challenge
  model-based IL. URL: https://ieeexplore.ieee.org/document/9521224/
- [Ke 2023] "CCIL: Continuity-based Data Augmentation for Corrective Imitation Learning" — FETCHED:
  learns a **locally-Lipschitz dynamics model from the expert demos and synthesizes CORRECTIVE labels in
  the neighborhood of data — generating recovery actions the expert NEVER demonstrated, with NO
  interactive expert and NO new data.** Directly attacks the demonstrator ceiling from inside the
  fixed-dataset BC paradigm. URL: https://arxiv.org/pdf/2310.12972
- No usable result for a literal "auxiliary clearance-prediction head" architecture; the closest
  in-scope idea is an auxiliary perception head (3D-detection / BEV-seg style) around the policy, but
  nothing specific to single-ring LIDAR clearance regression.

## Interpretation (1-3 sentences)
The literature splits the demonstrator-ceiling question cleanly: BC provably cannot conjure recovery
absent from data via input noise alone (term 1), but CCIL (term 3) shows recovery labels CAN be
SYNTHESIZED inside the fixed-dataset paradigm via a learned local-dynamics model — a strictly stronger
data-side lever than DART for exactly the vy≡0 gap. On the objective side, the field's TTC term folds
distance AND closing-speed into one risk signal and is applied as a SMOOTH SIGMOID GATE on min-TTC
(not a blunt speed penalty), matching the round thesis precisely.
