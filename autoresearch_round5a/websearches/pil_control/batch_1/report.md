# Websearcher report — stream `pil_control`, batch 1

> Persisted by the orchestrator from the subagent's inline return (the subagent's own
> Write calls were intercepted by the context-mode PreToolUse hook). Status: PARTIAL
> (research complete; file persistence + WebFetch were the only failures).

**kkanbu**: profile `scientist`, all calls `learn=False`, session `327ac9dc-6a81-44d6-9b50-cb623f034268` reused. Iterations 2 | WebSearch calls 3 | WebFetch 0 (tool unavailable).

## Anchor to beat
`state/anchors/pil_control.json`: composite_weighted **78.72** (WEIGHTED, [1,1,1,1.5,2,2.5]/9.0), single_seed, NON-provisional, obs_dim 66 (k=0), seed 2024. Per-density: δ0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 | **0.12:70** | **0.16:62**. ID cells near-saturated; failure concentrates in the OOD high-density tail (heaviest weights) — improvement must lift δ=0.12/0.16.

## Findings (citations, all verified URLs)
- **[Laskey 2017] DART: Noise Injection for Robust Imitation Learning** — http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf (BAIR blog https://bair.berkeley.edu/blog/2017/10/26/dart/). Inject optimized noise into expert demos to approximate robot-policy error; ~62% gain over BC on grasping-in-clutter.
- **[2024] Stable-BC: Controlling Covariate Shift with Stable Behavior Cloning** — https://arxiv.org/html/2408.06246v1. Training-time stability regularizer, no extra data.
- **[NeurIPS 2024] Robust Stationary Distribution Correction for BC covariate shift** — https://proceedings.neurips.cc/paper_files/paper/2024/hash/c556da88a2665e6266453d8c9b8a552d-Abstract-Conference.html
- **[Spatiotemporal Attention 2023] Lidar-Based Robot Navigation in Dynamic Environments** — https://arxiv.org/pdf/2310.19670. Attention over LIDAR beams.
- **[de Haan 2019] Causal Confusion in Imitation Learning** — https://arxiv.org/abs/1905.11979. More info can HURT BC (non-causal predictor latches on spurious correlates).
- **[Wen 2020] Fighting Copycat Agents in BC from Observation Histories** — https://arxiv.org/abs/2010.14876. History → policy cheats by echoing its own prev action; fix = adversarially strip excess prev-action info.

## For the brainstormer (actionable signal)
1. **PRIMARY (kkanbu's preferred slot): no-new-data, training-time covariate-shift regularizer** on the standard V5 BC recipe — DART-style observation/input-noise augmentation on fixed `v5_clean.hdf5` and/or a Stable-BC stability regularizer. Cleanest fit to the single-density control; targets the compounding-error mechanism behind the δ=0.12/0.16 drop.
2. **PAIRED obs-side ablation: action-history k=0 vs k=1.** Copycat/causal-confusion literature + the R5 action-history copycat note. Cheap, mechanism-revealing. Keep k constant elsewhere so obs-dim change isn't a silent confound.
3. **Hold the LIDAR encoder (PointNet++/attention) FIXED this batch.** kkanbu de-prioritizes: a density-aware set encoder would let "the encoder handled density" explain any OOD lift, contaminating the single-density control.
4. **Mechanistic-explainability bar:** pair any winning intervention with a covariate-shift / copycat mechanism story. kkanbu wants full-text on Stable-BC before trusting that mechanism (WebFetch couldn't retrieve — flag for follow-up).
5. **Scoring:** anchor single-seed 78.72; batch-1 runs full 1+2 seeds. Weight the proposal toward lifting δ=0.12/0.16 (weights 2.0/2.5).

**kkanbu ENOUGH (verbatim, iter 2):** "The training-time levers (DART-style input noise, Stable-BC, the robust stationary-distribution correction) are exactly the slot I care about: they're no-new-data, training-scheme interventions... the route to the invariant circuit runs through the objective, not the dataset. The copycat finding is the second strongest because k=1 vs k=0 is a simple observation change... The PointNet++/attention encoder I hold at arm's length: I've fixed architecture under practical constraints precisely so that surviving density generalization can't be explained by 'the encoder handled it'... I'd just want full-text on Stable-BC before I trust the mechanism, since a score I can't explain mechanistically isn't a real result to me."
