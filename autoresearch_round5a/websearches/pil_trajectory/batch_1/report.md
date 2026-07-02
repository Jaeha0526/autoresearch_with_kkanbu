# Websearch Report — Stream `pil_trajectory`, Batch 1

**Stream**: pil_trajectory
**Batch**: 1
**Total iterations**: 1
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 (2 attempted; both redirected to unloaded context-mode tools)
**Cap hit**: no (kkanbu returned ENOUGH on turn 1)

## Conversation trace with kkanbu

### Turn 1 — kkanbu returned `ENOUGH`
kkanbu judged the mechanism already legible and did NOT request a search before
deciding. It proposed the experiment direction directly (see `iteration_1.md` for the
verbatim closing statement) and then *offered* three grounding terms "if you still want
search terms to ground this against published mechanism." I ran those three once to give
the brainstormer real citations; no further kkanbu turn was taken.

**kkanbu's grounding terms (run as a single grounding pass)**:
- action history observation behavior cloning navigation oscillation symmetric obstacle
- pure pursuit lookahead distance tuning cluttered obstacle avoidance smoothness reactivity
- waypoint vs velocity action representation imitation learning local planner dense

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: a memoryless policy under ambiguous/symmetric choices oscillates
    ("decision paralysis"); the published fix is an action-history module — corroborates
    the MAF/oscillation diagnosis and the action_history_len>0 lever. [cite: https://arxiv.org/pdf/2506.16623]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: lookahead distance is pure pursuit's single, "very sensitive" knob;
    larger = smoother/less reactive, smaller = reactive/more oscillatory; regulated PP
    slows near obstacles and scales lookahead by velocity. [cite: https://docs.nav2.org/configuration/packages/configuring-regulated-pp.html]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: hybrid IL action spaces use sparse waypoints for long range but DENSE
    per-timestep actions "when precision or reactivity is required" — a published reason
    pure-waypoint trajectory mode can underperform velocity mode in clutter. [cite: https://arxiv.org/html/2412.05426v1]

## Citations summary
- [Anonymous 2025] "History-Augmented Vision-Language Models for Frontier-Based Zero-Shot Object Navigation" — https://arxiv.org/pdf/2506.16623 — used in: iteration_1 Term 1
- [J. Neurophysiol. 2002] "Controlling the Statistics of Action: Obstacle Avoidance" — https://journals.physiology.org/doi/full/10.1152/jn.2002.87.5.2434 — used in: iteration_1 Term 1
- [Nav2/ROS] "Regulated Pure Pursuit Controller (Nav2 docs)" — https://docs.nav2.org/configuration/packages/configuring-regulated-pp.html — used in: iteration_1 Term 2
- [ICAR 2021] "Adaptive Look-ahead distance for Pure Pursuit Controller with Deep Reinforcement Learning" — https://dl.acm.org/doi/10.1145/3478586.3478600 — used in: iteration_1 Term 2
- [Anonymous 2024] "What's the Move? Hybrid Imitation Learning via Salient Points (Sphinx)" — https://arxiv.org/html/2412.05426v1 — used in: iteration_1 Term 3
- [Kim et al. 2022, RA-L] "Learning Forward Dynamics Model and Informed Trajectory Sampler for Safe Quadruped Navigation" — https://arxiv.org/pdf/2204.08647 — used in: iteration_1 Term 3

## Dead ends
- WebFetch deepening of the Nav2 doc and the Sphinx paper was redirected to
  context-mode tools not loaded in this harness, so no full-text deepening was possible.
  Not a content dead end — the WebSearch summaries carried sufficient grounded signal.
- No high-quality *quadruped-specific* paper directly comparing waypoint vs velocity BC
  heads at matched density surfaced; the closest analogues are manipulation-IL (Sphinx)
  and trajectory-sampling quadruped nav (Kim 2022). The matched-head comparison remains
  the project's own open question.

## For the brainstormer
- **kkanbu pre-committed to a direction without needing a search** (returned ENOUGH
  turn 1): the cheapest high-value lever is **`action_history_len` k > 0** (start k=1,
  consider k=2), targeting the dominant weighted tiers (densities 0.08/0.12/0.16) where
  the 63.39 composite actually lives. This directly attacks the diagnosed commitment/
  oscillation failure, and published work (arXiv 2506.16623) independently confirms
  action history as the cure for memoryless decision-oscillation.
- **Confound caveat (from B0 card, not kkanbu):** the batch-0 anchor is k=0/66D and the
  card explicitly asks batch-1 to *also* run at k=0 so the obs-dim change isn't a silent
  confound. Reconcile with kkanbu's k>0 instinct — e.g. propose k=0 as the controlled
  baseline arm and k=1 as the treatment, or hold the brainstormer to a single clean
  single-axis mutation. Flag this tension explicitly.
- **Pair with a `lookahead_index` sweep** (kkanbu's second lever): lookahead is pure
  pursuit's one "very sensitive" smoothness-vs-reactivity knob (Nav2 regulated-PP docs;
  ICAR 2021 adaptive-lookahead). Smaller = more reactive but oscillation-prone; consider
  velocity-/clutter-regulated lookahead. NOTE the R5 known confound: trajectory EVAL uses
  `lookahead_index=5` while training config used 1 — keep train/eval lookahead consistent
  and attributable.
- **Hold the invariants:** `trajectory_scale=5.0` and core MLP `[512,256,128]` are fixed
  (program.md §12.5, §5). Permitted optimization-only levers if a tie-breaker is needed:
  lr schedule (B0 is constant — cosine/warmup is a cheap, attributable add), batch size,
  early-stopping patience.
- **Deeper anomaly to keep live, not file away:** why trajectory mode underperforms
  velocity mode at high density. Published analogue (Sphinx, arXiv 2412.05426): pure
  sparse-waypoint actions trade away the per-timestep reactivity dense clutter needs. If
  action-history alone does NOT recover the dense tiers, that resistance is the real
  signal — the inspiration likely lives in the waypoint-action reactivity gap, not in
  more tuning.
