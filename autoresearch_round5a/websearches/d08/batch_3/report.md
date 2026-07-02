# Websearch Report — Stream `d08`, Batch 3

**Stream**: d08 (new / paradigm-discovery, ANCHORLESS — bar is the card's `expected_falsification`)
**Batch**: 3
**Total iterations**: 2 (turn 1 = 3 terms executed; turn 2 = kkanbu ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 2 successful (PSE blog; Peng 2026 PDF) + 1 failed (robomimic PDF > 10 MB size cap)
**Cap hit**: no (2 of max 5 iterations)
**kkanbu unreachable events**: 0

## Tooling note
WebFetch worked for two of three deepens. The third (Mandlekar 2021 robomimic PDF, arxiv 2108.03298)
exceeded the 10 MB fetch cap; its finding is taken from the WebSearch summary and the secondary
vitalab HTML abstract — flagged, not fabricated.

## Conversation trace with kkanbu

### Turn 1 (3 terms requested)
**kkanbu asked for** (paraphrase of its 3 named terms; verbatim in [iteration_1.md](iteration_1.md)):
- gain-conditioned / response-matched contrastive positives matched on policy action or optimal control
- invariance-induced shortcut / simplicity bias flattening task-relevant modulation in behavior cloning
- clearance→command Jacobian / sensitivity probe + checkpoint selection anti-correlated with closed-loop return

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: kkanbu's "gain-conditioned contrastive" arm is a NAMED, benchmarked precedent —
    Policy Similarity Embeddings (PSE), where positives are keyed on action/behavioral similarity,
    not input augmentation (87.0% vs 41.4% aug+bisimulation on the jumping benchmark).
    [cite: https://research.google/blog/improving-generalization-in-reinforcement-learning-using-policy-similarity-embeddings/]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: the field has documented B2's exact failure shape — a pure invariance objective is
    silent on what SHOULD change and flattens task-relevant modulation; fix = complementary
    SENSITIVITY objective + per-dim selective masking ("invariant in input, sensitive in mapping").
    [cite: https://arxiv.org/pdf/2605.13105]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: the B2 selector burn is a KNOWN robomimic result — val-loss / last-ckpt selection
    underperforms rollout-selected best by 10–100%; select on closed-loop rollout success.
    [cite: https://arxiv.org/pdf/2108.03298]

### Turn 2 (ENOUGH)
kkanbu returned ENOUGH (graph-conf 0.805 / llm-conf 0.78, not flagged): all three terms landed on
the structural pieces needed. PSE = the named precedent for the gain-conditioned arm; Peng 2026 =
the mechanistic principle behind the B2 gain-flattening; robomimic = the concrete selector
correction. Verbatim in [iteration_2.md](iteration_2.md).

## Citations summary (deduplicated)
- [Agarwal et al. 2021, ICLR] "Contrastive Behavioral Similarity Embeddings for Generalization in RL" (PSM/PSE) — https://research.google/blog/improving-generalization-in-reinforcement-learning-using-policy-similarity-embeddings/ (paper: https://www.researchgate.net/publication/348486830) — iteration_1 Term 1 (+WebFetch)
- [Kim et al. 2025] "CLASS: Contrastive Learning via Action Sequence Supervision for Robot Manipulation" — https://arxiv.org/html/2508.01600 — iteration_1 Term 1
- [Zheng et al. 2023] "TACO: Temporal Latent Action-Driven Contrastive Loss for Visual RL" — https://arxiv.org/pdf/2306.13229 — iteration_1 Term 1
- [Contrastive learning as goal-conditioned RL (topic survey)] — https://www.emergentmind.com/topics/contrastive-learning-as-goal-conditioned-reinforcement-learning — iteration_1 Term 1
- [Peng et al. 2026] "What to Ignore, What to React: Visually Robust RL Fine-Tuning of VLA Models" — https://arxiv.org/pdf/2605.13105 — iteration_1 Term 2 (+WebFetch)
- [Castro et al. 2022] "Efficient Embedding of Semantic Similarity in Control Policies via Entangled Bisimulation" — https://arxiv.org/pdf/2201.12300 — iteration_1 Term 2
- [Codevilla et al. 2019] "Exploring the Limitations of Behavior Cloning for Autonomous Driving" — https://arxiv.org/pdf/1904.08980 — iteration_1 Term 2
- [Mandlekar et al. 2021] "What Matters in Learning from Offline Human Demonstrations for Robot Manipulation" (robomimic) — https://arxiv.org/pdf/2108.03298 (abstract: https://vitalab.github.io/article/2022/06/16/What_Matters_Robot_Manipulation.html) — iteration_1 Term 3
- [Brandfonbrener et al. 2021, NeurIPS] "Offline RL Without Off-Policy Evaluation" — https://cims.nyu.edu/~rajeshr/papers/2021_brandfonbrener_offline_without_offpolicy_neurips.pdf — iteration_1 Term 3
- [Model Selection for Offline RL (PMC 2022)] — https://pmc.ncbi.nlm.nih.gov/articles/PMC9190764/ — iteration_1 Term 3

## Dead ends
- None this batch. All 3 terms returned usable, on-target results. (The one fetch that failed —
  robomimic PDF over the 10 MB cap — was a tooling limit, not a dead end; the finding was recovered
  from the search summary + secondary abstract.)

## For the brainstormer
- **The gain-conditioned contrastive arm kkanbu named IS a known, benchmarked construction — Policy
  Similarity Embeddings (PSM/PSE, Agarwal et al. ICLR 2021).** Positives keyed on action/behavioral
  similarity (do these states demand the SAME command / braking response?) rather than on input
  value. This is the concrete template for "positives matched on realized clearance→command
  response": pull together states with the SAME optimal braking, push apart states whose optimal
  braking differs. It is a variant of a published baseline, not a novelty — position it as such.
- **The B2 gain-flattening failure has a named mechanistic principle and a published fix (Peng et al.
  2026, "What to Ignore, What to React").** A pure invariance objective is SILENT on what should
  change → it suppresses task-relevant sensitivity. The remedy = pair invariance (on nuisance
  far-density) with an explicit SENSITIVITY objective (force the policy distribution to CHANGE under
  clearance-altering perturbations) and/or per-dimension selective masking. This is exactly the
  "invariant in input, sensitive in mapping" object kkanbu specified — the brainstormer can cite it
  as the design principle, not just a score.
- **Drop probe-R² / BC-val-loss checkpoint selection — this is a KNOWN result (robomimic, Mandlekar
  et al. 2021): val-loss/last-ckpt underperforms the rollout-selected best by 10–100%.** For the
  batch-3 two-sided falsifier, select the checkpoint by CLOSED-LOOP rollout success (or the
  clearance→command Jacobian probe kkanbu proposed), never by a supervised/representation-axis
  metric. This confound-fix is orthogonal to the aux redesign and should ship regardless.
- **The fork is genuinely two-branched and the search does not force a branch.** Thread (ii)
  (gain-conditioned aux) now has literature support that the object is well-posed; thread (i) (drop
  invariance auxiliaries, pivot to the d07 DAgger route which is already ~9pp ahead) remains the
  honest fallback. kkanbu's decision criterion is unchanged: the batch-3 arm must beat no-aux OOD-
  dense AND keep the clearance→command Jacobian intact, else abandon the invariance program.
- **Single-axis discipline:** if the batch-3 build ships both the gain-conditioned aux redesign AND
  the rollout-based selector fix, keep them separable in analysis so any gain attributes to the
  right cause (report the Jacobian probe under both the old and new selector).
