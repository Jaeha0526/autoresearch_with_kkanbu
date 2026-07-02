# Iteration 1 — Stream `offline_rl`, Batch 1

## kkanbu's request
> Three searches, and I'd aim them where my own framework can't yet predict the answer
> — because for me the experiment that matters is the one that resolves a real open
> question mechanistically, not the one that just nudges a score. (1)
> "failure-aware reweighting offline RL suboptimal data CQL IQL" — open question 3 is
> the one I'd bet on, because the high-density tail collapsing from 67 to 35 smells like
> a coverage problem in the cluttered regime, and whether the 21% failure mix is
> near-optimal or whether you want density-stratified / failure-aware weighting is
> exactly the kind of thing where I want to see what the field has actually measured
> rather than assume. (2) "conservative offline RL out-of-distribution generalization
> CQL vs IQL tail performance" — since the whole evaluation is a single-density-trained
> policy judged on OOD densities, I care which mechanism (the conservatism of CQL vs the
> expectile/AWR-style of IQL) most reliably holds up *out of distribution*, which is my
> real test of competence, not in-distribution success. (3) "Cal-QL RLPD offline-to-online
> fixed distribution navigation sample efficiency" — the known lesson says pure offline
> plateaus, so I want the cost/benefit of a hybrid recipe before committing a slot to it.
> I'd deliberately leave the architecture-porting question ([256,256]+attention onto the
> 512,256,128 core) un-searched — I hold architecture fixed under constraint and
> concentrate the lever on training objective and data, so that port is a constraint to
> satisfy, not a hypothesis to test.

## Search terms used
1. "failure-aware reweighting offline RL suboptimal data CQL IQL"
2. "conservative offline RL out-of-distribution generalization CQL vs IQL tail performance"
3. "Cal-QL RLPD offline-to-online fixed distribution navigation sample efficiency"

## Findings

### Term 1: "failure-aware reweighting offline RL suboptimal data CQL IQL"
- [Yue et al.] "Harnessing Mixed Offline RL Datasets via Trajectory Weighting" (Improbable-AI)
  — on mixed datasets (mostly low-return + few high-return trajectories), SOTA offline RL
  (CQL, IQL, TD3+BC) is overly restrained by low-return trajectories and under-exploits the
  high-return ones; fix = reweight dataset SAMPLING to induce an artificial dataset whose
  behavior policy has higher return; algorithm-agnostic, combines with any offline RL algo.
  URL: https://github.com/Improbable-AI/harness-offline-rl
- [—] CQL-ReDS (Reweighted Distribution Support) — reweighted mixture penalty enforcing
  per-state support constraints in heteroskedastic datasets. URL: https://www.emergentmind.com/topics/conservative-q-learning-cql-model
- Other hits: "Expert or not? Assessing data quality in offline RL" (https://arxiv.org/pdf/2510.12638);
  BAIR "Should I Use Offline RL or Imitation Learning?" (https://bair.berkeley.edu/blog/2022/04/25/rl-or-bc/).
- Relevance: our anchor uses a 21%-failure mixed dataset; return/trajectory reweighting is a
  drop-in that could let IQL exploit the success demos more in the cluttered regime, without
  touching the (512,256,128) core or 3D-velocity action space.

### Term 2: "conservative offline RL out-of-distribution generalization CQL vs IQL tail performance"
- [Lyu et al. 2022] "Mildly Conservative Q-Learning (MCQ)" (NeurIPS) — strict CQL conservatism
  restricts generalization beyond dataset support; "milder pessimism" generalizes better OOD.
  MCQ best on 11/15 datasets, avg 72.8 on non-expert data vs IQL 59.9; CQL ~ on par with IQL but
  higher compute. URL: https://openreview.net/pdf?id=VYYf6S67pQc
- [—] "DiSA-IQL: Offline RL for Robust Soft Robot Control under Distribution Shifts" — IQL variant
  explicitly robust to distribution shift. URL: https://arxiv.org/pdf/2510.00358
- Background: CQL (Kumar et al. 2020) https://arxiv.org/pdf/2006.04779 ; IQL (Kostrikov et al. 2022)
  https://openreview.net/forum?id=68n2s9ZJWF8
- Relevance: our eval is single-density-train -> OOD-density-eval, so the OOD-generalization
  mechanism (mild conservatism) is the real lever for the 0.12/0.16 tail.

### Term 3: "Cal-QL RLPD offline-to-online fixed distribution navigation sample efficiency"
- [Nakamoto et al. 2023] "Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online
  Fine-Tuning" (NeurIPS) — calibrates CQL's overly-conservative Q-values against a reference
  policy so the offline init transfers to online finetuning; smallest cumulative regret on 8/11
  tasks (avg 0.22, 42% better than IQL); with RLPD design choices reaches UTD=20 sample-efficient
  finetuning; strong on maze navigation. URL: https://arxiv.org/html/2303.05479v4
- Caveat: requires an ONLINE finetuning phase (env interaction), whereas our task is
  fixed-distribution and the loop is offline-data-driven; an online phase is a larger scope
  commitment.

## Interpretation (1-3 sentences)
The search converges on two architecture-neutral, constraint-satisfying levers for batch-1:
(a) return/trajectory reweighting of the mixed dataset for IQL/CQL, and (b) a milder-conservatism
objective (MCQ-style, or CQL with tuned alpha) targeting the OOD-density tail. Hybrid offline->online
(Cal-QL) is real but higher-scope because it needs an online finetuning phase that breaks the
fixed-distribution control.

## Note on WebFetch
WebFetch deep-dives were unavailable in this environment (the tool hard-redirects to a context-mode
proxy whose ctx_* tools could not be loaded; ToolSearch disabled). All findings above are at
WebSearch-summary depth. No deeper paper detail was fabricated.
