# Iteration 1 — Stream `d08`, Batch 2

## ENOUGH (kkanbu closing statement)

> ENOUGH — the B1 mechanism is fully identified and the B2 thesis is well-formed; the conflict
> between the invariance target and the entangled clearance axis is real but narrow, so the lever
> (clearance-preserving positives) and the two-sided falsifier are already pinned down. What I'd
> still pull from the literature is the prior art that tells me whether feature-preserving positives
> are a known, principled move or whether I'm reinventing it, plus the checkpoint-selection fix.
> Three terms I'd run: (1) "feature suppression contrastive learning shortcut" / "what contrastive
> learning suppresses" — to ground the general failure mode where InfoNCE zeroes a task-relevant
> axis entangled with the nuisance; (2) "structure-preserving positive pairs contrastive" or
> "task-relevant invariance augmentation safety-critical feature" — the closest prior art to
> constructing positives that hold the nearest-clearance axis fixed by construction; (3)
> "foreground background invariance representation learning navigation" / "selective spatial
> invariance obstacle avoidance" — for the near/foreground-sensitive, far/background-invariant
> decomposition. The fourth thread, model selection not blind to the safety feature, I'd fold into
> term (2) via "checkpoint selection clearance-aware probe" — but honestly that one's less likely
> to have direct prior art; my instinct is to just construct a clearance-probe-gated selection
> criterion rather than borrow one, since raw BC val loss being clearance-blind is the whole
> confound. The thing I care most about here is that the B2 result be mechanistically legible: I
> want the nearest-obstacle-dist probe R² to stay intact AND the OOD gain to appear, because a
> composite that moves without the clearance axis surviving would just be another entanglement I
> can't explain.

(graph-confidence 0.653 / llm-confidence 0.70, not flagged. session 13e0e5b9-7934-40de-9254-68d9ae759aba)

**Subagent note**: kkanbu returned ENOUGH on turn 1, so the kkanbu loop is CLOSED (no further turns).
But kkanbu explicitly named the 3 search terms it would run; I executed those to deliver concrete
prior-art citations to the brainstormer rather than return an empty Findings section.

## Search terms used
1. "feature suppression in contrastive learning shortcut / what contrastive learning suppresses task-relevant features"
2. "structure-preserving positive pairs contrastive learning / task-relevant invariance augmentation"
3. "foreground background invariance representation learning / selective spatial invariance obstacle avoidance navigation"

## Findings

### Term 1: feature suppression / shortcut solutions in contrastive learning
- [Robinson et al. 2021, NeurIPS] "Can contrastive learning avoid shortcut solutions?" — InfoNCE
  exhibits FEATURE SUPPRESSION: when multiple predictive features are present, the contrastive
  objective learns the easy/minimal shared features sufficient to solve instance discrimination and
  SUPPRESSES the remaining task-relevant ones; harder negatives improve some features but at the
  COST of suppressing previously well-represented features. Proposed fix = **Implicit Feature
  Modification (IFM)**: adversarially perturb the feature representation to remove the easy shortcut,
  forcing the encoder to retain a broader, task-relevant feature set. URL: https://arxiv.org/pdf/2106.11230
  (also https://proceedings.neurips.cc/paper/2021/hash/27934a1f19d678a1377c257b9a780e80-Abstract.html)
  — THIS IS THE CANONICAL NAME FOR THE d08-B1 FAILURE MODE.
- [Li et al. 2023, WACV] "Addressing Feature Suppression in Unsupervised Visual Representations" —
  directly tackles contrastive feature suppression in unsupervised reps. URL:
  https://openaccess.thecvf.com/content/WACV2023/papers/Li_Addressing_Feature_Suppression_in_Unsupervised_Visual_Representations_WACV_2023_paper.pdf
- [Bleeker et al. 2024] "Demonstrating and Reducing Shortcuts in Vision-Language Representation
  Learning" — InfoNCE "mainly learns the easy-to-detect minimal shared features ... while
  suppressing the remaining shared and/or task-relevant information." URL: https://arxiv.org/html/2402.17510v1
- **WebFetch deepen (Robinson 2021)**: To preserve a designated task-relevant feature while staying
  nuisance-invariant, the actionable recipe is (a) DESIGNATE which features matter before training,
  (b) apply the contrastive invariance PRIMARILY to nuisance dimensions while PROTECTING task-
  critical ones, (c) augment positive pairs SELECTIVELY — vary only nuisance dimensions, not the
  task feature — and/or weight the loss to penalize suppression of the important feature. This is
  exactly d08-B2's "perturb only far obstacles so Δclearance→0 by construction."

### Term 2: structure-preserving positives / task-relevant invariance partition
- [Structured Contrastive Learning 2025] "Structured Contrastive Learning for Interpretable Latent
  Representations" — partitions the latent into INVARIANT features (consistent under the transform),
  VARIANT features (differentiate the transform), and FREE features (preserve task flexibility);
  notes standard losses are "agnostic to semantic structure preservation." URL:
  https://arxiv.org/html/2511.14920 — a principled template for keeping the clearance axis OUT of
  the invariant partition.
- [CIPER 2023] "Combining Invariant and Equivariant Representations Using Contrastive and Predictive
  Learning" — splits the representation into an invariant part and an EQUIVARIANT part that must
  track the transformation; the equivariant branch is the formal way to FORCE a designated feature
  (clearance) to remain sensitive rather than collapse. URL: https://arxiv.org/pdf/2302.02330
- [Rethinking Positive Pairs 2024] "Rethinking Positive Pairs in Contrastive Learning" — questions
  the assumption that positives should be globally invariant; relevant to selective invariance.
  URL: https://arxiv.org/html/2410.18200v1
- General: augmentations "must preserve key semantic or structural invariances to yield informative
  contrastive pairs" — consistency (positive) vs diversity (negative).

### Term 3: foreground/background invariance + selective spatial invariance in navigation
- [Action-Bisimulation 2024] "Learning Action-based Representations Using Invariance" — learns reps
  INVARIANT to uncontrollable (background/distractor) variation while PRESERVING control-relevant
  features, via inverse-dynamics + a recursive action-bisimulation metric. "Adding background
  distractors dramatically widens the gap between action-bisimulation and other methods." URL:
  https://arxiv.org/html/2403.16369v1 — **the navigation analog of d08-B2**: far obstacles that
  don't affect the agent's immediate dynamics are the "background" to compress; nearest-clearance
  (which DOES change dynamics) is the control-relevant feature to keep.
- **WebFetch deepen (Action-Bisimulation)**: states differing only in background produce identical
  forward dynamics under any action → metric assigns them zero distance (compressed), whereas
  obstacle/agent position changes produce different dynamics and stay encoded. This is a PRINCIPLED
  criterion for WHICH obstacles are safe to perturb: perturb only obstacles whose removal/addition
  leaves the immediate transition (and hence nearest clearance) unchanged.
- [Hansen et al. 2021] "Unsupervised Visual Attention and Invariance for RL" — spatial-attention
  foreground mask + artificial distractors to retrieve clean foreground; a masking route to
  selective invariance. URL: https://arxiv.org/pdf/2104.02921
- [AAV 2025] "Selective Imitation Enhanced Deep RL for Navigation and Obstacle Avoidance" —
  selective-imitation framing for obstacle avoidance. URL:
  https://www.researchgate.net/publication/393034262

## Interpretation
The d08-B1 failure has a precise, named home in the literature: contrastive **feature suppression /
shortcut solutions** (Robinson et al. 2021). The B2 lever (clearance-preserving positives) is NOT a
reinvention — it is the navigation instance of two established principles: (i) construct positives
that vary ONLY the nuisance axis while holding the task-critical feature fixed (Robinson's selective
augmentation; Structured-Contrastive's invariant/variant/free partition; CIPER's equivariant branch),
and (ii) use a controllability/dynamics criterion (action-bisimulation) to DECIDE which obstacles are
"background" (far, dynamics-irrelevant → safe to perturb) vs "foreground" (near, dynamics-relevant →
must be preserved). This converges exactly on the card's "perturb only far / non-k-nearest obstacles."
