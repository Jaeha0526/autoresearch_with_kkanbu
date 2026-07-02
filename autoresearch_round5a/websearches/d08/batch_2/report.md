# Websearch Report — Stream `d08`, Batch 2

**Stream**: d08 (new / totally-new-idea, ANCHORLESS — bar is the card's `expected_falsification`)
**Batch**: 2
**Total iterations**: 1 (kkanbu returned ENOUGH on turn 1; the 3 terms it named were executed)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 2 (WebFetch IS available this session — contrast batch_1's note)
**Cap hit**: no (1 of max 5 iterations)
**kkanbu unreachable events**: 0

## Tooling note
Unlike d08 batch_1 (WebFetch was redirected to an unavailable context tool), WebFetch worked this
session — two deep fetches succeeded (Robinson 2021 PDF; Action-Bisimulation HTML). No fabricated
content; every citation is a real URL returned by WebSearch and, for the two fetched, content-verified.

## Conversation trace with kkanbu

### Turn 1 — ENOUGH
kkanbu (graph-conf 0.653 / llm-conf 0.70, not flagged) judged the B1 mechanism fully identified and
the B2 thesis well-formed (clearance-preserving positives + two-sided falsifier already pinned), so
it returned **ENOUGH** — closing the kkanbu loop on the first turn. It nonetheless named the 3 search
terms it would run to ground whether feature-preserving positives are a known/principled move; I
executed those 3 searches to deliver concrete citations rather than return empty Findings.

**kkanbu asked for**:
- feature suppression / shortcut solutions in contrastive learning
- structure-preserving positive pairs / task-relevant invariance augmentation
- foreground-background invariance / selective spatial invariance in navigation
- (folded) checkpoint selection that is clearance-aware (kkanbu: likely no direct prior art —
  "just construct a clearance-probe-gated selection criterion")

**Search resolution** (full detail in [iteration_1.md](iteration_1.md)):
- Term 1 → **the canonical name for the B1 failure mode found**: contrastive learning's FEATURE
  SUPPRESSION / shortcut solutions (Robinson et al. NeurIPS 2021), with the IFM fix and the
  "selectively augment only nuisance dims" recipe. [cite: https://arxiv.org/pdf/2106.11230]
- Term 2 → invariant/variant/free latent PARTITION (Structured Contrastive 2025) and the
  invariant+EQUIVARIANT split (CIPER 2023) — principled templates for keeping clearance OUT of the
  invariant subspace. [cite: https://arxiv.org/html/2511.14920 , https://arxiv.org/pdf/2302.02330]
- Term 3 → **the navigation analog**: action-bisimulation (2024) — invariance to dynamics-irrelevant
  background while preserving control-relevant features; gives a principled criterion for WHICH
  obstacles are safe to perturb. [cite: https://arxiv.org/html/2403.16369v1]

## Citations summary (deduplicated)
- [Robinson et al. 2021, NeurIPS] "Can contrastive learning avoid shortcut solutions?" — https://arxiv.org/pdf/2106.11230 — used in: iteration_1 Term 1 (+WebFetch deepen)
- [Li et al. 2023, WACV] "Addressing Feature Suppression in Unsupervised Visual Representations" — https://openaccess.thecvf.com/content/WACV2023/papers/Li_Addressing_Feature_Suppression_in_Unsupervised_Visual_Representations_WACV_2023_paper.pdf — used in: iteration_1 Term 1
- [Bleeker et al. 2024] "Demonstrating and Reducing Shortcuts in Vision-Language Representation Learning" — https://arxiv.org/html/2402.17510v1 — used in: iteration_1 Term 1
- [Structured Contrastive Learning 2025] "Structured Contrastive Learning for Interpretable Latent Representations" — https://arxiv.org/html/2511.14920 — used in: iteration_1 Term 2
- [CIPER 2023] "Combining Invariant and Equivariant Representations Using Contrastive and Predictive Learning" — https://arxiv.org/pdf/2302.02330 — used in: iteration_1 Term 2
- [Rethinking Positive Pairs 2024] "Rethinking Positive Pairs in Contrastive Learning" — https://arxiv.org/html/2410.18200v1 — used in: iteration_1 Term 2
- [Action-Bisimulation 2024] "Learning Action-based Representations Using Invariance" — https://arxiv.org/html/2403.16369v1 — used in: iteration_1 Term 3 (+WebFetch deepen)
- [Hansen et al. 2021] "Unsupervised Visual Attention and Invariance for RL" — https://arxiv.org/pdf/2104.02921 — used in: iteration_1 Term 3
- [AAV 2025] "Selective Imitation Enhanced Deep RL for Navigation and Obstacle Avoidance" — https://www.researchgate.net/publication/393034262 — used in: iteration_1 Term 3

## Dead ends
- "checkpoint selection clearance-aware probe" (kkanbu's folded 4th thread) → kkanbu pre-judged this
  unlikely to have direct prior art and recommended CONSTRUCTING a clearance-probe-gated selector
  rather than borrowing one. Not searched as a standalone term (folded into Term 2 per kkanbu);
  noted explicitly as a likely-empty axis.

## For the brainstormer
- **The B1 failure has a canonical name: contrastive FEATURE SUPPRESSION / shortcut solutions**
  (Robinson et al. NeurIPS 2021). InfoNCE keeps the minimal feature that solves instance
  discrimination and suppresses entangled task-relevant axes — exactly the clearance collapse
  (R² 0.417→0.018). B2 is therefore a principled, named move, not a reinvention. Cite it.
- **How to construct clearance-preserving positives (3 convergent routes):**
  1. *Selective augmentation* (Robinson): vary ONLY the nuisance axis. Concretely — perturb only
     FAR / non-k-nearest obstacles (drop/add) so the k-nearest set (and hence nearest clearance) is
     UNCHANGED by construction. The card's lever, now literature-backed.
  2. *Dynamics/controllability criterion* (Action-Bisimulation): the principled test for "is this
     obstacle safe to perturb?" is whether removing/adding it changes the agent's IMMEDIATE
     transition. Far obstacles that don't alter the next-step dynamics are "background" → free to
     perturb; near obstacles that do are "foreground" → must be preserved. This gives a defensible,
     non-arbitrary definition of "far" (beyond a fixed radius: use the k-nearest / dynamics-relevant
     set, e.g. obstacles within braking distance / the LIDAR min-return cone).
  3. *Latent partition / equivariance* (Structured-Contrastive, CIPER): an explicit fallback if pure
     positive-construction leaks — split the representation so clearance lives in a VARIANT/
     EQUIVARIANT branch that the InfoNCE invariance term never touches (or is forced to track),
     rather than the invariant branch. Heavier; offer as the contingency if (1)+(2) still leak.
- **Model-selection fix (kkanbu's directive):** do NOT select `best/` on clearance-blind BC val
  loss. Construct a clearance-probe-gated selector — e.g. select the checkpoint maximizing (or
  thresholding) the nearest-obstacle-dist linear-probe R² on the core embedding (peaked ~step 250k
  in B1), or a closed-loop / collision proxy, not the supervised val minimum. No direct prior art
  expected; build it. This is a confound to fix REGARDLESS of whether the positive redesign works.
- **Keep the two-sided falsifier (card part 7):** B2 succeeds only if BOTH (a) the OOD-dense
  composite gain appears AND (b) the nearest-obstacle-dist probe R² stays intact (≈ noaux's 0.417,
  not collapsed). A composite that moves with clearance still collapsed = another unexplained
  entanglement, not a win. kkanbu explicitly weighted mechanistic legibility above the raw number.
- **Single-axis discipline:** the positive-construction redesign (far-only perturbation) is the load-
  bearing scientific variable; the checkpoint-selection fix is a confound-control. If both ship in
  B2, keep them separable in analysis (e.g. report the probe R² under BOTH the old and new selector)
  so a gain can be attributed to the right cause.
