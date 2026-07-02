# Summary So Far — Brainstormer, Stream `d06`, Batch 1

## 1. This stream-batch's websearch findings
(source: `autoresearch_round5a/websearches/d06/batch_1/report.md` + `iteration_1.md`)
- **PRIMARY lever (kkanbu's explicit pick):** a **cardinality/permutation-invariant auxiliary perception head** (PointNet / self-attention over the 64-beam LIDAR ring) *around* the frozen `(512,256,128)` core. Self-attention/PointNet operators are invariant to input cardinality and permutation — natively robust to the *number* of LIDAR returns, i.e. the density axis — making this a **structural** (not coverage-based) density-invariance lever [cite: arxiv 2310.19670; Attentional PointNet CVPRW 2019].
- **SECONDARY lever:** **offline_rl** via *disciplined* offline→online — but the field caveat is that naive online fine-tuning just re-fits the explored density; recovering density-invariant competence needs explicit **constraint-relaxation + balanced/near-on-policy replay**, graded toward high OOD densities (δ>0.04) [cite: 2107.00591 balanced replay; 2510.00466; 2510.13358].
- **DE-ANCHORED:** privileged-teacher→LIDAR-student distillation as the *backbone* — the information gap (teacher sees full obstacle map, student is LIDAR-only) is a hard partial-observability ceiling that would *mask* the generalization d06 is trying to isolate. RND-DAgger's OOD-triggered expert intervention may fold in as a *component*, not the paradigm [cite: arxiv 2411.01894; 2602.04942].
- **kkanbu's central test (verbatim framing):** coverage ≠ invariance. The bet is whether density-invariance is a property an architecture/training-scheme can *carry*, vs an MLP that memorizes the δ=0.04 beam statistics.

## 2. Project conventions for this stream (program.md §12.6, verbatim)
- "**d06–d07**: combination / improvement of the paradigm streams. Cross-paradigm hybrids (e.g., offline→online), architectural extensions on top of a paradigm result, or transfer of a paradigm mechanism to another paradigm. Kkanbu picks freely. Because streams run in parallel (§4.2), batch-1 designs from paradigm *priors* (blind to siblings); batches 2–4 fold in whatever sibling results have completed."
- From §12.8 (architecture conventions, apply across all paradigms): "**PointNet** (set view): permutation-invariant; density-invariant by construction." … "**Attention** (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on learned bias rather than structural invariance." … "Specifying a non-default LIDAR architecture is a kkanbu-available design decision in any stream's slot proposal (assuming it doesn't violate the core-MLP immutability — auxiliary perception heads around the core are free)."
- From §4.5 anchor policy: d06/d07 `anchor_reference` = "list of 1–2 paradigm stream names"; threshold = "`max(referenced anchor means)` over **non-provisional, non-abandoned** references; anchorless (falsification clause) if none remain."

## 3. Within-stream prior cards (R5)
- **None.** d06 has no batch-0 card and no prior batches. `experiment_cards/d06/` contains no `B*.json`. d06 has no own anchor JSON (derived stream — by design, §4.5). Batch-1 designs from paradigm priors (§12.6), blind to siblings.

## 4. Cross-stream R5 cards relevant to this stream
- The 5 paradigm streams have batch-0 cards (`B0.json`) and anchors, but none has a populated part-7 (`7_gap_and_future`) directing d06 — these are batch-0 human-seeds, not analyzed results. So per the §3 light-scan rule: **none** carry an explicit cross-stream directive into d06. (Paradigm anchors themselves are consumed as the `anchor_reference` candidate set, see §6.)

## 5. Reopen candidates in this stream
- **None** (no prior d06 batch).

## 6. What is UNKNOWN (the questions kkanbu's proposal should resolve)
This is the slot-design crux. d06 batch-1 is blind to sibling results, so the open questions are:
- **Which single hybrid does kkanbu commit to?** The websearch hands two live levers (PRIMARY = invariant auxiliary perception head; SECONDARY = disciplined offline→online) plus a de-anchored component (RND-DAgger). kkanbu must pick ONE coherent experiment.
- **anchor_reference selection.** Candidate paradigm anchors, all **non-provisional** (usable as numeric thresholds), none abandoned:
  - `privileged_rl` = 85.83
  - `pure_rl` = 83.00
  - `pil_control` = 78.72
  - `pil_trajectory` = 63.39 (single_seed but non-provisional)
  - `offline_rl` = 62.98 (multi-seed, non-provisional)
  - Threshold becomes `max(referenced means)`. Which 1–2 does the experiment's lineage actually derive from?
- **Is density-invariance architecture-carried or training-scheme-carried?** kkanbu pre-registered a suspicion that the *training scheme*, not the architecture, induces the invariant circuit. The slot's `expected_falsification` must make this a genuine either-way finding (coverage ≠ invariance).
- **Immutables fit.** Any auxiliary head must sit *around* the frozen `(512,256,128)` core (not modify it); LIDAR-only; env V5; δ=0.04 fixed throughout training (no curriculum); 10k-scale data; eval six-density sweep fixed. The proposal must respect all 8 §5 immutables.

(Sources cited inline; anchors read from `autoresearch_round5a/state/anchors/*.json`; conventions from `autoresearch_round5a/program.md` §12.6/§12.8/§4.5/§5.)
