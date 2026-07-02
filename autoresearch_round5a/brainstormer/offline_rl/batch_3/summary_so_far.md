# Summary So Far — Brainstormer, Stream `offline_rl`, Batch 3

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/offline_rl/batch_3/report.md` (+ iteration_1.md, iteration_2.md). kkanbu (websearch) reached ENOUGH on turn 2 and converged on a single direction:
- **Primary slot direction: a single-axis AWR-temperature β sweep at FIXED reward-scale c10.** β = commitment SHARPNESS is the cleaner single axis than τ (value-optimism), because batch-2 already moved commitment MAGNITUDE via reward-scale; β probes selectivity-of-commitment more directly. Hold c10 fixed (it had the lowest arm-wide bearing-error in B2; max-scale c100 is not where cleanest behavior lives).
- **Field prior to bake in — SLIDE-NOT-DECOUPLE.** SSAR (arxiv 2505.19923) and CCVL (2212.04607) both hold geometry/state-conditioned conservatism is UNREACHABLE from a single global scalar; they replace the global coefficient with a LEARNED STATE-ADAPTIVE term. The literature predicts a β sweep slides along the SAME open-rescue/clutter-ruin balance the reward-scale batch mapped — it will NOT cleanly decouple. IDQL notes the AWR step is unimodal/mode-covering, so a scalar β cannot by construction separate the open-vs-cluttered behavioral modes. Do NOT propose a state-adaptive/learned-conditioning term — that exits single-axis scope and is a new mechanism, not a tuning batch.
- **Load-bearing instrument — the two-sided falsifier.** d0.16 success must RISE *without* cluttered-scene collision rate climbing *AND without* falls exceeding the prior-batch (c100) level. kkanbu (websearch): "the giveback hides in falls, not collisions" — the fall guard is non-negotiable. Report per-density tail + collision + fall rates, not just composite.
- **Beat-bar**: composite must clear the anchor CI-upper **65.94** (not the 62.98 point estimate); weight on d0.12/d0.16.

## 2. Project conventions for this stream
Verbatim from program.md §12.3 (offline_rl) and §5:
- "Action space: 3D body-frame velocity `(v_x, v_y, v_yaw)` for *every* offline-RL algorithm (IQL, CQL, TD3+BC) ... None output a trajectory."
- "Default hyperparameters per implemented algorithm: IQL: `expectile = 0.7`, `temperature = 3.0`" — temperature here is the AWR inverse-temperature β knob.
- "Available algorithms with trainers wired: IQL, CQL. TD3+BC has actor/critic network components ... but no end-to-end trainer ... AWR/AWAC are not implemented."
- "Demo dataset (shared with PIL streams): `data/imitation/forest/v5_clean.hdf5` (≥10k success-filtered episodes at δ=0.04, success-only)." Train at δ=0.04 only.
- "The `(512,256,128)` core-MLP constraint (§5) remains non-negotiable for every batch-1+ autoresearch experiment." (B1 already ported the IQL policy onto this core.)
- §5: "Training distribution is fixed throughout training (no curriculum). Optimization-side schedules (LR, warmup, batch size, exploration noise/entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
- **offline_rl-B0 (anchor)** `state/anchors/offline_rl.json`: composite_weighted = 62.98, CI [60.44, 65.94], non-provisional, 3-seed {1,7,42}. Per-density: d0.12 = 44.67, d0.16 = 35.00; tail mean ~39.84.
- **offline_rl-B1** (complete, 61.46 ± 3.81): ported B0 IQL policy onto the (512,256,128) core (attention demoted to auxiliary). Verdict: WITHIN-NOISE — core port carried no extra tail invariance (tail −0.34pp). Mechanism read: IQL's binding constraint is NOT actor capacity but the corrupt critic (Q-inflation 281/248/488 vs +10 sparse reward, sign-flips) + checkpoint selection under an unstable val signal. Part 7 → attack the critic single-axis (expectile τ OR AWR temperature β), first killing the checkpoint-timing confound.
- **offline_rl-B2** (complete, SOFT-positive): scale-invariant Q-stat checkpoint filter (precondition) + c_reward ∈ {1,10,100} sweep counted as ONE axis. Winner c100 = 65.78 ± ~2.5; d0.16 tail rose +6.3pp monotone in reward-scale via timeout→success conversion. **CRITICAL: the winning arm is STEP-CONFOUNDED** — the Q-stat filter pinned c100 ~1.8× LATER (mean ~267k vs ~150k for c1) in every seed; the headline gain is inseparable from +117k more training steps. The step-clean c1→c10 contrast (both ~150k) is only ~+1pp tail, BELOW the falsifier's ~+5pp bar. Mechanism dissociation (turn 3): critic-stabilization is a NON-CAUSAL co-traveler; the proximate cause is directional goal-commitment that trades trapping for clutter-collisions (open-corridor rescue vs cluttered-corridor ruin). Falls rise with reward-scale (c100 d0.16 fall = 4.7%, highest arm). c10 — not c100 — had the lowest arm-wide bearing-error.
- **B2 part-7 protocol correction (binding on B3):** "B3 must run under a MATCHED-STEP eval protocol — pin a COMMON checkpoint step across all arms (200k is present in every arm's logs and is the natural choice) instead of the auto-pin-best-step Q-filter, which bakes a silent step-confound into the protocol itself."

## 4. Cross-stream R5 cards relevant to this stream
None surfaced. The websearch and within-stream B1/B2 lineage fully specify the slot; no other stream's part-7 directly attacks an offline_rl binding constraint.

## 5. Reopen candidates in this stream
None. B1 and B2 both have `reopen_candidate: false`.

## 6. What is UNKNOWN (the questions B3's proposal should address)
1. **Is the commitment-vs-collision tradeoff geometry-conditioned in a way a critic-side scalar (AWR β) can separate — rescue from ruin — or is β just a blunt global gain that slides along the same balance?** (The field prior predicts slide-not-decouple; B3 is the clean test.)
2. **Does sharpening β recover open-corridor commitment WITHOUT the clutter-collision tax AND without falls rising past the c100 level?** (Two-sided falsifier — falls are the hidden giveback.)
3. **Under a MATCHED-STEP eval protocol** (the B2-mandated correction), does any β effect on the d0.16 tail survive once training-step count is held fixed? (B2's headline died to a step confound; B3 must not inherit it.)
4. **Exact β grid + fixed step + fixed reward-scale c10**: what values, and what is the falsifier's quantitative two-sided form (collision ceiling + fall ceiling vs c100 levels)?
