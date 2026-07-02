# Brainstormer Report — Stream `offline_rl`, Batch 1

**Stream**: offline_rl
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none existed in this stream)

> RE-FIRE note: the original dispatch hit a kkanbu MCP-attachment gap (server
> not attached to that subagent). This report supersedes the skipped result.
> kkanbu was reachable for this dispatch (profile `scientist`, learn=False,
> session_id 98f76fcf-928b-4d0f-b49e-26e2175b9748); the slot is now filled.

## Slot
- **Category**: architecture/representation port (paradigm baseline re-establishment) — kkanbu's words.
- **Motivation**: "§12.8 says the attention is empirically strongest at narrow density gaps and leans on learned bias, not structural invariance — which is precisely why the anchor collapses in the tail (0.12:44.7, 0.16:35.0). My whole research bet is that the cheapest reliable route to a reusable invariant competence is method/representation, not coverage; porting onto the standard core forces the policy to settle into the core MLP rather than offloading onto an attention bias that doesn't generalize out of support." kkanbu makes the core-port the SOLE axis: "If I layer a conservatism change on top, I lose attribution — any tail movement gets confounded between 'the (512,256,128) core' and 'milder pessimism.'"
- **Concrete config**: IQL, expectile 0.7, temperature 3.0, cql_alpha untouched (stay IQL — do NOT switch to CQL), dataset astar_traj_frac_f21.hdf5 as-is, k=0 held to match B0, all B0 hyperparams frozen (lr 3e-4 cosine, warmup 1000, min_lr_ratio 0.01, batch 256, 600k steps / early-stop, steps_per_update 100, target_update_rate 0.005, discount 0.99, awr_clip_max 5.0, awr_max_weight 20.0, use_layer_norm true, critic_weight_decay 1e-4, path_following reward proximity_scale 5.0, log_std_min -5 + grad-clip 1.0). **The ONLY change vs B0**: port the policy onto the (512,256,128) core MLP, with the LIDAR-attention block demoted from the load-bearing actor width ([256,256]) to an auxiliary perception module around the core. "Everything else is a literal copy of the anchor recipe."
- **Expected outcome**: In-support densities (0.01-0.04) hold flat (~98/97/92). Composite lands in [62, 66] (neutral-to-mildly-positive). Tail is the diagnostic: if the core carries more invariance, 0.12 moves +4-6 (toward ~49) and 0.16 +3-5 (toward ~38-40). kkanbu flags moderate (not high) confidence on the magnitudes, and explicitly values a DROP as informative ("it would tell me the attention bias was actually doing real tail work, which reframes the next batch").
- **Expected falsification**: "H = 'porting onto the (512,256,128) core, holding the B0 IQL recipe fixed, re-establishes the paradigm baseline and does not degrade the OOD tail.' FALSIFIED if composite_weighted drops below the anchor CI lower (60.44) OR the tail (mean of 0.12/0.16) falls more than 3 points below the anchor tail mean (39.85 -> below ~36.85) on the 1+2 seed stage."
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item recorded in iteration_1.md). Item 6 (core MLP) is directly satisfied — the port onto (512,256,128) IS the experiment's sole axis.
- **Anchor reference**: `null` (paradigm stream — per ADR 0009). Verbatim from kkanbu's response.
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | architecture/representation port | Port B0 IQL policy onto the (512,256,128) core (attention demoted to auxiliary), all other B0 hyperparams frozen — single-axis paradigm-baseline re-establishment, diagnosing whether the core carries the OOD tail vs the attention bias | filled |
