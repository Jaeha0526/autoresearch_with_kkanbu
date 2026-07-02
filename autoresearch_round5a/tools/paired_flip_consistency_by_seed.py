"""Paired per-episode FLIP CONSISTENCY analysis across seeds.

PURPOSE
  Decide whether a small composite/per-density delta between two arms (candidate vs
  anchor/champion) is a REAL per-density improvement or a lucky-seed resampling artifact.
  Requires that the two arms were evaluated on IDENTICAL (paired) eval scenarios across
  multiple seeds (same goal_positions per density/seed). Enumerates the named scenario IDs
  each arm fails, computes per-seed GAIN (anchor-fails -> candidate-wins) and LOSS flips,
  and tests whether the flips are CONSISTENT across seeds (same scenarios converting in all
  seeds = real effect) or disjoint (= resampling noise around a ceiling).

INPUT
  Two directory TEMPLATES (candidate, anchor), each containing the literal tokens {seed}
  and {den}, pointing at the eval bundle dir that holds steps_to_goal.npy + goal_positions.npy.
  Success is defined as steps_to_goal < episode_length (default 3000).

OUTPUT
  JSON: per (density): per-seed fail sets, GAIN/LOSS sets, cross-seed shared-GAIN set,
  cross-seed shared-failure set, net flip per seed, and a verdict
  (CONSISTENT_SIGNAL vs RESAMPLING_NOISE) based on whether any scenario flips in all seeds.

APPLICABLE WHEN
  Before believing ANY small candidate-vs-anchor composite/per-density delta in a paired-
  scenario eval (single-knob A/B, DAgger/PIL/RL students). The denoiser that separates an
  invariant signal from run-to-run seed luck. Promoted from d11-B2 turn-1 (paired flip analysis).
"""
import argparse, glob, json, os
import numpy as np


def load_bundle(template, seed, den):
    d = template.replace("{seed}", str(seed)).replace("{den}", den)
    return (np.load(os.path.join(d, "goal_positions.npy")),
            np.load(os.path.join(d, "steps_to_goal.npy")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-template", required=True,
                    help="dir template w/ {seed},{den} for candidate arm (holds *_to_goal.npy, goal_positions.npy)")
    ap.add_argument("--anchor-template", required=True, help="dir template w/ {seed},{den} for anchor/champion arm")
    ap.add_argument("--seeds", default="1,2,3", help="comma list of seeds")
    ap.add_argument("--densities", default="0_04", help="comma list of density tokens (e.g. 0_04,0_16)")
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    seeds = [s.strip() for s in args.seeds.split(",")]
    dens = [d.strip() for d in args.densities.split(",")]
    out = {}
    for den in dens:
        cand_fail, anch_fail, paired_ok = {}, {}, True
        for s in seeds:
            gc, sc = load_bundle(args.cand_template, s, den)
            ga, sa = load_bundle(args.anchor_template, s, den)
            if not np.allclose(gc, ga):
                paired_ok = False
            cand_fail[s] = set(np.where(sc >= args.episode_length)[0].tolist())
            anch_fail[s] = set(np.where(sa >= args.episode_length)[0].tolist())
        gains = {s: sorted(anch_fail[s] - cand_fail[s]) for s in seeds}
        losses = {s: sorted(cand_fail[s] - anch_fail[s]) for s in seeds}
        gain_sets = [set(gains[s]) for s in seeds]
        shared_gain = sorted(set.intersection(*gain_sets)) if gain_sets else []
        shared_fail = sorted(set.intersection(*[cand_fail[s] for s in seeds])) if seeds else []
        net = {s: len(gains[s]) - len(losses[s]) for s in seeds}
        verdict = "CONSISTENT_SIGNAL" if len(shared_gain) > 0 else "RESAMPLING_NOISE"
        out[den] = dict(scenarios_paired=paired_ok,
                        cand_fail={s: sorted(cand_fail[s]) for s in seeds},
                        anchor_fail={s: sorted(anch_fail[s]) for s in seeds},
                        gains=gains, losses=losses, net_flip_per_seed=net,
                        shared_gain_all_seeds=shared_gain,
                        shared_cand_failure_all_seeds=shared_fail, verdict=verdict)
        print(f"density {den}: paired={paired_ok} net_flip={net} shared_gain={shared_gain} -> {verdict}")
    json.dump(out, open(args.output, "w"), indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
