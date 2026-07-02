"""command_filter_smoother_vs_commitment_probe.py

Mechanism discriminator for a TEST-TIME, command-side POST-FILTER A/B on a frozen
navigation policy (e.g. a HyRL-style hysteresis deadband, a low-pass smoother, or
any downstream rule that suppresses sub-threshold sign reversals on one command
channel). It separates two competing readings of such a filter:

  * "LOW-PASS SMOOTHER"      -- the filter mostly suppresses short, small-magnitude
                               jitter (1-3 step micro-reversals) scattered in time,
                               and its realized effect is density-flat / strongest in
                               free space.
  * "TOPOLOGICAL COMMITMENT" -- the filter suppresses SUSTAINED opposite-sign
                               excursions (genuine left/right-around-obstacle flips),
                               concentrated where the hard decisions are made.

WHAT IT MEASURES (on the CONTROL arm's raw command stream; for a deadband filter the
control arm is the deadband=0 BIT-PASS-THROUGH = the frozen policy's raw output):

  (a) FIRE-EVENT magnitude distribution on the acted-on channel: at the
      characterize-deadband, the histogram of |command_raw| at every suppressed step.
      All-small (clustered below the threshold) => smoother; a population of large
      decisive reversals => a real commit event class.
  (b) Suppressed-segment DURATION histogram (run-length of consecutive suppressed
      steps). Dominated by 1-step segments => jitter/low-pass; a heavy long-lock tail
      => over-commitment / free-space lock-in.
  (c) Filter-strength -> FIRE-COUNT transfer curve over a deadband grid (explains a
      composite plateau: if fires keep growing while the metric saturates, the extra
      suppression lands off the causal path).
  (d) Realized closed-loop SIGN-FLIP reduction per density, CONTROL vs FILTER arm
      (only if --filter-dir given). An INVERTED gradient (largest reduction at low
      density / in-distribution, ~0 at the OOD tail) is the smoother fingerprint.

The replayed state machine matches src/navigation/control/hysteresis.py: a committed
side s = sign(prev applied channel) (released below commit_deadzone); a reversal is an
opposite-sign current command; it is SUPPRESSED iff |command_raw| <= deadband. This is
a pure-numpy characterization on saved rollouts -- no network, no retraining, cheap.

INPUT: a V5 main.py-evaluate density-sweep dir laid out as
  <dir>/density/intensity_<DEN>/{commands.npy (E,T,3), steps_to_goal.npy (E,)}
commands channels are [vx, vy, vyaw]; the default acted-on channel is vyaw (index 2).

USAGE:
  python autoresearch_round5a/tools/command_filter_smoother_vs_commitment_probe.py \
      --eval-dir   <.../eval/seed_1/db_0p0> \
      --filter-dir <.../eval/seed_1/db_0p8> \
      --channel 2 --deadbands 0.2,0.4,0.6,0.8 --output smoother_vs_commit.json

APPLICABLE WHEN: any downstream command-side post-filter slot (deadband / hysteresis /
low-pass / sign-commitment) where you must decide whether the filter is a smoother or a
genuine topological-commitment mechanism, and explain a composite plateau. Promoted
from d09-B2 (reanalysis_turn_1.py, kkanbu-directed register turn).
"""
import argparse
import glob
import json
import os

import numpy as np


def valid_len(stg, ep_len):
    return int(min(stg, ep_len))


def replay_deadband(ch, deadband, commit_dz):
    """Replay the committed-side state machine over a 1D channel stream.
    Returns (fire_magnitudes list, suppress bool mask)."""
    s = 0.0
    mags = []
    supp = np.zeros(len(ch), dtype=bool)
    for t, vr in enumerate(ch):
        reversing = (s != 0.0) and (np.sign(vr) == -s) and (np.sign(vr) != 0.0)
        suppress = reversing and (abs(vr) <= deadband)
        applied = (s * abs(vr)) if suppress else vr
        if suppress:
            mags.append(abs(vr))
            supp[t] = True
        s = np.sign(applied) if abs(applied) > commit_dz else 0.0
    return mags, supp


def seg_durations(supp):
    durs, run = [], 0
    for b in supp:
        if b:
            run += 1
        elif run:
            durs.append(run); run = 0
    if run:
        durs.append(run)
    return durs


def list_densities(eval_dir):
    base = os.path.join(eval_dir, "density")
    dirs = sorted(glob.glob(os.path.join(base, "intensity_*")))
    return [os.path.basename(d).replace("intensity_", "") for d in dirs]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True,
                    help="CONTROL arm dir (the bit-pass-through / deadband=0 raw stream)")
    ap.add_argument("--filter-dir", default=None,
                    help="FILTER (ON) arm dir; enables realized sign-flip-reduction (d)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--channel", type=int, default=2,
                    help="acted-on command channel index (0=vx,1=vy,2=vyaw; default 2)")
    ap.add_argument("--deadbands", default="0.2,0.4,0.6,0.8",
                    help="comma grid for the fire-count transfer curve")
    ap.add_argument("--characterize-deadband", type=float, default=None,
                    help="deadband at which to histogram fires (default = max of grid)")
    ap.add_argument("--commit-deadzone", type=float, default=0.05)
    ap.add_argument("--episode-length", type=int, default=3000)
    ap.add_argument("--densities", default=None,
                    help="comma list of density tokens (e.g. 0_04,0_16); default=auto")
    args = ap.parse_args()

    grid = [float(x) for x in args.deadbands.split(",")]
    char_db = args.characterize_deadband if args.characterize_deadband is not None else max(grid)
    dens = args.densities.split(",") if args.densities else list_densities(args.eval_dir)
    ch_i = args.channel

    out = {"control_dir": args.eval_dir, "filter_dir": args.filter_dir,
           "channel": ch_i, "characterize_deadband": char_db, "deadbands": grid,
           "per_density": {}, "pooled": {}}
    pooled_mags, pooled_durs = [], []
    transfer_tot = {db: 0 for db in grid}

    for d in dens:
        cdir = os.path.join(args.eval_dir, "density", f"intensity_{d}")
        cmd = np.load(os.path.join(cdir, "commands.npy"))
        stg = np.load(os.path.join(cdir, "steps_to_goal.npy"))
        nep = cmd.shape[0]
        fire_mags, durs = [], []
        n_fire = n_big = 0
        db_counts = {db: 0 for db in grid}
        for e in range(nep):
            L = valid_len(stg[e], args.episode_length)
            if L < 3:
                continue
            ch = cmd[e, :L, ch_i]
            mags, supp = replay_deadband(ch, char_db, args.commit_deadzone)
            n_fire += len(mags)
            n_big += int((np.array(mags) > char_db).sum()) if mags else 0
            fire_mags.extend(mags)
            durs.extend(seg_durations(supp))
            for db in grid:
                m_db, _ = replay_deadband(ch, db, args.commit_deadzone)
                db_counts[db] += len(m_db)
        for db in grid:
            transfer_tot[db] += db_counts[db]
        fm = np.array(fire_mags); du = np.array(durs)
        pooled_mags.extend(fire_mags); pooled_durs.extend(durs)
        rec = {
            "n_episodes": int(nep),
            "n_fire_steps": int(n_fire),
            "fire_steps_per_ep": float(n_fire / max(nep, 1)),
            "fire_mag_median": float(np.median(fm)) if len(fm) else None,
            "fire_mag_p90": float(np.percentile(fm, 90)) if len(fm) else None,
            "n_fire_above_deadband": int(n_big),  # decisive reversals left untouched
            "seg_dur_median": float(np.median(du)) if len(du) else None,
            "seg_dur_p90": float(np.percentile(du, 90)) if len(du) else None,
            "seg_dur_max": int(du.max()) if len(du) else None,
            "transfer_fire_counts": {str(k): int(v) for k, v in db_counts.items()},
        }
        # (d) realized closed-loop sign-flip reduction vs filter arm
        if args.filter_dir:
            fdir = os.path.join(args.filter_dir, "density", f"intensity_{d}")
            cmdf = np.load(os.path.join(fdir, "commands.npy"))
            stgf = np.load(os.path.join(fdir, "steps_to_goal.npy"))
            f0 = f1 = 0
            for e in range(nep):
                L0 = valid_len(stg[e], args.episode_length)
                c0 = cmd[e, :L0, ch_i]
                f0 += int((np.sign(c0[1:]) * np.sign(c0[:-1]) < 0).sum())
            for e in range(cmdf.shape[0]):
                L1 = valid_len(stgf[e], args.episode_length)
                c1 = cmdf[e, :L1, ch_i]
                f1 += int((np.sign(c1[1:]) * np.sign(c1[:-1]) < 0).sum())
            rec["realized_flips_control"] = f0
            rec["realized_flips_filter"] = f1
            rec["realized_flip_reduction_pct"] = float(100 * (f0 - f1) / f0) if f0 else None
        out["per_density"][d] = rec

    pm = np.array(pooled_mags); pdu = np.array(pooled_durs)
    out["pooled"] = {
        "n_fire_steps": int(len(pm)),
        "fire_mag_hist": {f"[{lo:.1f},{hi:.1f})": int(((pm >= lo) & (pm < hi)).sum())
                          for lo, hi in [(0, .1), (.1, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 5)]}
        if len(pm) else {},
        "seg_dur_hist": {
            "1": int((pdu == 1).sum()),
            "2-3": int(((pdu >= 2) & (pdu <= 3)).sum()),
            "4-10": int(((pdu >= 4) & (pdu <= 10)).sum()),
            ">=11": int((pdu >= 11).sum()),
        } if len(pdu) else {},
        "transfer_fire_counts_total": {str(k): int(v) for k, v in transfer_tot.items()},
    }
    # verdict heuristic
    if len(pdu):
        frac1 = (pdu == 1).mean()
        out["verdict_hint"] = ("smoother-dominated (most suppressions are 1-step jitter)"
                               if frac1 > 0.5 else
                               "mixed/long-lock present (inspect duration tail + spatial)")

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
