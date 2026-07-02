#!/usr/bin/env python3
"""Early-stopping / under-training confound probe for BC / PIL students (any run
that writes a `training_summary.json` with `training_history` = {step, train_loss,
val_loss, learning_rate} + `training_results` = {best_step, best_val_loss,
actual_steps_trained}).

Reconstructs the early-stop mechanics from the clean-val curve so you can tell
whether a seed's composite spread is a TRAINING-LENGTH/early-stop artifact rather
than a real policy difference -- BEFORE trusting a per-seed composite or re-running.
Per seed reports: best_step, actual_steps, the inferred patience window
(actual-best, which == patience x eval_freq when the rule is 'patience resets on a
new val-minimum'), the clean-val floor, the post-best tail drift, the pre-best
slope (was it still descending?), and LR-at-best. If an --anchor summary is given,
compares each seed's convergence point to the anchor's. If composites are supplied
(--composites), reports corr(best_step, composite) and corr(best_val, composite) --
a positive best_step corr + negative/weak best_val corr is the fingerprint that
early-stopping truncated the runs on a signal dissociated from the real objective
(seen on pil_control-B1: +0.758 / -0.433; augmented runs stopped ~62k steps short of
the no-aug anchor's 133k convergence).

Usage:
  python autoresearch_round5b/tools/bc_early_stop_undertraining_probe.py \
    --train-glob '<.../seed_{seed}/bc_training_*/training_summary.json>' \
    --seeds 1,2,3 [--composites 78.17,81.50,83.67] \
    [--anchor <.../bc_training_*/training_summary.json>] \
    [--plot out.png] --output out.json
"""
import argparse, glob, json
import numpy as np


def load(path):
    d = json.load(open(path))
    th = d["training_history"]; tr = d["training_results"]; tc = d.get("training_config", {})
    return (np.array(th["step"]), np.array(th["val_loss"]),
            np.array(th.get("learning_rate", [np.nan] * len(th["step"]))), tr, tc)


def analyse(name, step, vl, lr, tr, tc):
    best_step = tr["best_step"]; best_val = tr["best_val_loss"]; actual = tr["actual_steps_trained"]
    eval_freq = int(step[1] - step[0]) if len(step) > 1 else 0
    bi = int(np.argmin(np.abs(step - best_step)))
    lo = max(0, bi - 10)
    pre_slope = float(np.polyfit(step[lo:bi + 1], vl[lo:bi + 1], 1)[0]) if bi - lo >= 2 else float("nan")
    return dict(name=name, best_step=int(best_step), actual=int(actual),
                patience_window=int(actual - best_step), eval_freq=eval_freq,
                best_val=float(best_val), final_val=float(vl[-1]),
                tail_rise=float(vl[-1] - best_val),
                pre_best_slope_per_1k=round(1000 * pre_slope, 6),
                lr_at_best=float(lr[bi]) if not np.isnan(lr[bi]) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-glob", required=True, help="path with {seed} placeholder")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--composites", default=None, help="comma list aligned with --seeds")
    ap.add_argument("--anchor", default=None, help="anchor training_summary.json (or glob)")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    seeds = [s.strip() for s in a.seeds.split(",")]
    comps = [float(x) for x in a.composites.split(",")] if a.composites else None

    rows = []
    curves = []
    for s in seeds:
        f = a.train_glob.replace("{seed}", s)
        hits = glob.glob(f)
        if not hits:
            print(f"WARN: no match for seed {s}: {f}"); continue
        step, vl, lr, tr, tc = load(sorted(hits)[0])
        r = analyse(f"seed_{s}", step, vl, lr, tr, tc)
        rows.append(r); curves.append((f"seed_{s}", step, vl, r))

    anchor_row = None
    if a.anchor:
        hits = glob.glob(a.anchor)
        if hits:
            step, vl, lr, tr, tc = load(sorted(hits)[0])
            anchor_row = analyse("anchor", step, vl, lr, tr, tc)
            curves.append(("anchor", step, vl, anchor_row))

    print(f"{'name':>10} {'best_step':>9} {'actual':>8} {'pat_win':>8} {'best_val':>9} {'tail':>8} {'preSlope':>9}")
    for r in ([anchor_row] if anchor_row else []) + rows:
        print(f"{r['name']:>10} {r['best_step']:>9} {r['actual']:>8} {r['patience_window']:>8} "
              f"{r['best_val']:>9.5f} {r['tail_rise']:>+8.5f} {r['pre_best_slope_per_1k']:>9.5f}")

    out = {"seeds": rows, "anchor": anchor_row}
    if comps and len(comps) == len(rows):
        bs = np.array([r["best_step"] for r in rows]); bv = np.array([r["best_val"] for r in rows])
        cp = np.array(comps)
        out["corr_best_step_composite"] = round(float(np.corrcoef(bs, cp)[0, 1]), 3)
        out["corr_best_val_composite"] = round(float(np.corrcoef(bv, cp)[0, 1]), 3)
        print(f"\n  corr(best_step, composite) = {out['corr_best_step_composite']:+.3f}")
        print(f"  corr(best_val,  composite) = {out['corr_best_val_composite']:+.3f}")
        if anchor_row:
            short = anchor_row["best_step"] - bs
            out["steps_short_of_anchor"] = [int(x) for x in short]
            print(f"  steps short of anchor convergence ({anchor_row['best_step']}): {list(short)}")

    if a.plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        for name, step, vl, r in curves:
            lw = 2 if name == "anchor" else 1.4
            l, = ax.plot(step, vl, lw=lw, label=f"{name} (best@{r['best_step']//1000}k stop@{r['actual']//1000}k)")
            ax.axvline(r["best_step"], ls=":", color=l.get_color(), alpha=0.6)
        ax.set_xlabel("training step"); ax.set_ylabel("clean held-out val_loss")
        ax.set_title("BC early-stop / under-training reconstruction"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(a.plot); print("wrote", a.plot)

    json.dump(out, open(a.output, "w"), indent=2)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
