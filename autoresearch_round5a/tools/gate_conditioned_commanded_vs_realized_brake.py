#!/usr/bin/env python3
"""gate_conditioned_commanded_vs_realized_brake.py

Command-vs-absorb probe: for a nav policy on a FROZEN locomotion controller, test whether a
commanded brake actually reaches the world, conditioned on a pluggable "conflict gate".

Motivating invariant (promoted from pure_rl-B2, generalized per kkanbu): the frozen loco layer
caps achievable deceleration, so a policy can COMMAND a brake (body-frame vx collapses toward /
below 0) while WORLD SPEED STAYS AT CRUISE — the brake is issued but never landed. This is the
general "does a commanded control reach the world" question that sits on the frozen-locomotion
constraint, and every braking / closing-speed / TTC experiment in this program will want it.

The gate is pluggable so the probe is NOT tied to any one reward term:
  --gate cone    : C3BF collision-cone gate — fires when the velocity vector points into the
                   nearest obstacle's collision cone (cos(angle(v,bearing)) >= cos(alpha),
                   sin(alpha)=d_coll/dist) AND moving AND closing>0.  [default]
  --gate invttc  : fires when inv_ttc = closing_speed / range_to_surface >= --gate-thresh
  --gate range   : fires when range_to_obstacle_surface <= --gate-thresh

Two companion readouts (per density, per eval-dir, split by episode outcome):
  (A) command-vs-absorb : commanded body-frame vx (firing vs non-firing) and the realized world
      speed in each. If cmd_vx collapses in firing steps but world speed stays at cruise -> the
      loco does not absorb the brake (headroom is UPSTREAM in locomotion).
  (B) structurally-unstoppable fraction : per firing, range-to-surface < required braking distance
      v^2/(2*a_max). Separates 'structurally unstoppable geometry' from 'policy failed to command
      the brake'. Pass --a-max; prefer the EMPIRICAL sustained decel from
      sustained_vs_peak_realized_decel.py rather than a borrowed constant.

INPUT  : one or more eval "density" dirs (each containing intensity_0_XX/ with commands.npy,
         trajectories.npy, obstacle_positions.npy, rewards.npy). Pass via --eval-dir (single) or
         --eval-dirs (comma-separated, e.g. one per seed).
OUTPUT : JSON summary to --output (+ optional --plot PNG).

Success labeling: episode reward > --success-reward (default 100, the goal_reached +250 signature).

Usage:
  python gate_conditioned_commanded_vs_realized_brake.py \
      --eval-dirs '<.../seed_1/k_0.6/density>,<.../seed_2/k_0.6/density>,<.../seed_3/k_0.6/density>' \
      --densities 0.12,0.16 --gate cone --a-max 0.7 --output cva.json [--plot cva.png]
"""
import argparse, glob, json, os
import numpy as np

DT_DEFAULT = 0.02
EPS = 1e-6


def dedup(o):
    return np.unique(o, axis=0)


def episode_traces(traj, obst_all, cmd, ep, dt, d_coll, move_eps):
    t = traj[ep]
    step = np.linalg.norm(np.diff(t, axis=0), axis=1)
    mv = np.where(step > 1e-5)[0]
    if len(mv) < 3:
        return None
    T = mv[-1] + 1
    pos = t[:T + 1]
    vel = np.diff(pos, axis=0) / dt
    speed = np.linalg.norm(vel, axis=1)
    obst = dedup(obst_all[ep])
    diff = pos[:T, None, :] - obst[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    jn = np.argmin(dist, axis=1)
    near_d = dist[np.arange(T), jn]
    bearing = (obst[jn] - pos[:T]) / (near_d[:, None] + EPS)
    closing = np.sum(vel * bearing, axis=1)
    range_surf = near_d - d_coll
    sin_a = np.clip(d_coll / np.maximum(near_d, d_coll), 0, 1)
    cos_a = np.sqrt(1 - sin_a ** 2)
    cos_vb = closing / (speed + EPS)
    inv_ttc = np.clip(closing, 0, None) / np.maximum(range_surf, EPS)
    return dict(T=T, speed=speed, range_surf=range_surf, closing=closing, cos_vb=cos_vb,
                cos_a=cos_a, inv_ttc=inv_ttc, cvx=cmd[ep, :T, 0])


def gate_mask(tr, gate, thresh, move_eps):
    moving = (tr['speed'] > move_eps) & (tr['closing'] > 0)
    if gate == 'cone':
        return (tr['cos_vb'] >= tr['cos_a']) & moving
    if gate == 'invttc':
        return (tr['inv_ttc'] >= thresh) & moving
    if gate == 'range':
        return (tr['range_surf'] <= thresh) & moving
    raise ValueError(gate)


def analyse_density(ddir, gate, thresh, a_max, dt, d_coll, move_eps, brake_thresh, success_reward):
    traj = np.load(os.path.join(ddir, 'trajectories.npy'))
    obst_all = np.load(os.path.join(ddir, 'obstacle_positions.npy'))
    cmd = np.load(os.path.join(ddir, 'commands.npy'))
    rew = np.load(os.path.join(ddir, 'rewards.npy'))
    succ = rew > success_reward
    fire_vx, nofire_vx, fire_sp, nofire_sp = [], [], [], []
    unstop = {'all': [], 'succ': [], 'fail': []}
    n_fire = 0
    n_ep = 0
    for ep in range(traj.shape[0]):
        tr = episode_traces(traj, obst_all, cmd, ep, dt, d_coll, move_eps)
        if tr is None:
            continue
        n_ep += 1
        f = gate_mask(tr, gate, thresh, move_eps)
        idx = np.where(f)[0]
        n_fire += len(idx)
        fire_vx.append(tr['cvx'][f]); nofire_vx.append(tr['cvx'][~f])
        fire_sp.append(tr['speed'][f]); nofire_sp.append(tr['speed'][~f])
        if len(idx):
            rs = tr['range_surf'][idx]; sp = tr['speed'][idx]
            u = (rs < sp ** 2 / (2 * a_max))
            unstop['all'].append(u)
            (unstop['succ'] if succ[ep] else unstop['fail']).append(u)

    def cat(x):
        return np.concatenate(x) if x else np.array([])

    fv, nv, fs, ns = map(cat, (fire_vx, nofire_vx, fire_sp, nofire_sp))
    ua = cat(unstop['all']); us = cat(unstop['succ']); uf = cat(unstop['fail'])

    def m(a):
        return float(a.mean()) if len(a) else None

    return {
        'n_episodes': n_ep,
        'success_rate': float(succ.mean()),
        'firings_per_episode': n_fire / max(n_ep, 1),
        'command_vs_absorb': {
            'cmd_vx_firing_mean': m(fv), 'cmd_vx_firing_median': (float(np.median(fv)) if len(fv) else None),
            'cmd_vx_firing_frac_brake': (float((fv < brake_thresh).mean()) if len(fv) else None),
            'cmd_vx_nonfiring_mean': m(nv),
            'world_speed_firing_mean': m(fs), 'world_speed_nonfiring_mean': m(ns),
        },
        'unstoppable_fraction': {
            'a_max': a_max,
            'all': m(ua), 'success_ep': m(us), 'fail_ep': m(uf),
            'n_firings': int(len(ua)),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-dir', default=None, help='single density dir containing intensity_0_* subdirs')
    ap.add_argument('--eval-dirs', default=None, help='comma-separated density dirs (e.g. one per seed)')
    ap.add_argument('--densities', default='0.12,0.16', help='comma-separated intensities to analyse')
    ap.add_argument('--gate', choices=['cone', 'invttc', 'range'], default='cone')
    ap.add_argument('--gate-thresh', type=float, default=1.0, help='threshold for invttc / range gates')
    ap.add_argument('--a-max', type=float, default=0.7, help='sustained decel (m/s^2); prefer empirical')
    ap.add_argument('--ctrl-dt', type=float, default=DT_DEFAULT)
    ap.add_argument('--robot-radius', type=float, default=0.3)
    ap.add_argument('--obstacle-radius', type=float, default=0.3)
    ap.add_argument('--move-eps', type=float, default=0.05)
    ap.add_argument('--brake-thresh', type=float, default=0.3, help='cmd_vx below this counts as a brake')
    ap.add_argument('--success-reward', type=float, default=100.0)
    ap.add_argument('--output', required=True)
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()

    dirs = []
    if args.eval_dirs:
        dirs = [d.strip() for d in args.eval_dirs.split(',') if d.strip()]
    elif args.eval_dir:
        dirs = [args.eval_dir]
    else:
        ap.error('provide --eval-dir or --eval-dirs')
    d_coll = args.robot_radius + args.obstacle_radius
    dens = [d.strip() for d in args.densities.split(',')]

    out = {'gate': args.gate, 'gate_thresh': args.gate_thresh, 'a_max': args.a_max, 'per_dir': {}, 'aggregate': {}}
    agg = {}
    for dd in dirs:
        out['per_dir'][dd] = {}
        for dv in dens:
            tag = 'intensity_0_' + dv.replace('0.', '').ljust(2, '0')[:2]
            ddir = os.path.join(dd, tag)
            if not os.path.isdir(ddir):
                # fallback: glob
                cand = glob.glob(os.path.join(dd, f'intensity_0_{dv.replace("0.","")}*'))
                ddir = cand[0] if cand else None
            if not ddir or not os.path.isfile(os.path.join(ddir, 'commands.npy')):
                out['per_dir'][dd][dv] = {'error': 'missing commands.npy', 'path': ddir}
                continue
            r = analyse_density(ddir, args.gate, args.gate_thresh, args.a_max, args.ctrl_dt,
                                d_coll, args.move_eps, args.brake_thresh, args.success_reward)
            out['per_dir'][dd][dv] = r
            agg.setdefault(dv, []).append(r)

    for dv, rs in agg.items():
        def avg(path):
            vals = []
            for r in rs:
                v = r
                for k in path:
                    v = v[k]
                if v is not None:
                    vals.append(v)
            return float(np.mean(vals)) if vals else None
        out['aggregate'][dv] = {
            'success_rate': avg(['success_rate']),
            'firings_per_episode': avg(['firings_per_episode']),
            'cmd_vx_firing_frac_brake': avg(['command_vs_absorb', 'cmd_vx_firing_frac_brake']),
            'world_speed_firing_mean': avg(['command_vs_absorb', 'world_speed_firing_mean']),
            'world_speed_nonfiring_mean': avg(['command_vs_absorb', 'world_speed_nonfiring_mean']),
            'unstoppable_all': avg(['unstoppable_fraction', 'all']),
            'unstoppable_fail_ep': avg(['unstoppable_fraction', 'fail_ep']),
            'unstoppable_success_ep': avg(['unstoppable_fraction', 'success_ep']),
        }

    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=2)
    print('wrote', args.output)
    for dv, a in out['aggregate'].items():
        print(f"  d{dv}: succ={a['success_rate']:.3f} fire/ep={a['firings_per_episode']:.1f} "
              f"brake_frac_firing={a['cmd_vx_firing_frac_brake']:.3f} "
              f"wspeed fire={a['world_speed_firing_mean']:.3f} nonfire={a['world_speed_nonfiring_mean']:.3f} "
              f"unstoppable all={a['unstoppable_all']:.3f} fail={a['unstoppable_fail_ep']:.3f}")

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        dvs = list(out['aggregate'].keys())
        fig, ax = plt.subplots(1, 2, figsize=(10, 6), dpi=100)
        us = [out['aggregate'][d]['unstoppable_all'] for d in dvs]
        uf = [out['aggregate'][d]['unstoppable_fail_ep'] for d in dvs]
        ax[0].plot(dvs, us, 'o-', label='all firings')
        ax[0].plot(dvs, uf, 's--', label='fail-episode firings')
        ax[0].set_xlabel('density'); ax[0].set_ylabel(f'unstoppable frac (a_max={args.a_max})')
        ax[0].set_title('Structurally-unstoppable fraction'); ax[0].legend(fontsize=8)
        wf = [out['aggregate'][d]['world_speed_firing_mean'] for d in dvs]
        wn = [out['aggregate'][d]['world_speed_nonfiring_mean'] for d in dvs]
        bf = [out['aggregate'][d]['cmd_vx_firing_frac_brake'] for d in dvs]
        ax[1].plot(dvs, wf, 'o-', label='world speed (firing)')
        ax[1].plot(dvs, wn, 's--', label='world speed (non-firing)')
        ax[1].plot(dvs, bf, '^:', label='frac firing steps braking')
        ax[1].set_xlabel('density'); ax[1].set_title('Command-vs-absorb'); ax[1].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(args.plot); print('wrote', args.plot)


if __name__ == '__main__':
    main()
