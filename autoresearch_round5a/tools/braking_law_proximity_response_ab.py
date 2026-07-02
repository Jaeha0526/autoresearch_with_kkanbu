"""braking_law_proximity_response_ab.py

Does a policy actually BRAKE and STEER as a function of obstacle proximity — A vs B?

From the standard V5 evaluator rollouts (commands.npy, trajectories.npy,
obstacle_positions.npy, rewards.npy, steps_to_goal.npy), for two arms across a
density sweep, computes the policy's commanded forward velocity vx (the "braking
law"), |vyaw| (steering), and actual speed as a function of nearest-active-obstacle
EDGE clearance bins — both arms overlaid on identical bins. Also reports danger-zone
occupancy (timesteps within a clearance threshold) and the closing-speed-at-closest-
approach distribution for collision episodes.

A healthy avoidance policy reduces vx / increases |vyaw| as clearance shrinks. An
INVERTED braking law (peak vx at the closest bin) + flat/low steering near obstacles
is the behavioral signature of a policy that cannot read proximity (e.g. a stripped
clearance representation). This is the behavioral counterpart to
embedding_geometry_recoverability_ab.py.

Pure NumPy (no checkpoint / JAX needed). Commands are the COMMANDED velocity in robot
frame; note PIL-control students freeze vy ~0 (expert artifact) so braking is via vx.

Usage:
  python braking_law_proximity_response_ab.py \
    --eval-dir-a <armA_density_sweep_dir> --eval-dir-b <armB_density_sweep_dir> \
    --output <out.json> [--label-a aux --label-b noaux] \
    [--densities 0_01,0_02,0_04,0_08,0_12,0_16] [--plot <out.png>]

Each --eval-dir-* must contain density/intensity_<D>/{commands,trajectories,
obstacle_positions,rewards,steps_to_goal}.npy.

Applicable when: an A/B nav result is collision-dominated and you need to show
(or refute) that one arm fails to decelerate/steer near obstacles — converts a
representational/score difference into a behavioral mechanism.
"""
import os, json, argparse
import numpy as np

BINS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0])


def analyze(eval_dir, densities, obstacle_r=0.3, robot_r=0.3, step=5, ctrl_dt=0.02,
            danger=0.3):
    nd, vx_, vyaw_, spd_ = [], [], [], []
    close_speed = []; fast_near = 0; tot_near = 0; n_coll = 0
    for d in densities:
        D = os.path.join(eval_dir, 'density', f'intensity_{d}')
        cmd = np.load(f'{D}/commands.npy'); traj = np.load(f'{D}/trajectories.npy')
        obsl = np.load(f'{D}/obstacle_positions.npy'); rew = np.load(f'{D}/rewards.npy')
        stg = np.load(f'{D}/steps_to_goal.npy')
        for ep in range(cmd.shape[0]):
            op = obsl[ep]; active = (np.abs(op) < 100).all(1)
            if active.sum() == 0:
                continue
            ao = op[active]
            live = int(stg[ep]) if rew[ep] > 100 else cmd.shape[1]
            live = min(live, cmd.shape[1] - 1)
            ts = np.arange(2, live, step)
            if len(ts) < 2:
                continue
            P = traj[ep, ts]
            dist = np.sqrt(((P[:, None, :] - ao[None, :, :]) ** 2).sum(2)).min(1) - obstacle_r - robot_r
            vx = cmd[ep, ts, 0]; vyaw = np.abs(cmd[ep, ts, 2])
            spd = np.linalg.norm(traj[ep, ts + 1] - traj[ep, ts - 1], axis=1) / 2.0 / ctrl_dt
            nd.append(dist); vx_.append(vx); vyaw_.append(vyaw); spd_.append(spd)
            near = dist < danger; tot_near += int(near.sum())
            if rew[ep] < 100:
                n_coll += 1
                Pf = traj[ep, :cmd.shape[1]]
                df = np.sqrt(((Pf[:, None, :] - ao[None, :, :]) ** 2).sum(2)).min(1) - obstacle_r - robot_r
                tmin = int(df[2:-2].argmin()) + 2
                close_speed.append(float(np.linalg.norm(Pf[tmin + 1] - Pf[tmin - 1]) / 2.0 / ctrl_dt))
    nd = np.concatenate(nd); vx = np.concatenate(vx_); vyaw = np.concatenate(vyaw_); spd = np.concatenate(spd_)
    idx = np.digitize(nd, BINS)
    cv, cs, cw, ns = [], [], [], []
    for b in range(1, len(BINS)):
        m = idx == b
        cv.append(float(vx[m].mean()) if m.sum() > 20 else None)
        cs.append(float(spd[m].mean()) if m.sum() > 20 else None)
        cw.append(float(vyaw[m].mean()) if m.sum() > 20 else None)
        ns.append(int(m.sum()))
    return dict(curve_vx=cv, curve_speed=cs, curve_vyaw=cw, bin_counts=ns,
                danger_zone_steps=tot_near, n_collision_eps=n_coll,
                closing_speed=close_speed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval-dir-a', required=True)
    ap.add_argument('--eval-dir-b', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--label-a', default='A'); ap.add_argument('--label-b', default='B')
    ap.add_argument('--densities', default='0_01,0_02,0_04,0_08,0_12,0_16')
    ap.add_argument('--danger', type=float, default=0.3)
    ap.add_argument('--plot', default=None)
    args = ap.parse_args()
    DENS = args.densities.split(',')
    RA = analyze(args.eval_dir_a, DENS, danger=args.danger)
    RB = analyze(args.eval_dir_b, DENS, danger=args.danger)
    centers = [f'{BINS[i]:.1f}-{BINS[i+1]:.1f}' for i in range(len(BINS) - 1)]
    out = {'label_a': args.label_a, 'label_b': args.label_b, 'bins': centers,
           args.label_a: {k: (v if not isinstance(v, list) else v) for k, v in RA.items()},
           args.label_b: {k: (v if not isinstance(v, list) else v) for k, v in RB.items()}}
    # summaries
    def cs_stats(cs):
        cs = np.array(cs); return dict(n=int(len(cs)), mean=float(cs.mean()) if len(cs) else None,
                                       median=float(np.median(cs)) if len(cs) else None,
                                       p90=float(np.percentile(cs, 90)) if len(cs) else None)
    out[args.label_a]['closing_speed_stats'] = cs_stats(RA['closing_speed'])
    out[args.label_b]['closing_speed_stats'] = cs_stats(RB['closing_speed'])
    json.dump(out, open(args.output, 'w'), indent=2)
    print('BRAKING LAW commanded vx by clearance bin:')
    for i, c in enumerate(centers):
        print(f'  {c:<10} {args.label_a} {RA["curve_vx"][i]} | {args.label_b} {RB["curve_vx"][i]}')
    print('danger-zone steps:', args.label_a, RA['danger_zone_steps'], '|', args.label_b, RB['danger_zone_steps'])
    print('collisions:', args.label_a, RA['n_collision_eps'], '|', args.label_b, RB['n_collision_eps'])

    if args.plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        xc = [(BINS[i] + BINS[i + 1]) / 2 for i in range(len(BINS) - 1)]
        fig, ax = plt.subplots(1, 2, figsize=(10, 6), dpi=100)
        ax[0].plot(xc, [v if v is not None else np.nan for v in RA['curve_vx']], 'o-', color='#c0392b', label=args.label_a)
        ax[0].plot(xc, [v if v is not None else np.nan for v in RB['curve_vx']], 's-', color='#27ae60', label=args.label_b)
        ax[0].set_xlabel('nearest-obstacle edge clearance (m)'); ax[0].set_ylabel('mean commanded vx')
        ax[0].set_title('Braking law'); ax[0].legend(); ax[0].grid(alpha=.3)
        if RA['closing_speed'] and RB['closing_speed']:
            ax[1].hist(RA['closing_speed'], bins=20, alpha=.6, color='#c0392b', label=args.label_a, density=True)
            ax[1].hist(RB['closing_speed'], bins=20, alpha=.6, color='#27ae60', label=args.label_b, density=True)
            ax[1].set_xlabel('closing speed at closest approach (m/s)'); ax[1].set_title('Collision closing speed'); ax[1].legend()
        plt.tight_layout(); plt.savefig(args.plot)
    print('saved', args.output)


if __name__ == '__main__':
    main()
