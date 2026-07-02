# GPU selection on Caltech `central` (live-availability policy)

> **Who must read this:** any subagent that **writes or relaunches a SLURM job** —
> primarily **experiment-builder** (writes the script) and **experiment-debugger**
> (relaunches on retry). Each experiment owns its **own worktree/branch**, so you are
> **free to tailor the GPU request per experiment** — there is no fixed, mandated GPU.
> **Before you write the `--gres` line, run the §2 status commands and choose per §3.**
>
> **One-line policy:** **never `v100`**; prefer the fast tier (`nvidia_h200` /
> `h100` / `nvidia_l40s`); **`p100` is allowed and is the most abundant GPU on the
> cluster** — use it freely when the fast tier is busy, but then **split the work into
> many small parallel jobs** (it is slow and only has 16 GB).

## 1. The cluster (partition `gpu`, 4 GPUs/node, cluster name `central`)

| gres token (`--gres=gpu:<token>:N`) | model (arch, yr) | per-GPU mem | TF32 | total GPUs (~% of cluster) | ~speed for MJX+RL | use it? |
|---|---|---|---|---|---|---|
| `nvidia_h200` | H200 (Hopper '24) | 141 GB HBM3e | ✅ | 72 (~24%) | fastest (~4×) | ✅ fast tier |
| `h100` | H100 (Hopper '22) | 80 GB HBM3 | ✅ | 16 (~5%) | ~3–4× | ✅ fast tier |
| `nvidia_l40s` | L40S (Ada '23) | 46–48 GB GDDR6 | ✅ | 16 (~5%) | ~2–3× | ✅ fast tier |
| `p100` | P100 (Pascal '16) | **16 GB** HBM2 | ❌ | 184 (~62%) | ~0.4–0.6× | ⚠️ allowed — go **small + parallel** |
| `v100` | V100 (Volta '17) | 16/32 GB HBM2 | ❌ | 8 (~3%) | ~1× | ❌ **DO NOT USE** |

Hard facts on this cluster (verified, not from stale docs):
- **A typed gres is MANDATORY.** Bare `--gres=gpu:1` is rejected by the scheduler:
  *"ERROR: Invalid GPU specification. Use --gres=gpu:<type>:<count>."* Always write the token.
- **`--constraint` cannot select a GPU model here.** Node features are CPU-arch only
  (`epyc` on the fast-tier hosts, `broadwell` on p100/v100). You pick the GPU by the
  **token**, never by `--constraint` / `--prefer`.
- **Token gotcha:** `nvidia_h200` and `nvidia_l40s` carry the `nvidia_` prefix;
  `p100`, `v100`, `h100` do **not**.
- Request **8–16 CPUs per GPU** (cluster guidance). Live partition walltime is **14 days**
  (the published docs say 7 — don't bank on >7 d; a QOS cap may bite at submit).

## 2. Check the live GPU situation BEFORE you choose (run these)

```bash
sinfo -s -p gpu                                            # compact A/I/O/T per partition
sinfo -p gpu -N -O nodelist,statelong,gres,gresused        # per-node GPU detail
sinfo -p gpu --states=idle -O nodelist,gres                # nodes free RIGHT NOW
squeue -p gpu --state=pending | wc -l                      # GPU-partition backlog
sprio -S y -l -p gpu                                       # your priority vs others (fairshare)

# Authoritative FREE GPUs per type (parses AllocTRES; this is the number to decide on):
python3 - <<'PY'
import subprocess, re, collections
nodes = sorted(set(subprocess.run(["sinfo","-h","-p","gpu","-N","-O","NodeHost"],
                                   capture_output=True,text=True).stdout.split()))
agg = collections.defaultdict(lambda: collections.Counter())
for n in nodes:
    info = subprocess.run(["scontrol","show","node",n],capture_output=True,text=True).stdout
    t = re.search(r'Gres=gpu:([A-Za-z0-9_]+):', info)
    if not t: continue
    t = t.group(1)
    tot = re.search(r'CfgTRES=[^\n]*gres/gpu=(\d+)', info)
    al  = re.search(r'AllocTRES=[^\n]*gres/gpu=(\d+)', info)
    st  = re.search(r'State=(\S+)', info); st = st.group(1) if st else ''
    tot = int(tot.group(1)) if tot else 0
    al  = int(al.group(1)) if al else 0
    down = any(x in st for x in ("DOWN","DRAIN","NPC","FAIL"))
    agg[t]['total'] += tot; agg[t]['alloc'] += al
    if not down: agg[t]['free'] += (tot - al)
print(f"{'type':14}{'free_now':>9}{'total':>7}")
for t in sorted(agg, key=lambda t:-agg[t]['total']):
    print(f"{t:14}{agg[t]['free']:9}{agg[t]['total']:7}")
PY
```

## 3. Pick the `--gres` (the policy)

1. **Never `v100`.** Old (no TF32), only 8 GPUs, usually full — not worth queuing.
2. **Fast tier first — `nvidia_h200` ≥ `h100` ≥ `nvidia_l40s`** — the default for normal
   (few, larger) jobs. From the §2 free-per-type check, take whichever fast type has free
   GPUs now. `nvidia_h200` is the fastest **and** the most abundant fast type (72), but also
   the most contended; `h100` / `nvidia_l40s` (16 each) are good overflow when h200 is full.
3. **`p100` is allowed and is ~62% of the cluster** (usually 100+ idle, because others avoid
   it). Choose it when the fast tier is contended and you'd otherwise sit in the queue — but
   because each p100 is ~2–3× slower, has only 16 GB, and lacks TF32:
   - **Go small + parallel.** Decompose into many small tasks — a **job array** (`--array=…`),
     one density / one seed / one shard per task, each on its own p100 — instead of one
     monolithic job. The p100 pool is big enough that all tasks dispatch at once and finish in
     parallel, beating one slow job (or a long wait on a fast card).
   - **Fit 16 GB**: smaller `--batch-size`, fewer parallel envs, fewer episodes/densities per task.
   - **Worked example:** a 6-density eval sweep → `--array=0-5`, one density per task (exactly
     the pattern used for the batch-0 re-anchor). 3-seed training → one job per seed.
4. **You own this experiment's worktree** — set whatever `--gres`, `--array`, batch size and
   `--time` fit the plan you make from §2. There is no fixed GPU mandate.

## 4. There is no one-shot "any fast GPU" selector on `central`

Typed gres + no GPU-model constraint feature ⇒ you cannot OR a set of types in a single job.
To opportunistically grab whichever fast type is free, submit one job per fast token
(`nvidia_h200`, `h100`, `nvidia_l40s`) with a shared `--job-name`, and `scancel` the losers
from inside whichever starts first.

## 5. Measured eval speeds (det-flag forest density-sweep, 100 episodes/cell)

From the 2026-06-27 batch-0 re-anchor (one cell = one network at one density, det flags on):

| GPU | ~min / cell | rel. | notes |
|---|---|---|---|
| h200 / h100 / **l40s** (fast tier) | **~44 min** | 1.0× | TF32; ~15 min of that is cold compile + ckpt load |
| **p100** | **~77 min** | ~1.7× | Pascal, no TF32; still fit the 100-env forest in 16 GB |
| any, **det flags OFF** | ~2 min | ~0.05× | det flags cost **~20×** here — contact-rich MJX hates deterministic scatter/atomics |

Two lessons from that run:
- **Abundance beats per-cell speed for big fan-outs.** p100 is ~1.7× slower per cell, but its
  ~130 free GPUs ran all 24 fan-out cells in **one** wave (~77 min), whereas the contended fast
  tier (often ≤10 free) would have queued across several waves. The "p100 → small + parallel"
  rule genuinely wins when you have many independent jobs.
- **Det flags give SAME-GPU reproducibility only.** Even with `--xla_gpu_deterministic_ops`, the
  *same* eval drifted ~±2pp per density **across GPU types** (e.g. `pil_trajectory` d=0.16 was 45
  on the fast tier vs 43 on p100). For a reproducible anchor, **pin ONE GPU type**; for the loop's
  B1 evals, prefer the same (fast) tier the anchors were measured on.
