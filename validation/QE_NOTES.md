# Quantum ESPRESSO on LUNARC — practical notes

Things we learned the hard way. Read before starting a new QE calculation.

## Quick reference

- **Binary:** `/sw/pkg/QuantumESPRESSO/7.4.1/bin/pw.x`
- **Module load (required):** `module load GCC/12.3.0 OpenMPI/4.1.5 QuantumESPRESSO/7.4.1`
  - Use `bash -l` if not inside a SLURM job; non-interactive SSH sessions don't initialize Lmod cleanly.
- **Pseudopotentials (PSlibrary PBEsol USPP for Fe / Co / Ge):**
  `validation/fe6co2ge_mae_qe/pseudo/` — symlink it into new case dirs.
- **Full-relax case on LUNARC:** `validation/fe6co2ge_relax/vc_relax.in` and
  `validation/fe6co2ge_relax/vc_relax.slurm`. This folder exists on the
  cluster checkout; sync it locally before editing from the laptop.
- **Generic committed SLURM runner:** `scripts/cluster/qe_pw.slurm`.
  Treat it as a smoke-test / legacy helper until upgraded with the production
  safety features below; it does not by itself implement every rule in this
  document.
- **QE docs cross-check:** notes below were checked against the official
  `INPUT_PW` / PWscf user-guide docs. The website currently serves QE 7.5 docs;
  the LUNARC module used here is QE 7.4.1.
  - `https://www.quantum-espresso.org/Doc/INPUT_PW.html`
  - `https://www.quantum-espresso.org/Doc/pw_user_guide/`

## New calculation checklist

Before submitting a production QE job on LUNARC:

1. **Start from a validated production template.** Prefer
   `validation/fe6co2ge_relax/vc_relax.slurm` or a synced case script that
   already has the safety features in this guide. Do not start long production
   jobs from `scripts/cluster/qe_pw.slurm` unless you first add filtered sync,
   restart auto-detect, walltime handling, and append-mode logging.
2. **Make the QE input restart-compatible.** Set a stable `prefix`, put `outdir`
   under `./tmp/<prefix>`, include `max_seconds` safely below SLURM walltime,
   and leave `restart_mode='from_scratch'` for the script to flip when a valid
   checkpoint exists.
3. **Keep large scratch off `/home`.** Stage input and pseudopotentials to
   `/local/slurmtmp.<JOBID>` and sync back only restart-critical files, excluding
   `.wfc*`, `.igk*`, `.hub*`, and `_iotk_*`.
4. **Make every long-running script restart-aware.** On every start, restore
   shared state from `/home`, patch `restart_mode='restart'` only when a valid
   checkpoint exists, and skip completed SCF / NSCF steps by checking output
   markers.
5. **Protect forensics.** Use `#SBATCH --open-mode=append`, print a clear start
   banner with host, task count, k-pools, and date, and keep per-step outputs.
6. **Cap BLAS threads before `mpirun`.** Export `OMP_NUM_THREADS=1` and the
   other `*_NUM_THREADS=1` vars (see "Thread oversubscription"). Without this,
   48 MPI ranks each spawn BLAS threads, oversubscribe the node ~5×, and every
   run silently crawls. This is non-optional for pure-MPI QE jobs.
7. **Budget the whole workflow, not just the first step.** If one script runs
   SCF plus two NSCFs, SLURM walltime must cover SCF + both NSCFs + cleanup. If
   the SCF alone might consume the walltime, split SCF and NSCF into separate
   jobs or request a longer limit up front.
8. **Plan clean stops.** Use `max_seconds` plus a dependent restart job for long
   relaxations or expensive SCFs. `SIGUSR1` is only a sync trigger unless you
   also create a QE `.EXIT` file.
9. **Record job IDs.** Write `.latest_jobid` and, if using a dependent restart,
   `.latest_restart_jobid`. Future debugging starts from these.
10. **Monitor with Slurm and live output.** Use `squeue`, `sacct -D`, and the
   `srun --jobid=<jobid> --overlap ...` recipes below; long QE output silence
   is normal during Davidson diagonalization.

## Cluster facts (memorize)

| Thing | Value |
|---|---|
| Node CPU | AMD EPYC 7413 — **48 cores / node** (2× 24-core sockets). *Not* 96. |
| Node RAM | 256 GB |
| Node-local scratch | `/local/slurmtmp.<JOBID>` — ~1.5 TB SSD, fast. |
| Useful partitions | `lu48` (7-day max), `hep` (5-day max) — both 256 GB / 48-core nodes. |
| Allocation | project `lu2025-7-16`, 5000 core-h / month. Check usage with `projinfo`. |

**Gotcha:** Do *not* pass `#SBATCH -A lu2025-7-16` — submission is rejected with "Invalid account or account/partition combination." Just omit.

**Gotcha:** Direct SSH to compute nodes is blocked. Use `srun --jobid=$JID --overlap bash -c '…'` to peek into a running job.

## Avoiding the /home quota crash

A previous Fe6Co2Ge run died with "Disk quota exceeded" because `rsync` synced the `.wfc*` wavefunction files (~6 GB total for 47 k-points × 86 bands × 2 spins) from `/local` to `/home` every 5 min.

**Rule:** keep big binary scratch on `/local`, only sync restart-critical state to `/home`:

```bash
rsync -a --delete \
  --exclude='*.wfc*' --exclude='wfc*.dat' \
  --exclude='*.igk*' --exclude='*.hub*' --exclude='*_iotk_*' \
  "$LOCAL_TMP/$PREFIX/" "$SHARED_TMP/$PREFIX/"
```

- **Sync:** `.save/` dir contents after QE writes them, `.bfgs`, `.md`,
  `.update`, mixing / charge files, output file.
- **Exclude:** `.wfc*` / `wfc*.dat` (distributed per-rank wavefunctions),
  `.igk*`, `.hub*`, `_iotk_*` (large scratch files).

Important nuance: QE names wavefunction files differently across calculation
types and I/O modes. In this campaign we saw both `prefix.wfc1`-style files
and `wfc25.dat`-style files inside `.save/`. Exclude both. Missing the
`wfc*.dat` pattern caused a 2026-05-29 k-convergence sweep to sync 42 GB of
regenerable wavefunctions to `/home` and hit quota.

Important nuance: the filtered periodic sync is not an arbitrary crash
checkpoint. QE restart still requires a clean QE stop. Excluding `.wfc*` is what
keeps `/home` alive, but it also means the `/home` copy during the middle of an
SCF iteration is not guaranteed to be restartable by itself.

Validated Fe6Co2Ge lesson: for the full `vc-relax` run on 2026-05-25/26, this
filtered sync was enough to restart after a clean `max_seconds` stop. The
restart-critical `/home` state contained `fe6co2ge_relax.save/`,
`fe6co2ge_relax.bfgs`, `fe6co2ge_relax.update`, and small restart markers; the
large `.wfc*` files were not synced. The restart re-did some electronic work but
continued the BFGS relaxation correctly and converged.

## Walltime + graceful restart

Both mechanisms must line up:

1. In `&CONTROL`: `max_seconds = 85000` (for a 24 h job, ≈ SLURM walltime − 1400 s).
   QE enters its clean-stop path after `max_seconds` CPU time and writes restart
   state before exit if it has enough time. The official docs explicitly warn
   that the clean stop and file writing can take a while, so lower this to
   `82800`–`84000` if final sync ever gets close to walltime.
2. In SLURM: `#SBATCH --signal=B:USR1@600` sends `SIGUSR1` 600 s before walltime.
   The current template traps this only to force-sync. It does **not** make QE
   stop cleanly; `max_seconds` or a real `.EXIT` file must do that.

`restart_mode='restart'` rules (from QE docs):
- Previous run must have stopped cleanly via `max_seconds` OR a file named
  `$PREFIX.EXIT` in QE's working directory or `outdir`.
  A SIGKILL'd job cannot be restarted.
- Same number of MPI processes and same `-nk` parallelization.
- All QE restart files present in `$outdir/$prefix.save` / the data directory.
  With the filtered sync above, do not assume a live mid-SCF `/home` copy is a
  complete restart checkpoint.

Validated Fe6Co2Ge lesson: after job `3155526` stopped cleanly at `max_seconds`,
dependent restart job `3163032` restored the synced state, auto-patched
`restart_mode='restart'`, and continued the same `vc-relax` through convergence.
So this restart recipe is validated for the Fe6Co2Ge scalar-relativistic
relaxation workflow, provided the previous stop is clean and the same MPI /
`-nk` layout is reused.

Auto-detect restart in your SLURM script:

```bash
if [[ -d "$SHARED_TMP/$PREFIX" ]] && [[ -n "$(ls -A "$SHARED_TMP/$PREFIX" 2>/dev/null)" ]]; then
  rsync -a "$SHARED_TMP/$PREFIX/" "$LOCAL_TMP/$PREFIX/"
  sed -i 's/restart_mode      = "from_scratch"/restart_mode      = "restart"/' \
      "$LOCAL_CASE/$INPUT"
fi
```

To stop a job *now* but still allow restart, create the exit file where the
running QE process can see it on the compute node:

```bash
JOB=<jobid>
PREFIX=fe6co2ge_relax
ssh cosmos-pkf.lunarc.lu.se \
  "srun --jobid=$JOB --overlap bash -lc 'touch /local/slurmtmp.$JOB/qe_case/tmp/$PREFIX/$PREFIX.EXIT'"
```

Touching `$SHARED_TMP/$PREFIX/$PREFIX.EXIT` in `/home` is not enough for a
currently running job, because the template only syncs `/local` back to `/home`
during the run, not the other way around.

After touching `.EXIT`, verify QE actually banked a restartable state:

```bash
ssh cosmos-pkf.lunarc.lu.se \
  "srun --jobid=$JOB --overlap bash -lc 'tail -80 /local/slurmtmp.$JOB/qe_case/<input>.out'"

ssh cosmos-pkf.lunarc.lu.se \
  "find \$HOME/Edo/Magnets/validation/<case>/tmp/<prefix> -maxdepth 3 \
     \( -name '<prefix>.save' -o -name charge-density.dat -o -name data-file-schema.xml \) -print"
```

The output you want is a QE clean-stop trail such as:

```text
Program stopped by user request
Writing config to output data dir ./tmp/<prefix>/<prefix>.save/ :
XML data file, charge density
JOB DONE.
```

If you do not see `.save/charge-density.dat` on `/home`, assume the next job
cannot resume the SCF.

## Runtime budgeting for multi-step jobs

Do not submit a production script until the time budget has an explicit margin:

```text
requested walltime >= worst-case SCF + NSCF[001] + NSCF[100] + sync/cleanup margin
```

For expensive metallic magnets, "almost converged" can still mean hours. A tight
`conv_thr` can make the final decade of residual reduction dominate the run.

Validated Fe6Co2Ge Tier 2 lesson from 2026-05-29:

- Relaxed-cell 8x8x6 scalar SCF used 114 k-points and `conv_thr=1.0d-9`.
- It reached only iteration 28/29 after 23 h 25 m, with estimated accuracy
  around `1.9e-9 Ry`, just above the `1e-9` target.
- There was no usable `.save/charge-density.dat` until a manual `.EXIT` was
  touched on the compute node.
- The original 24 h script attempted SCF + two SOC NSCFs in one allocation. This
  was undersized by construction.

Rules:

- Use 48 h or more for this Tier 2-style SCF + NSCF workflow, or split it into
  separate SCF and NSCF jobs.
- If a pending restart job inherits the same too-short walltime, fix it before
  it starts. `scontrol update JobId=<jobid> TimeLimit=2-00:00:00` can extend a
  pending job if Slurm allows it. Patching QE input files in the case directory
  before the job starts also works because the script stages them at runtime.
- Patching the submit script after `sbatch` usually does **not** change an
  already queued job's cached script body. Use `scontrol` for job metadata
  such as time limit, or `scancel` + `sbatch` if the script body itself must
  change.
- If there is less than one slow iteration of walltime left and no `.save/`
  exists, touch `.EXIT` immediately. Banking a clean restart point is better
  than letting Slurm kill the job and losing the whole SCF.

## When Slurm requeues you (not your code)

`REQUEUED` is **not** the same as `CANCELLED`. In `sacct`:

- `CANCELLED by <uid>` — a user or admin killed your job.
- `REQUEUED` — Slurm itself put the job back in the queue and re-ran it
  under the **same JobID**. Causes: slurmctld outage / restart, node
  drain, preemption, scheduler hiccup. Not your fault, not the
  calculation's fault.

When Slurm requeues a job, common signs are:

- `<jobid>.batch CANCELLED 0:9` — SIGKILL on the still-running batch step
  before requeueing.
- A second row in `sacct -j <jobid> -D` showing the new incarnation
  starting on a different node.
- `SlurmdStartTime` on the affected node may have moved forward (`scontrol show
  node <name>`) if slurmd was bounced.

Diagnose with:
```bash
sacct -j <jobid> -D --format=JobID,State,Start,End,NodeList,ExitCode -P
scontrol show node <nodelist> | grep -E "SlurmdStartTime|BootTime"
```

**Validated 2026-05-28 Fe6Co2Ge Tier 2 incident:** the first incarnation
of job `3182375` ran 18 h 51 m on cx07, then was REQUEUED at 11:36 CEST
during a controller-side glitch. The batch step was SIGKILLed mid-SCF.
The second incarnation restarted on cx10 at 11:39 with a fresh SCF — all
18 h were lost. cx07's slurmd was restarted at 13:31 the same day as
cleanup. MaxRSS was 8.6 GB vs. 64 GB requested (not OOM).

**Two consequences for SLURM script design:**

1. **The default `%x-%j.out` log is overwritten on requeue.** Slurm
   reuses the same JobID, opens the same logfile in truncate mode, and
   the previous incarnation's output is gone — forensics lost. Always
   use `#SBATCH --open-mode=append` on long jobs. Both incarnations then
   land in one logfile, each with its own start banner.

2. **Do not rely on mid-SCF requeue recovery.** With the filtered `/home`
   sync used here, a SIGKILL in the middle of an SCF is not a reliable
   restart point. In the 2026-05-28 incident, the synced state contained
   `.mix*` files but no usable `.save/charge-density.dat`, so QE had
   nothing restart-critical to preserve. The safe restart boundary is a
   clean QE stop via `max_seconds` or `.EXIT`, or a completed SCF whose
   `.save/` has been synced. Mitigations: keep walltime well above expected
   SCF time; for very expensive settings, consider a cheaper first run
   (for example, a smaller k-mesh) to obtain a converged `.save/` that a
   denser run can read.

**The primary script itself must be restart-aware.** A dependent
"restart" script that only kicks in via `--dependency=afterany:` does
not help if Slurm requeues the *primary* — same JobID, same cached
script, no dependency triggered. The primary must, on every start,
check for prior SCF / NSCF state on /home and skip-or-resume steps. The
auto-detect logic from the "Walltime + graceful restart" section
belongs in **every** long-running QE submit script, not just dependent
ones. Reference implementations: `validation/fe6co2ge_relax/vc_relax.slurm`
for a local committed template, and `validation/fe6co2ge_tier2/tier2_k08.slurm`
on the cluster checkout after the 2026-05-28 patch.

**One more gotcha after a requeue:** Slurm only re-reads the submit
script at submission time. Patching the on-disk script does **not**
update a job already in the queue (PENDING or RUNNING). To pick up a
fix, `scancel` and `sbatch` again — that loses any in-flight progress
but is the only way to push a script change into an already-queued
job.

## `disk_io` — I/O level vs. restart expectations

| Value | Official behavior | Practical consequence |
|---|---|---|
| `none` | Do not save anything to disk. | No restart data. |
| `minimal` | Save only XML data at convergence. | Not useful for interrupted relax restarts. |
| `nowf` | Save XML + charge density at convergence, never wavefunctions. | Official docs say interrupted restart is not possible. |
| `low` | Save charge at each SCF step; keep wavefunctions in RAM; write wavefunctions only at the end in portable format. | Lower I/O, higher RAM. Not a per-iteration wavefunction checkpoint. |
| `medium` | Save charge at each SCF step; keep wavefunctions on disk only when needed for multi-k-point-per-process memory pressure; write final wavefunctions in portable format. | QE default for non-SCF/relax-like cases. |
| `high` | Save charge at each SCF step; keep wavefunctions on disk in distributed format; save mixing data. | Heavy scratch use. QE docs say use only with a good reason, and it is no longer required for restart. |

For this LUNARC workflow, `high` is acceptable only because `/local` has enough
space and we want frequent node-local state during a long metallic vc-relax. It
is not a QE restart requirement. If I/O becomes the bottleneck, test `medium`;
keep `nowf`, `minimal`, and `none` away from interrupted-restart workflows.

## Parallelization — counterintuitive for small systems

For a 9-atom transition-metal cell at PBEsol 75 Ry, 47 IBZ k-points:

| Setup | Time / first SCF iter |
|---|---|
| 24 cores, `-nk 12` (2 cores/pool) | ~20 min |
| 48 cores, `-nk 12` (4 cores/pool) | ~25 min |

**Doubling cores does *not* halve wall time** for small systems on one NUMA node — memory bandwidth saturates first. Going 24 → 48 cores gave us ≈ same speed.

Rules of thumb:
- Choose `npool` = `-nk N` so that each pool has 4–10 k-points. (Total IBZ k-pts ÷ N.)
- 2–4 cores per pool for systems < ~20 atoms.
- Don't waste cores trying to scale a 9-atom job — the compute is too small.

## Thread oversubscription — the silent 5× slowdown (read this)

This is the single most expensive bug we hit, and it hid for the entire
campaign. The QE binary links a threaded BLAS (OpenBLAS in the LUNARC
`foss-2023a` toolchain). If you launch 48 MPI ranks and do **not** cap the BLAS
threads, *each* rank spawns its own pool of BLAS threads. 48 ranks × ~5 threads
fight over 48 cores → the node load average climbs to ~225 and every linear
algebra call thrashes on context switches. The job still "runs" and still makes
progress, so nothing errors out — it just goes ~5× slower than it should.

**This is what made our SCF iterations take 20–50 min instead of single-digit
minutes**, which in turn caused the 24 h walltime to be too short, which caused
the whole Tier 2 walltime crisis. Fixing the threads fixes the root cause.

**The fix — put these six lines before `mpirun`, in every QE submit script:**

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

For a 9-atom cell, pure MPI (`OMP_NUM_THREADS=1`, parallelism via `-nk`) is what
you want anyway — there is no reason to thread the BLAS. Only revisit threading
for genuinely large cells where a hybrid MPI+OpenMP layout is deliberate, and
even then set the thread count explicitly and bind ranks.

**Diagnose it on a running job** (load should be ≈ ntasks, per-rank CPU ≈ 100%):

```bash
JOB=<jobid>
srun --jobid=$JOB --overlap bash -lc '
  uptime                                          # load avg vs core count
  ps -u $USER -o pcpu,stat,comm | grep pw.x | head # pcpu >100% = multithreaded rank
  tr "\0" "\n" < /proc/$(pgrep -u $USER pw.x | head -1)/environ | grep OMP_NUM_THREADS
'
```

Healthy: `pcpu ≈ 99`, load ≈ 48, `OMP_NUM_THREADS=1`.
Broken: `pcpu = 164` (or more), load ≫ 48, `OMP_NUM_THREADS` absent.

Validated 2026-05-29: the relaxed-cell Tier 2 SCF was running with no thread
caps on cx10 — load average **225**, per-rank CPU **164%**, iteration 3 stalled
for 27 min after two fast ones. Resubmitting the same job (resumed from the same
`/home` charge-density checkpoint) with the six exports above moved it to cx05 at
load **42**, per-rank CPU **99%**, `OMP_NUM_THREADS=1`. Pure win, zero downside —
the restart re-randomizes wavefunctions from the saved density anyway.

## Noncollinear SOC SCF convergence (the Tier 4 saga — read before any SOC MAE)

Self-consistent SOC MAE (two full `noncolin`+`lspinorb` SCFs, magnetization along
[001] and [100], take the **total-energy** difference) is **far harder to
converge** than the collinear scalar SCF or the force-theorem NSCF. On
Fe6Co2Ge it took six failed configurations to crack. The lessons:

**Failure signature.** Not gentle sloshing — *catastrophic divergence*: the
`estimated scf accuracy` explodes to 1e4–1e6 Ry within ~3–9 iterations, and the
**absolute magnetization blows up** (we saw 657 μB/cell on a 9-atom cell). Watch
`absolute magnetization` — it's the earliest warning signal, before the energy.

**Root causes (two, both must be fixed):**

1. **`mixing_beta` far too high.** The collinear scalar SCF converged at
   `mixing_beta=0.20`. Noncollinear SOC needed **`0.03`**. 0.2, 0.1 (both
   `local-TF` *and* `plain`), all diverged. Pair with `mixing_ndim=12`.

2. **Over-magnetized starting moment.** ← the actual unlock, and non-obvious.
   `starting_magnetization` is interpreted **two different ways** by QE:
   - values in **(−1, 1)** → spin polarization *per valence electron* (fractional)
   - values **≥ 1** → the starting moment *in absolute μB per site*

   With the fractional form, `starting_magnetization(Fe)=0.6` gave a ~27 μB/cell
   start (Fe sites ~5.7 μB each = 0.6 × ~14 valence e⁻) versus the true ~17 μB —
   and that over-magnetized start *fed the divergence*. Switching to **absolute**
   moments `Fe=2.2, Co=1.8` (→ 6×2.2 + 2×1.8 ≈ 16.8 μB) gave an iteration-1
   moment of 16.2 μB and a clean monotonic descent. **Verify the interpretation
   empirically**: check the iter-1 `total magnetization`; if you set 2.2 and get
   a moment in the hundreds, QE read it fractionally and you must revert. (QE
   `INPUT_PW` docs: starting_magnetization ≥ 1 is the site moment in μB.)

**The winning recipe (validated 2026-05-30, Fe6Co2Ge relaxed cell):**
```
starting_magnetization(Fe) = 2.2     ! absolute μB/site, targets the true ~17 μB
starting_magnetization(Co) = 1.8
mixing_mode  = 'local-TF'
mixing_beta  = 0.03
mixing_ndim  = 12
degauss      = 0.04                   ! looser smearing for stabilization
conv_thr     = 1.0d-6                 ! loose first; tighten by restart afterward
```
from scratch (NOT seeded — see below), `angle1=0` for [001], `angle1=90` for
[100]. This descended 0.38 → 0.01 Ry monotonically over 15 iters with the moment
pinned at 16.8 μB on z.

**The two-stage convergence (this is the actual procedure — do it deliberately,
not by trial and error).** The gentle β=0.03 that you *need* to avoid the
divergence then **plateaus** at ~1–2×10⁻³ Ry and refuses to go lower. That
plateau is ≈ the size of the MAE itself, so it is *not* good enough. To break it:
1. Run β=0.03 until it plateaus (~25–40 iters, residual ~1e-3 Ry, moment stable).
2. Clean-stop with `.EXIT` to bank the charge (see "Walltime"); the `.save` is
   the restart seed.
3. **Restart from that `.save` with the mixing history reset and β bumped to
   0.05** (`startingpot='file'`, `restart_mode='from_scratch'` so the Broyden
   history starts clean). This punches through the plateau: ~1e-3 → ~1e-5 Ry in
   ~10–15 iters. Near convergence β=0.05 is safe; the divergence risk was only
   from the far-from-solution *start*.

**Use `conv_thr=1e-5`, not 1e-6/1e-8.** 1e-5 Ry ≈ 0.13 meV, already ~140× below
the ~18 meV MAE — more than enough for the energy *difference*. Chasing 1e-6 is
pure time-burn: without synced wavefunctions this SOC SCF struggles to *mark*
convergence below ~1e-5 (the residual hovers ~1–3e-5 and re-randomized wfc on
each restart add noise). We wasted ~an hour banking/re-thresholding/resubmitting
to chase a marker that doesn't change the answer. Set `conv_thr=1e-5` from the
start of the β-bump stage and let QE print its convergence marker.

**Realistic effort: ~2 passes per direction** (β=0.03 stabilize → reset-mix β=0.05
finish at conv_thr=1e-5), 4 SCF segments total for the MAE. Not the 8-attempt
saga we actually ran — most of that was learning this recipe live plus the
precision-chasing above.

**Restart-condition bug we hit:** the wrapper decided "resume vs from-scratch" by
grepping `iteration #` in the `/home` output file — but a re-synced/cold-started
output may not contain it, so it wrongly restarted from scratch and lost the
banked charge. **The correct restart criterion is the presence of
`$prefix.save/charge-density.dat`**, not a string in the output. Gate on the
`.save`.

**Do NOT seed a directional SOC SCF from the collinear charge.** Copying the
scalar `.save` into the SOC prefix + `startingpot='file'` *does* read the charge
(iter-1 accuracy ~0.1 Ry, great for convergence) — but it places the
magnetization on a **fixed axis (x)**, overriding `angle1`. Both [001] and [100]
then collapse to the same axis → E[001] ≈ E[100] → MAE falsely ≈ 0. Seeding is
only usable *with* a direction constraint (below). From-scratch respects
`angle1`, so for the clean unconstrained MAE, start from scratch.

**`lforcet` is force-theorem only — keep it OFF for self-consistent SOC.** It's
the flag the Tier 2 NSCFs used. Setting it in the Tier 4 SCF would re-run the
force-theorem method and defeat the cross-check.

**For smeared metallic SCF-SOC total-energy differences, report both free and
internal energies.** In QE smearing runs, the `!  total energy` line is the
free-energy-like quantity `F`. QE also prints the internal-energy-like value
`E = F + TS` as `the total energy is the sum of ...`. For small smearing these
should approach the same MAE, but at `degauss=0.04` they can differ enough to
matter. Do not compare a force-theorem band-energy MAE to only one SCF-SOC
number without stating whether it is `Delta F` or `Delta E=Delta(F+TS)`.

**Hard-axis direction can rotate.** [001] (easy axis) is a minimum, so the moment
stays on z. [100] (hard axis) is only a stationary point by symmetry — the
self-consistent moment *can* rotate back toward the easy axis during the SCF. So
for the [100] run, **monitor the `mz` component**: if it grows from ~0, the
unconstrained energy is not the [100] endpoint. The fix is
`constrained_magnetization='total direction'` with `fixed_magnetization(3)` as
the target polar angle theta in degrees — `0` for [001], `90` for an in-plane
[100] start set by `angle2=0` (plus `lambda` and `report=1`). QE also has
`constrained_magnetization='total'`, where `fixed_magnetization(1:3)` is a
Cartesian magnetization vector. Do not mix these two input conventions. For
direction constraints the penalty should vanish when the moment aligns, so the
reported total energy is physical if the final penalty is negligible. QE
troubleshooting: if a constrained run won't converge, lower `lambda`, then
restart with larger `lambda`.

**Methodology that saved hours:** validate *early*. After each config change,
watch the first 10–20 iterations (`estimated scf accuracy` trend + `total/
absolute magnetization`) instead of waiting for walltime. Test **one** direction
before committing both. A divergent SOC SCF is obvious by iter ~5.

**Smearing note for the cross-check:** the converging recipe uses `degauss=0.04`
vs the force-theorem's `0.02`. Treat this as a real comparability caveat, not
just bookkeeping. If SCF-SOC and force theorem disagree badly, first rerun the
cheap force-theorem diagnostic with `degauss=0.04` in the scalar SCF and both
`lforcet` NSCF inputs, changing only prefixes/output names to preserve the old
result. If the force-theorem MAE stays near the `0.02` value, smearing is not
the explanation and the SCF-SOC setup/convergence needs scrutiny. If it
collapses, the material's MAE is strongly smearing-sensitive and requires a
smearing-convergence study before any headline claim.

## Iteration timing baseline

**Caveat — the numbers in this section were measured *before* the thread
oversubscription bug was found (2026-05-29), so they are inflated by roughly 5×.**
They are kept as the historical worst case; with `OMP_NUM_THREADS=1` (see the
section above) expect per-iteration times several times shorter. Re-measure on a
properly thread-capped run before trusting any of these figures for walltime
budgeting.

For a 9-atom Fe-Co-X cell, PBEsol, 75 Ry, 6×6×4 k-mesh, 48 cores:

| Phase | Wall time |
|---|---|
| Setup (pre-iter-1) | ~3 min |
| Iter 1 (random wfcs) | ~20–25 min |
| Iter 2–5 (loose `ethr`) | ~5–10 min each |
| Iter 5–15 (tight `ethr`, peak) | ~15–30 min each |
| Iter 15–23 (converging) | ~10–15 min each |
| **Full SCF cycle (~23 iters to `conv_thr=1e-8`)** | **~7 hours** |
| **vc-relax (10–15 BFGS steps)** | **20–30 hours** |

Plan walltime + `max_seconds` accordingly. 24 h is tight for a single vc-relax — use 48 h or expect to restart.

Do not extrapolate the 6x6x4 baseline blindly to denser grids. The relaxed-cell
Tier 2 SCF at 8x8x6, 114 k-points, and `conv_thr=1.0d-9` reached iteration
28/29 after 23 h 25 m and still had not formally converged. Tight thresholds
and denser k-meshes need their own walltime budget.

Actual Fe6Co2Ge `vc-relax` result (2026-05-25/26): two 24 h submissions were
needed. The first submission reached a clean `max_seconds` stop after several
BFGS steps; the dependent restart converged the BFGS relaxation. The restart
output reports:

- `bfgs converged in 9 scf cycles and 8 bfgs steps`
- `Final enthalpy = -2254.5766483363 Ry`
- final `Total force = 0.000051 Ry/Bohr`, below `forc_conv_thr = 1.0d-4`
- final pressure `P = 0.02 kbar`, below `press_conv_thr = 0.1`
- `JOB DONE`

Important nuance: QE began the extra final SCF at the relaxed geometry after
BFGS convergence, but `max_seconds` interrupted that final SCF at iteration 10.
This does **not** undo the converged geometry; it means the next production step
should be a clean standalone SCF on the final relaxed coordinates before doing
force-theorem MAE.

## What the iter output actually means

QE buffers output aggressively. Long silence ≠ stuck.

- `Real-time Memory Report at c_bands before calling an iterative solver`
  = Davidson is starting/running for this iter. Next print only comes when Davidson finishes.
- Iter 1 from random wfcs prints *nothing* between "Self-consistent Calculation" and the iter-1 energy line (~20 min later).
- Verify health: `srun --jobid=$JID --overlap ps -u $USER -o pcpu,stat,cmd | grep pw.x` — processes at ~100% CPU in `Rl` state = computing.

## vc-relax input — minimum viable

```fortran
&CONTROL
  calculation       = 'vc-relax'
  max_seconds       = 85000             ! for 24 h SLURM, ≈ walltime − 1400 s
  prefix            = 'my_prefix'
  pseudo_dir        = './pseudo'
  outdir            = './tmp/my_prefix'
  disk_io           = 'high'            ! LUNARC /local choice; not required by QE for restart
  verbosity         = 'high'
  etot_conv_thr     = 1.0d-5            ! Ry
  forc_conv_thr     = 1.0d-4            ! Ry/Bohr
  nstep             = 100
  restart_mode      = 'from_scratch'    ! auto-flipped by SLURM if checkpoint exists
/
&SYSTEM
  ibrav             = 0
  nat               = ...
  ntyp              = ...
  input_dft         = 'pbesol'
  ecutwfc           = 75                ! PSlibrary PBEsol Fe/Co/Ge: 75 Ry plenty
  ecutrho           = 600               ! 8× ecutwfc for USPP
  occupations       = 'smearing'
  smearing          = 'mv'              ! Marzari-Vanderbilt cold smearing
  degauss           = 0.02              ! Ry — metals
  nspin             = 2                 ! magnetic
  starting_magnetization(1) = 0.60      ! Fe
  starting_magnetization(2) = 0.55      ! Co
  starting_magnetization(3) = 0.00      ! Ge / non-magnetic species
/
&ELECTRONS
  conv_thr          = 1.0d-8            ! 1e-9 is overkill for forces — costs 2× time
  electron_maxstep  = 200
  diagonalization   = 'david'
  mixing_mode       = 'local-TF'
  mixing_beta       = 0.20
/
&IONS
  ion_dynamics      = 'bfgs'
/
&CELL
  cell_dynamics     = 'bfgs'
  press             = 0.0
  press_conv_thr    = 0.1               ! kbar
  cell_dofree       = 'all'             ! full optimization
/
```

Convergence-threshold units (per official QE docs):
- `forc_conv_thr` — Ry/Bohr (atomic units)
- `etot_conv_thr` — Ry (atomic units)
- `press_conv_thr` — kbar

## SLURM script — required safety features

See `validation/fe6co2ge_relax/vc_relax.slurm` on the LUNARC checkout for the
working full-relax template. The non-obvious pieces:

1. **Preflight check** on `/home` free space — abort before launching QE.
2. **Stage input + pseudos to `/local`** — avoid /home I/O during compute.
3. **Restart auto-detect** — detect existing checkpoint, restore, patch `restart_mode`.
4. **Periodic sync every 10 min** of restart-critical files only (filter out `.wfc*`).
5. **`SIGUSR1` trap** at T-600 s for backup force-sync only; clean QE stop
   still comes from `max_seconds` / `.EXIT`.
6. **`EXIT`/`TERM`/`INT` trap** for final sync.
7. **QE output → /local during run**, copy to /home at end.
8. **`#SBATCH --open-mode=append`** — preserves the previous incarnation's
   log on Slurm requeue. Default truncates and forensics are lost. See
   "When Slurm requeues you" above.
9. **Primary script is restart-aware too**, not just the dependent
   restart. Slurm can requeue the primary under the same JobID; it must
   skip-or-resume on every start, not always begin `from_scratch`.
10. **Walltime covers every step in the script** — SCF plus NSCFs plus final
    analysis. If that is hard to estimate, split the workflow into separate
    jobs with explicit dependencies.
11. **Emergency `.EXIT` recipe documented and tested** — if the job is near
    walltime with no `.save/`, bank a clean restart point instead of waiting for
    Slurm to kill it.
12. **Thread caps before `mpirun`** — the six `*_NUM_THREADS=1` exports (see
    "Thread oversubscription"). Missing these is invisible (no error, just ~5×
    slower); confirm with `uptime` / per-rank `pcpu` on the running job.

## Debugging a running job

```bash
JOB=<jobid>

# Status
squeue -j $JOB -o "%i %T %M %L"

# Live peek (cannot SSH compute nodes directly)
srun --jobid=$JOB --overlap bash -c '
  wc -l /local/slurmtmp.'$JOB'/qe_case/<input>.out
  tail -20 /local/slurmtmp.'$JOB'/qe_case/<input>.out
  ps -u $USER -o pcpu,rss,etime,stat,cmd | grep pw.x | head -5
'

# Per-iter timing (after a few iters have completed)
srun --jobid=$JOB --overlap bash -s "$JOB" <<'EOF'
JOBID="$1"
awk '/iteration #/ {iter=$3}
     /total cpu time spent up to now/ {
       if(prev>0) printf "iter %s  dt %.1f min  cum %.1f min\n", iter, ($NF-prev)/60, $NF/60
       prev=$NF
     }' /local/slurmtmp.${JOBID}/qe_case/<input>.out
EOF

# Graceful pre-walltime stop (preserves restart state)
ssh cosmos-pkf.lunarc.lu.se \
  "srun --jobid=$JOB --overlap bash -lc 'touch /local/slurmtmp.$JOB/qe_case/tmp/<prefix>/<prefix>.EXIT'"

# Check whether a restartable state has reached /home
ssh cosmos-pkf.lunarc.lu.se \
  "find \$HOME/Edo/Magnets/validation/<case>/tmp/<prefix> -maxdepth 3 \
     \( -name '<prefix>.save' -o -name charge-density.dat -o -name data-file-schema.xml \) -print"
```

### Stopping a runaway sync without killing the compute

Slurm reads the batch script once at submission. If a *running* job has a bug
in its periodic-sync function (e.g. an exclude pattern that misses `wfc*.dat`
and floods `/home`), you cannot fix it by editing the script on disk — the
running job uses the cached copy. You also do not want to `scancel`, because the
compute (`mpirun pw.x` on `/local`) is fine and may represent hours of work.

The fix: kill **only** the background sync subshell, leaving the compute and the
main script alive. Validated 2026-05-29 (the Tier 2 k-sweep was mirroring tens of
GB of regenerable `wfc*.dat` to `/home` every 10 min and filling quota).

```bash
JOB=<jobid>
srun --jobid=$JOB --overlap bash -lc '
  # the sync loop is "(while true; do sleep 600; sync_back; done) &"
  # so its subshell is the PARENT of the sleep, a child of slurm_script,
  # and a SIBLING of mpirun — never the main script itself.
  SLEEP=$(pgrep -f "sleep 600" | head -1)          # ignore your own probe shell
  SUB=$(ps -o ppid= -p $SLEEP | tr -d " ")
  ps -o pid,ppid,comm -p $SUB                       # verify before killing
  kill $SUB $SLEEP
'
```

Then verify the main `slurm_script` and all `pw.x` ranks are still alive, and
that no `sleep 600` remains. Harvest results directly from `/local`
(`/local/slurmtmp.$JOB/qe_case/*.out`) rather than the now-stale `/home` copies.

**Caveat:** the script's `EXIT`/`TERM` trap still runs one final `sync_back` when
the job ends, so the bad files reappear on `/home` once — prune them again after
the job finishes:

```bash
find $HOME/Edo/Magnets/validation/<case>/tmp -name 'wfc*.dat' -delete
```

This is safe only because compute lives on `/local`: a full `/home` quota is
disruptive but never corrupts the calculation. The converged charge density and
`.out` files are always recoverable from `/local` while the job is alive.

## Mistakes we already made — don't repeat

1. **`#SBATCH -A lu2025-7-16`** — rejected. Omit.
2. **`max_seconds = 40000` with SLURM walltime 24 h** — wasted 13 h per submission.
3. **Assumed 96 cores / node** — actually 48. SLURM rejected with "node configuration not available".
4. **Treating `disk_io = 'high'` as magic checkpointing** — QE docs say clean
   stop is what matters; `high` increases scratch use and stores distributed
   wavefunctions. With filtered sync, mid-iteration `/home` state is not a full
   restart checkpoint.
5. **Doubled MPI processes expecting 2× speedup** — memory-bandwidth-bound on 9-atom cell; got ~10 % speedup.
6. **`ecutwfc = 80`, `conv_thr = 1e-9`** — overkill; cost 2× wall time vs. proven `ecutwfc = 75`, `conv_thr = 1e-8`.
7. **Unfiltered or under-filtered `rsync` to /home** — historical quota crash.
   Always exclude `.wfc*`, `wfc*.dat`, `.igk*`, `.hub*`, and `_iotk_*`.
8. **Default `%x-%j.out` log silently overwritten on REQUEUE** —
   2026-05-28 Tier 2 incident: 18 h log on cx07 lost when job requeued
   to cx10 under the same JobID. Always set `#SBATCH
   --open-mode=append`.
9. **Primary script not restart-aware** — same incident:
   `tier2_k08.slurm` was hard-coded `restart_mode='from_scratch'` and
   never auto-detected prior state. Only the dependent
   `tier2_k08_restart.slurm` did. When the primary itself got requeued
   by Slurm, it restarted from zero. Both scripts must be
   restart-aware.
10. **Cramming SCF + two NSCFs into a 24 h Tier 2 allocation** —
    2026-05-29 incident: relaxed-cell 8x8x6 SCF with `conv_thr=1e-9`
    consumed essentially the whole 24 h job before formal convergence.
    The workflow needed 48 h or separate SCF/NSCF jobs from the start.
11. **Letting a pending restart inherit the same bad limits** — if the first
    job proves the walltime is undersized, extend the pending job with
    `scontrol update JobId=<jobid> TimeLimit=...` if allowed, patch input-file
    `max_seconds` before the job starts, or cancel and resubmit.
12. **Waiting for Slurm to kill a nearly converged SCF** — if there is not
    enough time left for another slow iteration and no `.save/charge-density.dat`
    exists, touch `<prefix>.EXIT` on the compute node. A clean QE stop can write
    a restartable `.save/`; a scheduler kill may leave only useless `.mix*`
    files on `/home`.
13. **Running 48-rank QE without capping BLAS threads** — 2026-05-29 incident:
    no `OMP_NUM_THREADS=1`, so OpenBLAS spawned threads per rank and
    oversubscribed cx10 ~5× (load 225, per-rank CPU 164%). Every iteration ran
    ~5× slower than necessary, which is the real reason the SCF kept colliding
    with walltime. This was invisible for the whole campaign because the job
    never errors — it just crawls. Always export the `*_NUM_THREADS=1` set
    before `mpirun`; the timing-baseline numbers above were all measured under
    this bug and are ~5× too high.
14. **Reusing collinear SCF settings for a noncollinear SOC SCF** — 2026-05-30
    Tier 4: `mixing_beta=0.2` and fractional `starting_magnetization=0.6` (fine
    for the scalar SCF) made the SOC SCF diverge to 1e6 Ry with the moment
    blowing up to 657 μB. Fix: `mixing_beta=0.03`, `mixing_ndim=12`, and
    **absolute** starting moments (`≥1` ⇒ μB/site, e.g. Fe=2.2/Co=1.8). See
    "Noncollinear SOC SCF convergence".
15. **Seeding a directional SOC SCF from the collinear charge** — same campaign:
    `startingpot='file'` reads the charge (great for convergence) but pins the
    magnetization on a fixed axis, silently overriding `angle1`, so both [001]
    and [100] sample the same direction and the MAE comes out ≈ 0. Seed only
    with `constrained_magnetization`, or run from scratch.
16. **Leaving `lforcet=.true.` in a self-consistent SOC SCF** — that is the
    force-theorem flag; in a Tier 4 total-energy run it defeats the entire
    point of the cross-check. Keep it off.
17. **Comparing smeared SCF-SOC energies without the entropy term** — in QE
    metallic smearing, the `!  total energy` line is the free-energy-like
    quantity `F`, while the internal-energy-like `E=F+TS` is printed separately
    as `the total energy is the sum of ...`. For SCF-SOC MAE diagnostics, report
    both `Delta F` and `Delta E`; a near-zero `Delta F` alone is not the whole
    story at large `degauss`.

## File layout

```
validation/<case>/
├── pseudo/                  # or symlink to shared pseudo dir
├── <step>.in                # QE input
├── <step>.slurm             # SLURM script (use vc_relax.slurm as template)
├── <step>.out               # QE output (copied from /local at end)
├── tmp/<prefix>/            # checkpoint state synced from /local
│   └── <prefix>.save/       # restart-critical .xml + binary
└── .latest_jobid            # current/last SLURM jobid (for tooling)
```
