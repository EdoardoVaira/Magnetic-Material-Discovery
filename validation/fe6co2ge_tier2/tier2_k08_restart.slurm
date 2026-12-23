#!/bin/bash -l
#SBATCH -J fe6co2ge-t2-k08-rs
#SBATCH -p lu48
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH -o /home/%u/Edo/Magnets/logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600

set -uo pipefail

REPO_DIR="$HOME/Edo/Magnets"
CASE_DIR="$REPO_DIR/validation/fe6co2ge_tier2"

SCF_PREFIX="fe6co2ge_t2_scf"
SCF_IN="scf_k08.in"
SCF_OUT="scf_k08.out"
N001_PREFIX="fe6co2ge_t2_n001_k08"
N001_IN="nscf_001_k08.in"
N001_OUT="nscf_001_k08.out"
N100_PREFIX="fe6co2ge_t2_n100_k08"
N100_IN="nscf_100_k08.in"
N100_OUT="nscf_100_k08.out"

LOCAL_ROOT="${SLURM_TMPDIR:-/local/slurmtmp.${SLURM_JOB_ID}}"
LOCAL_CASE_DIR="${LOCAL_ROOT}/qe_case"
SHARED_TMP_DIR="${CASE_DIR}/tmp"
LOG_DIR="$REPO_DIR/logs"

mkdir -p "$LOG_DIR" "$LOCAL_CASE_DIR" "$LOCAL_CASE_DIR/tmp" "$SHARED_TMP_DIR"

FREE_KB=$(df -k "$HOME" | awk "NR==2 {print \$4}")
FREE_GB=$(( FREE_KB / 1024 / 1024 ))
echo "[preflight] /home free: ${FREE_GB} GB"
[ $FREE_GB -lt 5 ] && { echo "[preflight] FATAL"; exit 2; }

# Stage inputs + pseudos
cp -L "$CASE_DIR"/$SCF_IN "$CASE_DIR"/$N001_IN "$CASE_DIR"/$N100_IN "$LOCAL_CASE_DIR/"
mkdir -p "$LOCAL_CASE_DIR/pseudo"
cp -L "$CASE_DIR"/pseudo/*.UPF "$LOCAL_CASE_DIR/pseudo/"

# If a previous SCF .save exists on /home, restore to /local
if [[ -d "$SHARED_TMP_DIR/$SCF_PREFIX" ]] && [[ -n "$(ls -A "$SHARED_TMP_DIR/$SCF_PREFIX" 2>/dev/null)" ]]; then
  mkdir -p "$LOCAL_CASE_DIR/tmp/$SCF_PREFIX"
  rsync -a "$SHARED_TMP_DIR/$SCF_PREFIX/" "$LOCAL_CASE_DIR/tmp/$SCF_PREFIX/"
  echo "[restart] restored SCF state from /home"
fi

cd "$LOCAL_CASE_DIR"

SYNC_EXCLUDES=( --exclude="*.wfc*" --exclude="*.igk*" --exclude="*.hub*" --exclude="*_iotk_*" )
sync_back() {
  for p in $SCF_PREFIX $N001_PREFIX $N100_PREFIX; do
    if [[ -d "$LOCAL_CASE_DIR/tmp/$p" ]]; then
      mkdir -p "$SHARED_TMP_DIR/$p"
      rsync -a --delete "${SYNC_EXCLUDES[@]}" \
        "$LOCAL_CASE_DIR/tmp/$p/" "$SHARED_TMP_DIR/$p/" 2>>"$LOG_DIR/sync-${SLURM_JOB_ID}.log" || true
    fi
  done
  for f in *.out; do
    [ -f "$f" ] && cp "$f" "$CASE_DIR/$f" 2>/dev/null || true
  done
}
(while true; do sleep 600; sync_back; done) &
SYNC_PID=$!
trap "echo '[USR1] force sync'; sync_back" USR1
trap "kill $SYNC_PID 2>/dev/null || true; sync_back" EXIT TERM INT

module load GCC/12.3.0 OpenMPI/4.1.5 QuantumESPRESSO/7.4.1
PW=/sw/pkg/QuantumESPRESSO/7.4.1/bin/pw.x
export OMPI_MCA_pml="ob1" OMPI_MCA_btl="self,vader,tcp"
NK=12
MPIRUN="mpirun --mca pml ob1 --mca btl self,vader,tcp -np ${SLURM_NTASKS}"

echo "================================================="
echo "Host:    $(hostname)  Start: $(date)"
echo "================================================="

# ===== Step 1: SCF (skip if already converged, else resume if checkpoint exists) =====
PREV_SCF_OUT="$CASE_DIR/$SCF_OUT"
SCF_DONE=0
if [[ -f "$PREV_SCF_OUT" ]] && grep -q "convergence has been achieved" "$PREV_SCF_OUT"; then
  echo "[step 1] SCF already converged in previous run; skipping."
  cp "$PREV_SCF_OUT" "$LOCAL_CASE_DIR/$SCF_OUT"
  SCF_DONE=1
elif [[ -d "$LOCAL_CASE_DIR/tmp/$SCF_PREFIX/$SCF_PREFIX.save" ]]; then
  echo "[step 1] SCF checkpoint found; resuming with restart_mode='restart'."
  sed -i 's/restart_mode      = .from_scratch./restart_mode      = "restart"/' "$LOCAL_CASE_DIR/$SCF_IN"
  $MPIRUN $PW -nk $NK -in $SCF_IN >> "$SCF_OUT" 2>&1
else
  echo "[step 1] No prior SCF state; running from scratch."
  $MPIRUN $PW -nk $NK -in $SCF_IN > "$SCF_OUT" 2>&1
fi
sync_back

if [[ $SCF_DONE -eq 0 ]]; then
  if grep -q "convergence has been achieved" "$LOCAL_CASE_DIR/$SCF_OUT"; then
    echo "[step 1] SCF converged."
    SCF_DONE=1
  else
    echo "[step 1] SCF did NOT converge in this run; aborting before NSCFs."
    exit 1
  fi
fi

# ===== Step 2: stage NSCF .save dirs from SCF =====
for P in $N001_PREFIX $N100_PREFIX; do
  mkdir -p "tmp/$P"
  if [[ ! -d "tmp/$P/$P.save" ]]; then
    cp -r "tmp/$SCF_PREFIX/$SCF_PREFIX.save" "tmp/$P/$P.save"
    echo "[step 2] staged tmp/$P/$P.save"
  else
    echo "[step 2] tmp/$P/$P.save already exists; reusing"
  fi
done

# ===== Step 3: NSCF [001] (skip if already complete) =====
PREV_N001_OUT="$CASE_DIR/$N001_OUT"
if [[ -f "$PREV_N001_OUT" ]] && grep -q "eband, Ef" "$PREV_N001_OUT"; then
  echo "[step 3] NSCF [001] already complete; skipping."
  cp "$PREV_N001_OUT" "$LOCAL_CASE_DIR/$N001_OUT"
else
  echo "[step 3] Running NSCF [001]..."
  $MPIRUN $PW -nk $NK -in $N001_IN > "$N001_OUT" 2>&1
  sync_back
fi

# ===== Step 4: NSCF [100] =====
PREV_N100_OUT="$CASE_DIR/$N100_OUT"
if [[ -f "$PREV_N100_OUT" ]] && grep -q "eband, Ef" "$PREV_N100_OUT"; then
  echo "[step 4] NSCF [100] already complete; skipping."
  cp "$PREV_N100_OUT" "$LOCAL_CASE_DIR/$N100_OUT"
else
  echo "[step 4] Running NSCF [100]..."
  $MPIRUN $PW -nk $NK -in $N100_IN > "$N100_OUT" 2>&1
  sync_back
fi

# ===== Step 5: MAE =====
E001=$(grep -E '^ eband, Ef' "$LOCAL_CASE_DIR/$N001_OUT" | tail -1 | awk '{print $5}')
E100=$(grep -E '^ eband, Ef' "$LOCAL_CASE_DIR/$N100_OUT" | tail -1 | awk '{print $5}')
echo "E_band [001] = $E001 eV"
echo "E_band [100] = $E100 eV"
python3 -c "
e001 = $E001
e100 = $E100
deV = e100 - e001
dmeV = deV * 1000.0
vol = 98.67466
factor = 1.602176634e-22 / (vol * 1e-30) / 1e6
print(f'eband[100] - eband[001] = {deV:+.10f} eV/cell = {dmeV:+.4f} meV/cell = {dmeV*1e-3*factor:+.3f} MJ/m^3')
print(f'(reference: unrelaxed GNoME = +10.41 meV/cell = +15.93 MJ/m^3)')
"
echo "End: $(date)"
