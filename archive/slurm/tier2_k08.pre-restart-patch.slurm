#!/bin/bash -l
#SBATCH -J fe6co2ge-t2-k08
#SBATCH -p lu48
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH -o /home/%u/Edo/Magnets/logs/%x-%j.out
#SBATCH --signal=B:USR1@600

set -uo pipefail

REPO_DIR="$HOME/Edo/Magnets"
CASE_DIR="$REPO_DIR/validation/fe6co2ge_tier2"

SCF_PREFIX="fe6co2ge_t2_scf"
SCF_IN="scf_k08.in"
N001_PREFIX="fe6co2ge_t2_n001_k08"
N001_IN="nscf_001_k08.in"
N100_PREFIX="fe6co2ge_t2_n100_k08"
N100_IN="nscf_100_k08.in"

LOCAL_ROOT="${SLURM_TMPDIR:-/local/slurmtmp.${SLURM_JOB_ID}}"
LOCAL_CASE_DIR="${LOCAL_ROOT}/qe_case"
SHARED_TMP_DIR="${CASE_DIR}/tmp"
LOG_DIR="$REPO_DIR/logs"

mkdir -p "$LOG_DIR" "$LOCAL_CASE_DIR" "$LOCAL_CASE_DIR/tmp" "$SHARED_TMP_DIR"

# Preflight
FREE_KB=$(df -k "$HOME" | awk "NR==2 {print \$4}")
FREE_GB=$(( FREE_KB / 1024 / 1024 ))
echo "[preflight] /home free: ${FREE_GB} GB"
[ $FREE_GB -lt 5 ] && { echo "[preflight] FATAL: < 5 GB free"; exit 2; }

# Stage all 3 inputs + pseudos
cp -L "$CASE_DIR"/$SCF_IN "$CASE_DIR"/$N001_IN "$CASE_DIR"/$N100_IN "$LOCAL_CASE_DIR/"
mkdir -p "$LOCAL_CASE_DIR/pseudo"
cp -L "$CASE_DIR"/pseudo/*.UPF "$LOCAL_CASE_DIR/pseudo/"

cd "$LOCAL_CASE_DIR"

# Sync filter: never propagate .wfc* / .igk* / .hub* to /home
SYNC_EXCLUDES=( --exclude="*.wfc*" --exclude="*.igk*" --exclude="*.hub*" --exclude="*_iotk_*" )

sync_back_one() {
  local prefix="$1"
  if [[ -d "$LOCAL_CASE_DIR/tmp/$prefix" ]]; then
    mkdir -p "$SHARED_TMP_DIR/$prefix"
    rsync -a --delete "${SYNC_EXCLUDES[@]}" \
      "$LOCAL_CASE_DIR/tmp/$prefix/" "$SHARED_TMP_DIR/$prefix/" 2>>"$LOG_DIR/sync-${SLURM_JOB_ID}.log" || true
  fi
}
sync_back_outputs() {
  for f in *.out; do
    [ -f "$f" ] && cp "$f" "$CASE_DIR/$f" 2>/dev/null || true
  done
}
sync_back_all() {
  sync_back_one "$SCF_PREFIX"
  sync_back_one "$N001_PREFIX"
  sync_back_one "$N100_PREFIX"
  sync_back_outputs
}

(while true; do sleep 600; sync_back_all; done) &
SYNC_PID=$!
trap "echo '[signal] USR1 received, force sync'; sync_back_all" USR1
trap "kill $SYNC_PID 2>/dev/null || true; sync_back_all" EXIT TERM INT

module load GCC/12.3.0 OpenMPI/4.1.5 QuantumESPRESSO/7.4.1
PW=/sw/pkg/QuantumESPRESSO/7.4.1/bin/pw.x
export OMPI_MCA_pml="ob1"
export OMPI_MCA_btl="self,vader,tcp"

NK=12
MPIRUN="mpirun --mca pml ob1 --mca btl self,vader,tcp -np ${SLURM_NTASKS}"

echo "================================================="
echo "Host:    $(hostname)"
echo "Tasks:   $SLURM_NTASKS, k-pools: $NK"
echo "Start:   $(date)"
echo "================================================="

# ===== Step 1: SCF =====
echo ""; echo "===== STEP 1: SCF (scalar relativistic, 8x8x6) ====="
SCF_OUT="scf_k08.out"
$MPIRUN $PW -nk $NK -in $SCF_IN > "$SCF_OUT" 2>&1
RC=$?
sync_back_all
[ $RC -ne 0 ] && { echo "SCF failed (rc=$RC)"; exit $RC; }
if ! grep -q "convergence has been achieved" "$SCF_OUT"; then
  echo "SCF did not converge"; tail -30 "$SCF_OUT"; exit 1
fi
echo "SCF converged."

# ===== Step 2: prep NSCF .save dirs by cloning SCF state =====
echo ""; echo "===== STEP 2: stage NSCF state ====="
for NSCF_PREFIX in $N001_PREFIX $N100_PREFIX; do
  mkdir -p "tmp/$NSCF_PREFIX"
  rm -rf "tmp/$NSCF_PREFIX/$NSCF_PREFIX.save"
  cp -r "tmp/$SCF_PREFIX/$SCF_PREFIX.save" "tmp/$NSCF_PREFIX/$NSCF_PREFIX.save"
done
echo "NSCF state staged."

# ===== Step 3: NSCF [001] =====
echo ""; echo "===== STEP 3: NSCF [001] (force-theorem SOC) ====="
N001_OUT="nscf_001_k08.out"
$MPIRUN $PW -nk $NK -in $N001_IN > "$N001_OUT" 2>&1
RC=$?
sync_back_all
[ $RC -ne 0 ] && { echo "NSCF [001] failed (rc=$RC)"; exit $RC; }

# ===== Step 4: NSCF [100] =====
echo ""; echo "===== STEP 4: NSCF [100] (force-theorem SOC) ====="
N100_OUT="nscf_100_k08.out"
$MPIRUN $PW -nk $NK -in $N100_IN > "$N100_OUT" 2>&1
RC=$?
sync_back_all
[ $RC -ne 0 ] && { echo "NSCF [100] failed (rc=$RC)"; exit $RC; }

# ===== Step 5: compute MAE =====
echo ""; echo "===== STEP 5: MAE summary ====="
E001=$(grep -E '^ eband, Ef' "$N001_OUT" | tail -1 | awk '{print $5}')
E100=$(grep -E '^ eband, Ef' "$N100_OUT" | tail -1 | awk '{print $5}')
echo "E_band [001] = $E001 eV"
echo "E_band [100] = $E100 eV"
python3 -c "
e001 = $E001   # eV, [001]
e100 = $E100   # eV, [100]
deV = e100 - e001
dmeV = deV * 1000.0
vol_ang3 = 98.67466
factor = 1.602176634e-22 / (vol_ang3 * 1e-30) / 1e6
mae_MJm3 = dmeV * 1e-3 * factor
print(f'eband[100] - eband[001] = {deV:+.10f} eV/cell = {dmeV:+.4f} meV/cell = {mae_MJm3:+.3f} MJ/m^3')
print(f'(reference: unrelaxed GNoME = +10.41 meV/cell = +15.93 MJ/m^3)')
"

echo ""
echo "End: $(date)"
exit 0
