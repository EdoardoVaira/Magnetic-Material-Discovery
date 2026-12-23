#!/bin/bash -l
#SBATCH -J fe6co2ge-relax
#SBATCH -p lu48
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH -o /home/%u/Edo/Magnets/logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
# Note: --signal sends SIGUSR1 600s before walltime; we trap it to force-sync state

set -uo pipefail

REPO_DIR="$HOME/Edo/Magnets"
CASE_DIR="$REPO_DIR/validation/fe6co2ge_relax"
INPUT_FILE="vc_relax.in"
OUTPUT_FILE="vc_relax.out"
PREFIX="fe6co2ge_relax"

LOCAL_ROOT="${SLURM_TMPDIR:-/local/slurmtmp.${SLURM_JOB_ID}}"
LOCAL_CASE_DIR="${LOCAL_ROOT}/qe_case"
SHARED_TMP_DIR="${CASE_DIR}/tmp"
LOG_DIR="$REPO_DIR/logs"

mkdir -p "$LOG_DIR" "$LOCAL_CASE_DIR" "$LOCAL_CASE_DIR/tmp" "$SHARED_TMP_DIR"

# ---- Preflight: free space on /home (need ~5 GB safety) ----
FREE_KB=$(df -k "$HOME" | awk "NR==2 {print \$4}")
FREE_GB=$(( FREE_KB / 1024 / 1024 ))
echo "[preflight] /home free: ${FREE_GB} GB"
if [[ $FREE_GB -lt 5 ]]; then
  echo "[preflight] FATAL: /home has < 5 GB free, aborting before QE runs"
  exit 2
fi

# ---- Stage input + pseudos ----
cp -L "$CASE_DIR/$INPUT_FILE" "$LOCAL_CASE_DIR/$INPUT_FILE"
mkdir -p "$LOCAL_CASE_DIR/pseudo"
cp -L "$CASE_DIR"/pseudo/Fe.pbesol-spn-rrkjus_psl.1.0.0.UPF "$LOCAL_CASE_DIR/pseudo/"
cp -L "$CASE_DIR"/pseudo/Co.pbesol-spn-rrkjus_psl.0.3.1.UPF "$LOCAL_CASE_DIR/pseudo/"
cp -L "$CASE_DIR"/pseudo/Ge.pbesol-dn-rrkjus_psl.1.0.0.UPF "$LOCAL_CASE_DIR/pseudo/"

# ---- Restart detection: if a checkpoint exists in /home tmp, restore + flip restart_mode ----
if [[ -d "$SHARED_TMP_DIR/$PREFIX" ]] && [[ -n "$(ls -A "$SHARED_TMP_DIR/$PREFIX" 2>/dev/null)" ]]; then
  echo "[restart] checkpoint found in $SHARED_TMP_DIR/$PREFIX, restoring..."
  mkdir -p "$LOCAL_CASE_DIR/tmp/$PREFIX"
  rsync -a "$SHARED_TMP_DIR/$PREFIX/" "$LOCAL_CASE_DIR/tmp/$PREFIX/"
  # Patch input to restart_mode = "restart"
  sed -i "s/restart_mode      = \"from_scratch\"/restart_mode      = \"restart\"/" \
      "$LOCAL_CASE_DIR/$INPUT_FILE"
  echo "[restart] input patched: restart_mode = restart"
else
  echo "[restart] no checkpoint, starting from scratch"
fi

cd "$LOCAL_CASE_DIR"

# ---- Selective sync: include restart-critical files, EXCLUDE big wfcs ----
# What we keep: .save/ dir contents (charge, restart binary), .bfgs, .md, .update
# What we exclude: .wfc*, .igk*, .hub* (big per-k-point binaries, regenerable)
SYNC_EXCLUDES=( --exclude="*.wfc*" --exclude="*.igk*" --exclude="*.hub*" --exclude="*_iotk_*" )

sync_back() {
  if [[ -d "$LOCAL_CASE_DIR/tmp/$PREFIX" ]]; then
    mkdir -p "$SHARED_TMP_DIR/$PREFIX"
    rsync -a --delete "${SYNC_EXCLUDES[@]}" \
      "$LOCAL_CASE_DIR/tmp/$PREFIX/" "$SHARED_TMP_DIR/$PREFIX/" 2>>"$LOG_DIR/sync-${SLURM_JOB_ID}.log" || true
  fi
  # Always grab the live output too
  cp "$LOCAL_CASE_DIR/$OUTPUT_FILE" "$CASE_DIR/$OUTPUT_FILE" 2>/dev/null || true
}

# Periodic sync (every 10 min)
(
  while true; do
    sleep 600
    sync_back
  done
) &
SYNC_PID=$!

# ---- Walltime signal trap: SIGUSR1 arrives 600s before TIMEOUT ----
on_signal() {
  echo "[signal] walltime warning received, force-syncing state"
  sync_back
}
trap on_signal USR1

# ---- Exit handler: always sync before dying ----
cleanup() {
  echo "[cleanup] final sync"
  kill $SYNC_PID 2>/dev/null || true
  wait $SYNC_PID 2>/dev/null || true
  sync_back
}
trap cleanup EXIT TERM INT

# ---- QE environment ----
module load GCC/12.3.0 OpenMPI/4.1.5 QuantumESPRESSO/7.4.1
PW_EXEC="/sw/pkg/QuantumESPRESSO/7.4.1/bin/pw.x"
export OMPI_MCA_pml="ob1"
export OMPI_MCA_btl="self,vader,tcp"

QE_NK=12

echo "==================================================="
echo "Host:        $(hostname)"
echo "Case dir:    $CASE_DIR"
echo "Local case:  $LOCAL_CASE_DIR"
echo "Tasks:       ${SLURM_NTASKS:-1}"
echo "k-groups:    $QE_NK"
echo "Walltime:    ${SLURM_TIMELIMIT:-?} (max_seconds in input: 85000)"
echo "Start:       $(date)"
echo "Restart mode: $(grep restart_mode $LOCAL_CASE_DIR/$INPUT_FILE | awk -F\\\" "{print \$2}")"
echo "==================================================="

mpirun --mca pml ob1 --mca btl self,vader,tcp \
  -np "${SLURM_NTASKS:-1}" \
  "$PW_EXEC" -nk "$QE_NK" -in "$INPUT_FILE" \
  > "$LOCAL_CASE_DIR/$OUTPUT_FILE" 2>&1

EXIT_CODE=$?
echo "==================================================="
echo "End:         $(date)"
echo "Exit code:   $EXIT_CODE"
echo "==================================================="

# Cleanup trap handles the final sync
exit $EXIT_CODE
