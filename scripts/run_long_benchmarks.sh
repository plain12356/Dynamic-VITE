#!/usr/bin/env bash
# Run the longer supplemental experiments and log any failures.
# Every runner skips runs already stored in its results file, so this script can be restarted at any time.
cd "$(dirname "$0")/.."
mkdir -p results
L=results/long_benchmarks.log
export DV_CKPT_DIR="$PWD/results/ckpt"     # ADAPT-type runs resume from their last re-optimization
status=0
run() {
    echo "== $(date -u +%H:%M) $*" >> "$L"
    "$@" >> "$L" 2>&1 || {
        status=$?
        echo "!! exit $status : $*" >> "$L"
    }
}

run python3 scripts/run_hybrid.py --systems mfim2d_3x3@tilt hubbard_4@rhf --modes hybrid window --out results/hybrid_v4.json
run python3 scripts/run_hybrid.py --systems mfim2d_3x3@tilt hubbard_4@rhf --modes hybrid --drop-tol 0.01 --out results/hybrid_v4.json
run python3 scripts/run_starts.py --groups static_tilt --workers 2 --out results/starts_tomorrow.json
run python3 scripts/run_starts.py --groups strong_seeds --workers 2 --out results/starts_tomorrow.json
run python3 scripts/run_molecules.py --systems lih_1.6 h6_1.5 --seeds 1 2 3 4 --only seeds --workers 2
run python3 scripts/run_starts.py --groups static_ccsd_h6 --workers 2 --out results/starts_static_ccsd.json
run python3 scripts/run_hybrid.py --systems h6_1.5_ccsd --modes hybrid window --out results/hybrid_ccsd.json
run python3 scripts/run_starts.py --groups hub6_rest --workers 2 --out results/starts_tomorrow.json
run python3 scripts/run_molecules.py --systems h6_1.5 --full --only main --workers 2
run python3 scripts/run_starts.py --groups n16_strong --workers 1 --out results/starts_tomorrow.json
if (( status == 0 )); then
    echo "== $(date -u +%H:%M) ALL DONE" >> "$L"
else
    echo "Supplemental runs failed. See $L for details." >&2
fi
exit "$status"
