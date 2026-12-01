#!/usr/bin/env bash
# Run the paper experiments, then generate the tables and figures.
# Python dependencies: numpy>=2.0, scipy>=1.13, matplotlib>=3.8, pyscf>=2.5, openfermion>=1.6.
set -e
cd "$(dirname "$0")/.."
mkdir -p results paper/figures

# Reference starts and longitudinal-field scan.
python3 scripts/run_benchmarks.py --sizes 6 8 10 12 14 16 --workers 2 --only main bench eps lightcone
python3 scripts/run_mfim.py --sizes 8 10 12 --workers 2 --only eps static avqite adapt
python3 scripts/run_models.py --systems tfim2d_3x3 mfim2d_3x3 hubbard_4 h4_1.5 h4_2.0 tfim2d_3x4 mfim2d_3x4 lih_3.0 --workers 2
python3 scripts/run_models.py --systems hubbard_6 --only dynamic avqite
python3 scripts/run_models.py --systems hubbard_6 --only static --tag _static
python3 scripts/run_models.py --systems mfim2d_3x3_hz0 mfim2d_3x3_hz0.1 mfim2d_3x3_hz0.25 mfim2d_3x3_hz0.5 mfim2d_3x3_hz0.75 mfim2d_3x3_hz1 --workers 2
python3 scripts/run_strong_baselines.py --systems h4_2.0 h4_1.5 mfim2d_3x3 mfim_12 mfim2d_3x4 lih_3.0
python3 scripts/run_strong_baselines.py --abs --systems h4_2.0 h4_1.5
python3 scripts/run_strong_baselines.py --abs --tag _spin --systems mfim2d_3x3 mfim_12 mfim2d_3x4
python3 scripts/run_strong_baselines.py --tag _hz --systems mfim2d_3x3_hz0 mfim2d_3x3_hz0.1 mfim2d_3x3_hz0.25 mfim2d_3x3_hz0.75 mfim2d_3x3_hz1
python3 scripts/run_scaling.py --sizes 14 10 8
python3 scripts/run_scaling.py --sizes 16
python3 scripts/run_adapt_ensembles.py --group h4 --seeds 7
python3 scripts/run_adapt_ensembles.py --group tables --seeds 5
python3 scripts/run_breakdown.py
python3 scripts/h4_overlap.py

# First-layer ablation and warm-start baselines.
python3 scripts/run_warmstart.py --systems mfim2d_3x3 --variants dyn_full dyn_noG1 dyn_mf adapt_full adapt_mf avqite_mf
python3 scripts/run_warmstart.py --systems mfim2d_3x3_hz1 --variants dyn_full dyn_noG1 dyn_mf adapt_full adapt_mf
python3 scripts/run_warmstart.py --systems mfim_12 --variants dyn_full dyn_noG1 dyn_mf adapt_mf avqite_mf
python3 scripts/run_warmstart.py --systems mfim2d_3x4 --variants dyn_noG1 adapt_mf avqite_mf
python3 scripts/run_warmstart.py --systems mfim2d_3x3 mfim_12 mfim2d_3x4 --variants strong
python3 scripts/run_warmstart.py --systems mfim2d_3x3 mfim_12 mfim2d_3x4 --variants adapt_mf strong --seeds 1 2 3 4

# Molecular schedule comparisons and hybrid growth.
python3 scripts/run_molecules.py --systems h4_1.5 h4_2.0 lih_1.6 lih_3.0 h6_1.5
python3 scripts/run_molecules_seeds.py
python3 scripts/run_hybrid.py --systems h4_2.0 mfim2d_3x3 hubbard_4 tfim2d_3x4 lih_3.0 --modes hybrid window
python3 scripts/run_hybrid.py --systems h4_2.0 mfim2d_3x3 hubbard_4 tfim2d_3x4 lih_3.0 --modes hybrid --drop-tol 0.1
python3 scripts/run_hybrid.py --systems h4_2.0 mfim2d_3x3 hubbard_4 tfim2d_3x4 lih_3.0 --modes hybrid --drop-tol 0.01 --out results/hybrid_tol001.json
python3 scripts/run_hybrid.py --systems h4_2.0_ccsd lih_3.0_ccsd --modes hybrid window --out results/hybrid_ccsd.json
python3 scripts/run_hybrid.py --systems h4_2.0_ccsd lih_3.0_ccsd h6_1.5_ccsd --modes hybrid --drop-tol 0.01 --out results/hybrid_ccsd.json
python3 - <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, "scripts")
from run_models import task

for molecule in ("h4_1.5", "h4_2.0", "lih_3.0"):
    for order in ("mp2", "ent"):
        name = f"{molecule}_{order}"
        run = task((name, "dynamic", {"eps": 0.9}))
        Path(f"results/models_{name}.json").write_text(json.dumps([run]))
PY

# Alternative starts and CCSD-informed adaptive runs.
python3 scripts/run_starts.py --groups main mfim strong strong_hub hub80
python3 scripts/run_starts.py --groups seeds seeds6 extra --workers 1 --out results/starts_seeds.json
python3 scripts/run_starts.py --groups warm --workers 1 --out results/starts_warm.json
python3 scripts/run_starts.py --groups scaling --workers 1 --out results/starts_scaling.json
python3 scripts/run_starts.py --groups tfim_strong hzseeds n16 --workers 2 --out results/starts_v41.json
python3 scripts/run_starts.py --groups bk --workers 1 --out results/starts_bk.json
python3 scripts/run_starts.py --groups ccsd_init eps01_ccsd --workers 2 --out results/starts_ccsd.json
python3 scripts/run_starts.py --groups static_ccsd --workers 2 --out results/starts_static_ccsd.json
bash scripts/run_long_benchmarks.sh

# Use the saved runs to produce the paper results.
python3 scripts/summarize_warmstart.py
python3 scripts/make_advantage_figures.py
python3 scripts/make_figures.py
python3 scripts/make_scaling_figure.py
python3 scripts/make_v4_starts_table.py
python3 scripts/make_v4_tables.py
python3 scripts/make_v4_tables.py --sm
python3 scripts/summarize_molecules.py
python3 scripts/summarize_hybrid.py
python3 scripts/make_v4_figures.py
