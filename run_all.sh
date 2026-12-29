#!/usr/bin/env bash
# All experiments of the paper in the order in which they depend on each other, then the tables and figures.
# The number of realizations can be reduced for a quick check: PLATO_RUNS=1 bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")/code"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

python prepare_data.py

# added drift
python run_main_experiments.py walk
python run_main_experiments.py ageing
python run_no_drift_experiments.py
python run_change_experiments.py
python run_change_training.py
python run_hidden_change_experiments.py
python run_calibration_year_experiments.py
python run_size_experiments.py
python run_single_sensor_experiments.py
python run_component_experiments.py
python run_classifier_analysis.py
python run_failure_experiments.py
python run_sweep_experiments.py
python run_online_experiments.py
python run_sensitivity_experiments.py
python run_transfer_experiments.py
python run_wolverton_experiments.py
python run_additional_checks.py

# real drift
python run_samoylov_experiments.py
python run_bayelva_experiments.py
python run_american_river_experiments.py

# tables and figures
python make_figure_data.py
if [ "${PLATO_RUNS:-10}" -ge 10 ]; then
    python make_tables.py
    for f in problem method change results mechanism range real; do python "fig_$f.py"; done
else
    echo "tables and figures need all ten realizations"
fi
