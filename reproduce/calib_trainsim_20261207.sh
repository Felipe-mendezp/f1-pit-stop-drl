#!/bin/zsh
# 2026-12-07 (SIMPAT, experimento de calibracion): Figs. 6 y 7 con el simulador de ENTRENAMIENTO (coeficientes de
# neumatico 2021-2023 = creencia de agentes y QMIP; --world none) en vez del mundo 2024 (2021-2024, --world 2024).
# Mismo entorno, agentes seleccionados, semillas (42 y 0) y 500 carreras que reproduce/pipeline_v10g_20261031.sh.
#   zsh reproduce/calib_trainsim_20261207.sh fig6|fig7 [GP...]     (NSIMS=20 para prueba)
set -e -o pipefail
cd "$(dirname $0)/.."
source reproduce/env_paper_v3_20261007.sh
export MPLBACKEND=Agg F1_WORLD2024_TYRES=v10eGQ F1_SIMULATION_DIR=trained_models/simulation_v10eGQ_20261028 F1_VSC_FIRST_LAP_ONLY=1
export F1_RIVAL_START_ALPHA=$(~/.venvs/f1-drl-v2/bin/python -c "import json; print(json.load(open('data/rival_start_alpha_2021_2023_20261018.json'))['alpha'])")
export F1_LAP0_ACTION0_MEDIUM=1 F1_LAP0_PENALTY=-1000 F1_QMIP_SYMMETRY=full
export F1_TYRE_SETS=$PWD/data/tyre_sets_2024_reg_v10eGQ_20261028.csv F1_TYRE_REUSE=1 F1_NO_SET_PENALTY=-1000
export F1_TYRE_STINT_AGES=$PWD/data/tyre_race_stint_ages_2024_v10eGQ_20261028.csv
export F1_OVERTAKE_MAX_GAP=inf F1_OVERTAKE_MEAN_GAP=1 F1_FOLLOWING_GAP_SCALE=0.26
unset F1_RIVAL_DNF
export F1_RL_AGENTS_DIR=trained_models/retrained_v10g_20261030/selected
PY=~/.venvs/f1-drl-v2/bin/python
JOBS=${JOBS:-8}; NSIMS=${NSIMS:-500}
OUT=${OUT:-results/calib_trainsim_20261207}
ALGOS=(DQN A2C TRPO PPO RecurrentPPO)
ALL=(Bahrain_ALO Saudi_Arabian_NOR Miami_OCO Hungarian_TSU Belgian_GAS Dutch_STR Singapore_HUL United_States_MAG)
k=$1; shift; GPS=(${@:-$ALL})
mkdir -p $OUT/logs
echo "$(date +%T) $k ${GPS} NSIMS=$NSIMS" >> $OUT/logs/status.txt
for g in $GPS; do echo $g; done | xargs -P $JOBS -L 1 zsh -c '
  g=$0; k='$k'; o='$OUT'; py='$PY'; n='$NSIMS'
  extra=""; [ $k = fig6 ] && extra="--real-dnf"
  $py scripts/eq2_noise_20261030.py scripts/overtake_v10f_20261029.py scripts/gp_configs_fix_20261028.py scripts/evaluate_world2024_20261010.py \
     --fig ${k#fig} $extra --world ${WORLD:-none} --gps $g --n-sims $n --algos '"$ALGOS"' --out $o > $o/logs/${k}_$g.log 2>&1
  echo "$(date +%T) $k $g exit $?" >> $o/logs/status.txt'
echo "$(date +%T) fin $k" >> $OUT/logs/status.txt
