#!/bin/bash
#SBATCH --job-name=crat_cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Hough (candidatos) -> Robbins (só rota dem, opcional) -> Random Forest. Só CPU.
set -e
source slurm/config.sh
eval "$ATIVAR_AMBIENTE"
COMUM="--dados $DADOS --saida $SAIDA --n-treino $N_TREINO --n-val $N_VAL --n-teste $N_TESTE"
python scripts/01_hough.py $COMUM
if [ "$ROTA" = "dem" ] && [ -n "$ROBBINS" ] && [ -f "$ROBBINS" ]; then
  python scripts/02_robbins.py $COMUM --robbins "$ROBBINS"
fi
python scripts/03_rf.py $COMUM --optuna ${OPTUNA_RF:-0}
