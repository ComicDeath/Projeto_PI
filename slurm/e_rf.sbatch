#!/bin/bash
#SBATCH --job-name=crat_rf
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Só o Random Forest (com Optuna), reaproveitando os candidatos do Hough já gerados.
set -e
source slurm/config.sh
eval "$ATIVAR_AMBIENTE"
python scripts/03_rf.py --dados $DADOS --saida $SAIDA --n-treino $N_TREINO --n-val $N_VAL \
  --n-teste $N_TESTE --optuna ${OPTUNA_RF:-0}
