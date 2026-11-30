#!/bin/bash
#SBATCH --job-name=crat_cnn
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# CNN de recortes (Aula 9). Precisa dos candidatos do Hough (job de CPU).
set -e
source slurm/config.sh
eval "$ATIVAR_AMBIENTE"
nvidia-smi || echo "AVISO: sem GPU visível (a CNN pequena também roda em CPU, mais devagar)"
python scripts/04_cnn.py --dados $DADOS --saida $SAIDA --n-treino $N_TREINO --n-val $N_VAL \
  --n-teste $N_TESTE --epocas 40 --optuna ${OPTUNA_CNN:-0}
