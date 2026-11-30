#!/bin/bash
#SBATCH --job-name=crat_aval
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Tabelas e figuras. Roda com o que existir (se a U-Net falhar, avalia os outros).
set -e
source slurm/config.sh
eval "$ATIVAR_AMBIENTE"
python scripts/06_avaliar.py --dados $DADOS --saida $SAIDA --n-treino $N_TREINO --n-val $N_VAL \
  --n-teste $N_TESTE
