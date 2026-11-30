#!/bin/bash
#SBATCH --job-name=crat_recortes
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Rota wac: gera os recortes 256x256 do mosaico WAC com o Robbins como resposta certa.
set -e
source slurm/config.sh
eval "$ATIVAR_AMBIENTE"
python scripts/00_recortar_wac.py --mosaico "$MOSAICO" --robbins "$ROBBINS" --saida "$DADOS" \
  --n-dev $N_DEV_WAC --n-test $N_TESTE
