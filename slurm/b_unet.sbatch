#!/bin/bash
#SBATCH --job-name=crat_unet
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# U-Net no DEM inteiro. Não depende do Hough: roda em paralelo com o job de CPU.
set -e
source slurm/config.sh
eval "$ATIVAR_AMBIENTE"
nvidia-smi || echo "AVISO: sem GPU visível"
python scripts/05_unet.py --dados $DADOS --saida $SAIDA --n-treino $N_TREINO_UNET \
  --n-val $N_VAL --n-teste $N_TESTE --epocas ${EPOCAS_UNET:-30} --lote 8 --optuna ${OPTUNA_UNET:-0}
