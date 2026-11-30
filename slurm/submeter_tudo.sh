#!/bin/bash
# Submete os jobs com as dependências certas:
#   [rota wac] z_recortar --+--> a_cpu (Hough, RF) ---> c_cnn ---\
#                           +--> b_unet --------------------------+--> d_avaliar
# Rode da pasta raiz do projeto:  bash slurm/submeter_tudo.sh
set -e
source slurm/config.sh
mkdir -p logs
CONTA_OPT=""; [ -n "$CONTA" ] && CONTA_OPT="--account=$CONTA"
DEP=""
if [ "$ROTA" = "wac" ] && [ ! -s "$DADOS/test_images.hdf5" ]; then
  Z=$(sbatch --parsable $CONTA_OPT -p "$PART_CPU" slurm/z_recortar.sbatch)
  DEP="--dependency=afterok:$Z"
  echo "recortes=$Z"
fi
A=$(sbatch --parsable $CONTA_OPT -p "$PART_CPU" $DEP slurm/a_cpu.sbatch)
B=$(sbatch --parsable $CONTA_OPT -p "$PART_GPU" --gres="$GRES_GPU" $DEP slurm/b_unet.sbatch)
C=$(sbatch --parsable $CONTA_OPT -p "$PART_GPU" --gres="$GRES_GPU" --dependency=afterok:$A slurm/c_cnn.sbatch)
# afterany: avalia mesmo se a U-Net ou a CNN falharem
D=$(sbatch --parsable $CONTA_OPT -p "$PART_CPU" --dependency=afterany:$B:$C slurm/d_avaliar.sbatch)
echo "jobs: cpu=$A unet=$B cnn=$C avaliar=$D  (rota $ROTA, dados em $DADOS)"
echo "acompanhe com: squeue -u $USER   e   tail -f logs/*.out"
