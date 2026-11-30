#!/bin/bash
# Roda de novo SÓ o que mudou: RF e CNN com busca de hiperparâmetros (Optuna) e
# U-Net com aumento de dados. Reaproveita os recortes e os candidatos do Hough.
#   e_rf (CPU) ------\
#   c_cnn (GPU) ------+--> d_avaliar
#   b_unet (GPU) ----/
# Antes, guarda os resultados atuais em $SAIDA/versao_sem_ajuste/.
set -e
source slurm/config.sh
mkdir -p logs
if [ ! -s "$SAIDA/deteccoes/hough_teste.csv.gz" ]; then
  echo "ERRO: não achei $SAIDA/deteccoes/hough_teste.csv.gz (rode antes o submeter_tudo.sh)"; exit 1
fi
python -c "import optuna" 2>/dev/null || { echo "ERRO: instale o optuna: python -m pip install optuna"; exit 1; }
B="$SAIDA/versao_sem_ajuste"
if [ ! -d "$B" ]; then
  mkdir -p "$B"
  cp -r "$SAIDA/tabelas" "$SAIDA/deteccoes" "$B/" 2>/dev/null || true
  cp "$SAIDA"/*.csv "$SAIDA"/*.json "$B/" 2>/dev/null || true
  echo "resultados atuais guardados em $B"
fi
CONTA_OPT=""; [ -n "$CONTA" ] && CONTA_OPT="--account=$CONTA"
R=$(sbatch --parsable $CONTA_OPT -p "$PART_CPU" slurm/e_rf.sbatch)
C=$(sbatch --parsable $CONTA_OPT -p "$PART_GPU" --gres="$GRES_GPU" slurm/c_cnn.sbatch)
U=$(sbatch --parsable $CONTA_OPT -p "$PART_GPU" --gres="$GRES_GPU" slurm/b_unet.sbatch)
D=$(sbatch --parsable $CONTA_OPT -p "$PART_CPU" --dependency=afterany:$R:$C:$U slurm/d_avaliar.sbatch)
echo "jobs: rf=$R cnn=$C unet=$U avaliar=$D"
echo "acompanhe com: squeue -u $USER   e   tail -f logs/*.out"
