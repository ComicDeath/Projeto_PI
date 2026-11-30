# ===== Configuração para o cluster Heisenberg =====
# Partições e conta (conferido com sinfo e srun)
export PART_CPU="cpu"
export PART_GPU="gpu"
export CONTA=""                # o cluster não exigiu --account
export GRES_GPU="gpu:1"
# Ambiente conda (o mesmo em todos os nós)
export ATIVAR_AMBIENTE="source ~/miniconda3/etc/profile.d/conda.sh && conda activate processamento_imagem"

# Rota: "wac" = fotografias LROC WAC + Robbins como resposta certa (2ª ref.: Head + Povilaitis)
export ROTA="wac"
export MOSAICO="dados/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"
export ROBBINS="dados/lunar_crater_database_robbins_2018.csv"
if [ "$ROTA" = "wac" ]; then
  export DADOS="dados_wac"
else
  export DADOS="dados"
fi
export SAIDA="resultados_$ROTA"

# Tamanhos (imagens de 256 x 256)
export N_TREINO=3000
export N_VAL=1000
export N_TESTE=1000
export N_TREINO_UNET=8000
export N_DEV_WAC=$((N_VAL + N_TREINO_UNET + 500))

# Busca de hiperparâmetros (Optuna) e treino da U-Net
export OPTUNA_RF=25      # tentativas no RF
export OPTUNA_CNN=25     # tentativas na CNN
export EPOCAS_UNET=50    # máximo; o early stopping costuma parar antes
export OPTUNA_UNET=25
