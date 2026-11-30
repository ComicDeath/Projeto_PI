# Comparação de métodos de processamento de imagem e aprendizado de máquina na detecção de crateras lunares

Comparação de quatro métodos de detecção de crateras em fotografias reais da Lua,
avaliados contra o catálogo de Robbins (2019).

| Método | Como funciona |
|---|---|
| Hough | Passa-alta gaussiano no domínio de Fourier, detector de Canny e transformada de Hough circular |
| Hough + RF | *Random Forest* que reavalia os candidatos do Hough a partir de atributos definidos manualmente (HOG, perfil radial, Gabor e LBP) |
| Hough + CNN | Rede convolucional que reavalia os mesmos candidatos, aprendendo os atributos |
| U-Net | Segmentação do recorte inteiro, sem depender dos candidatos do Hough |

## Dados

- **Imagens:** mosaico global da câmera WAC da sonda LRO, com 100 m/px (USGS).
- **Referência:** catálogo de crateras lunares de Robbins (2019).
- **Recortes:** 10 500 recortes de 256 × 256 px. Treino e validação vêm da faixa de −60° a 60° de longitude, e teste, da faixa de 60° a 180°.
- **Faixa avaliada:** crateras com raio entre 5 e 40 px (cerca de 1 a 30 km de diâmetro).

```bash
bash baixar_dados.sh wac
```

## Resultados no conjunto de teste

| Método | Precisão | Revocação | F1 | F1 estrito |
|---|---|---|---|---|
| Hough | 0,52 | 0,23 | 0,31 | 0,18 |
| Hough + RF | 0,63 | 0,40 | 0,49 | 0,29 |
| Hough + CNN | 0,65 | 0,48 | 0,55 | 0,33 |
| U-Net | 0,81 | 0,65 | 0,72 | 0,70 |

Os hiperparâmetros do RF, da CNN e da U-Net foram escolhidos com o Optuna (25 tentativas cada),
e os parâmetros do Hough, por busca em grade na validação.

## Estrutura

```
crateras/          funções compartilhadas (recortes, Hough, atributos, redes, avaliação)
scripts/
  00_recortar_wac.py   recorta o mosaico e associa as crateras do catálogo
  01_hough.py          método clássico e busca em grade dos parâmetros
  02_robbins.py        segunda referência (opcional, não usada nos resultados)
  03_rf.py             Random Forest (com --optuna)
  04_cnn.py            CNN (com --optuna)
  05_unet.py           U-Net (com --optuna)
  06_avaliar.py        métricas finais no teste
slurm/             jobs do SLURM; ajuste slurm/config.sh antes de submeter
resultados_wac/    métricas, tentativas do Optuna e parâmetros escolhidos
baixar_dados.sh    baixa o mosaico WAC e o catálogo de Robbins
```

## Como rodar (recomendável com HPC e SLURM)

```bash
conda create -n crateras python=3.12 -y && conda activate crateras
python -m pip install -r requirements.txt
bash baixar_dados.sh wac
# ajuste partições, ambiente e caminhos em slurm/config.sh
bash slurm/submeter_tudo.sh
```

## Equipe

- [**Brenda Laube Abrunhosa**](https://github.com/blabrunhosa)
- [**João Henrique de Lima Gasquez**](https://github.com/ComicDeath)

## Docente

- **Profº Dr. James Moraes de Almeida**
