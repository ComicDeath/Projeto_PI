#!/bin/bash
# Baixa os dados para ./dados. Rode no nó de LOGIN (nós de computação costumam não ter internet).
#   bash baixar_dados.sh wac     -> fotografias: mosaico LROC WAC (5,5 GB) + catálogo do Robbins
#   bash baixar_dados.sh dem     -> DEM do DeepMoon (~20,5 GB) (+ Robbins, opcional)
set -e
ROTA=${1:-wac}
mkdir -p dados && cd dados

baixar_robbins() {
  if ls *.csv >/dev/null 2>&1; then echo "já há CSV em dados/, pulando o Robbins"; return; fi
  echo "baixando o catálogo do Robbins (~93 MB)"
  wget -c -O robbins_download "https://astropedia.astrogeology.usgs.gov/download/Moon/Research/Craters/lunar_crater_database_robbins_2018"
  case "$(file -b robbins_download)" in
    Zip*) unzip -o robbins_download ;;
    *) echo "AVISO: não veio um .zip; veja com: file dados/robbins_download" ;;
  esac
  echo "CSVs encontrados:"; find . -iname "*.csv" -size +10M
  echo "-> aponte ROBBINS= em slurm/config.sh para o CSV do catálogo"
}

if [ "$ROTA" = "wac" ]; then
  f=Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif
  [ -s "$f" ] || wget -c -O "$f" "https://planetarymaps.usgs.gov/mosaic/$f"
  baixar_robbins
else
  base="https://zenodo.org/records/1133969/files"
  for f in dev_craters.hdf5 test_craters.hdf5 dev_images.hdf5 test_images.hdf5; do
    [ -s "$f" ] || wget -c -O "$f" "$base/$f?download=1"
  done
  echo "Robbins é opcional nesta rota; para baixar: bash baixar_dados.sh robbins"
fi
[ "$ROTA" = "robbins" ] && baixar_robbins
ls -lh
