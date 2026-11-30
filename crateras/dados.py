"""Leitura dos arquivos do DeepMoon (Zenodo 1133969) e divisão em treino/validação/teste.

Formato (o mesmo dos arquivos gerados por ferramentas/gerar_mini_dataset.py):
  <conj>_images.hdf5
    input_images              (N, 256, 256) uint8   DEM em projeção ortográfica
    target_masks              (N, 256, 256) float32 anéis das crateras (alvo da U-Net)
    longlat_bounds/img_XXXXX  (lon_min, lon_max, lat_min, lat_max) do recorte
    pix_distortion_coefficient/img_XXXXX
  <conj>_craters.hdf5         HDFStore do pandas; uma tabela por imagem com
                              Long, Lat, Diameter (km), x, y, Diameter (pix)

Divisão usada (no artigo, dev e test vêm de faixas de longitude disjuntas):
  validacao = primeiras n_val imagens de dev (escolha de limiares e early stopping)
  treino    = n_treino imagens seguintes de dev
  teste     = primeiras n_teste imagens de test (medido uma única vez, no fim)
"""
import os
import warnings

import h5py
import numpy as np
import pandas as pd

RMIN_PADRAO, RMAX_PADRAO = 5, 40  # faixa de raios em px (a mesma do DeepMoon)


def _num(chave):
    return int(chave.split("_")[1])


class Conjunto:
    """Um pedaço (treino, validação ou teste) do DeepMoon, carregado na memória."""

    def __init__(self, pasta, arquivo, inicio, n, nome, com_alvos=False):
        self.nome = nome
        cam_img = os.path.join(pasta, f"{arquivo}_images.hdf5")
        cam_ctr = os.path.join(pasta, f"{arquivo}_craters.hdf5")
        with h5py.File(cam_img, "r") as f:
            chaves = sorted(f["longlat_bounds"].keys(), key=_num)
            # imagens descartadas na geração não têm chave; o índice vem do número da chave
            base = _num(chaves[0])
            chaves = chaves[inicio:inicio + n]
            idx = np.array([_num(c) - base for c in chaves])
            ordem = np.argsort(idx)
            self.chaves = [chaves[i] for i in ordem]
            self.idx = idx[ordem]
            # h5py exige índices crescentes
            self.imagens = f["input_images"][self.idx]
            self.alvos = f["target_masks"][self.idx].astype(np.float32) if com_alvos else None
            self.llbd = np.array([f["longlat_bounds"][c][...] for c in self.chaves])
            self.dc = np.array([f["pix_distortion_coefficient"][c][0] for c in self.chaves])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pd.HDFStore(cam_ctr, "r") as st:
                tabelas = []
                for i, c in enumerate(self.chaves):
                    t = st[c][["x", "y", "Diameter (pix)", "Diameter (km)", "Long", "Lat"]].copy()
                    t["img"] = i
                    tabelas.append(t)
        self.catalogo = self._montar(tabelas)
        # 2ª referência gravada junto com os recortes (rota das fotos WAC)
        self.catalogo_ref2, self.nome_ref2 = None, None
        cam2 = os.path.join(pasta, f"{arquivo}_craters_ref2.hdf5")
        if os.path.exists(cam2):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with pd.HDFStore(cam2, "r") as st:
                    t2 = []
                    for i, c in enumerate(self.chaves):
                        t = st[c][["x", "y", "Diameter (pix)", "Diameter (km)", "Long", "Lat"]].copy()
                        t["img"] = i
                        t2.append(t)
            self.catalogo_ref2 = self._montar(t2)
            cam_nome = os.path.join(pasta, "ref2_nome.txt")
            self.nome_ref2 = open(cam_nome).read().strip() if os.path.exists(cam_nome) else "ref. 2"

    @staticmethod
    def _montar(tabelas):
        cat = pd.concat(tabelas, ignore_index=True)
        cat["r"] = cat["Diameter (pix)"] / 2.0
        return cat.rename(columns={"Diameter (km)": "D_km"})[["img", "x", "y", "r", "D_km", "Long", "Lat"]]

    def __len__(self):
        return len(self.chaves)

    def crateras(self, i, cat=None):
        cat = self.catalogo if cat is None else cat
        return cat[cat["img"] == i]


def carregar(pasta, quais=("treino", "validacao", "teste"), n_treino=3000, n_val=1000,
             n_teste=1000, com_alvos=False):
    """Devolve um dicionário nome -> Conjunto."""
    # validação = primeiras n_val de dev; treino = as seguintes. Assim dá para
    # treinar um método com mais imagens sem mudar a validação dos outros.
    plano = {"validacao": ("dev", 0, n_val), "treino": ("dev", n_val, n_treino),
             "teste": ("test", 0, n_teste)}
    out = {}
    for q in quais:
        arq, ini, n = plano[q]
        out[q] = Conjunto(pasta, arq, ini, n, q, com_alvos=com_alvos and q != "teste")
        print(f"[dados] {q}: {len(out[q])} imagens, {len(out[q].catalogo)} crateras no catálogo")
    return out


def mascara_valida(img, erosao=3):
    """Pixels de DEM de verdade (a projeção ortográfica deixa bordas pretas = 0)."""
    from scipy.ndimage import binary_erosion
    m = img > 0
    if erosao:
        m = binary_erosion(m, iterations=erosao)
    return m
