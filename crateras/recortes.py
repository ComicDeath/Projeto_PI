"""Recortes normalizados em escala em volta de cada candidato (entrada do RF e da CNN).

Cada candidato (x, y, r) vira uma janela de lado 2 * MARGEM * r centrada nele,
reamostrada para LADO x LADO px (32 x 32, o tamanho das fotos do CIFAR-10 da
Aula 9). Assim toda cratera aparece com o mesmo tamanho na janela (a borda fica
a LADO / (2 * MARGEM) ~ 10,7 px do centro), e o classificador só precisa decidir
"tem cratera aqui ou não". Cada janela é padronizada (média 0, desvio 1).
"""
import os

import numpy as np
from skimage.transform import resize

LADO = 32
MARGEM = 1.5
PAD = 128


def _imagem_preparada(img):
    x = img.astype(np.float32)
    m = img > 0
    if m.any():
        x[~m] = x[m].mean()
    return np.pad(x, PAD, mode="reflect")


def recortes_de_uma_imagem(img, cand):
    """cand: array (k, >=3) com x, y, r. Devolve (k, LADO, LADO) float32."""
    xp = _imagem_preparada(img)
    out = np.empty((len(cand), LADO, LADO), np.float32)
    for k, (x, y, r) in enumerate(cand[:, :3]):
        h = max(int(np.ceil(MARGEM * r)), 2)
        cx, cy = int(round(x)) + PAD, int(round(y)) + PAD
        jan = xp[cy - h: cy + h, cx - h: cx + h]
        jan = resize(jan, (LADO, LADO), order=1, anti_aliasing=(2 * h > LADO), preserve_range=True)
        jan = jan - jan.mean()
        out[k] = jan / (jan.std() + 1e-6)
    return out


def recortes(conj, cands, cache=None):
    """cands: DataFrame img,x,y,r,... (ordem preservada). Usa/grava cache .npy (float16)."""
    if cache and os.path.exists(cache):
        arr = np.load(cache, mmap_mode="r")
        if len(arr) == len(cands):
            print(f"[recortes] cache {cache}")
            return np.asarray(arr, dtype=np.float32)
    out = np.empty((len(cands), LADO, LADO), np.float32)
    for i, g in cands.groupby("img", sort=True):
        idx = g.index.to_numpy()
        out[idx] = recortes_de_uma_imagem(conj.imagens[i], g[["x", "y", "r"]].to_numpy())
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.save(cache, out.astype(np.float16))
    return out
