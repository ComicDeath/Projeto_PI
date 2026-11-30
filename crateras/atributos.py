"""Degrau 2, atributos feitos à mão para o Random Forest.

Para cada recorte normalizado 32 x 32:
  - HOG (histogramas de gradientes orientados): 324 números; a borda circular
    de uma cratera tem gradientes em todas as direções, arranjados em anel;
  - perfil radial: média da elevação em 12 anéis concêntricos (fundo baixo,
    borda alta = cratera); mais o contraste centro - borda;
  - banco de filtros de Gabor (2 frequências x 4 orientações): média e desvio
    da resposta, calculados por FFT em lote;
  - LBP uniforme (textura local): histograma de 10 classes.
Total: 324 + 13 + 16 + 10 = 363 atributos por candidato.
"""
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.filters import gabor_kernel

from .recortes import LADO

_yy, _xx = np.mgrid[:LADO, :LADO]
_RAIO = np.hypot(_xx - (LADO - 1) / 2, _yy - (LADO - 1) / 2)
_ANEIS = np.minimum((_RAIO / (LADO / 2) * 12).astype(int), 11)

_FREQS, _TETAS = (0.12, 0.25), (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
_KER = []
for f in _FREQS:
    for t in _TETAS:
        k = np.real(gabor_kernel(f, theta=t))
        K = np.zeros((LADO, LADO))
        h, w = k.shape
        h, w = min(h, LADO), min(w, LADO)
        K[:h, :w] = k[:h, :w]
        K = np.roll(K, (-(h // 2), -(w // 2)), axis=(0, 1))
        _KER.append(np.fft.fft2(K))
_KER = np.array(_KER)


def _perfil_radial(p):
    cont = np.bincount(_ANEIS.ravel(), minlength=12)
    perf = np.array([np.bincount(_ANEIS.ravel(), weights=q.ravel(), minlength=12) / cont for q in p])
    contraste = perf[:, 8:10].mean(1) - perf[:, :3].mean(1)  # borda (~r) - centro
    return np.column_stack([perf, contraste])


def _gabor(p, lote=4096):
    out = np.empty((len(p), 2 * len(_KER)), np.float32)
    for a in range(0, len(p), lote):
        F = np.fft.fft2(p[a:a + lote])[:, None]
        resp = np.abs(np.real(np.fft.ifft2(F * _KER[None])))
        out[a:a + lote, : len(_KER)] = resp.mean((2, 3))
        out[a:a + lote, len(_KER):] = resp.std((2, 3))
    return out


def _hog_lbp(p):
    H, L = [], []
    for q in p:
        H.append(hog(q, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                     feature_vector=True))
        lbp = local_binary_pattern((q * 32 + 128).clip(0, 255).astype(np.uint8), 8, 1, "uniform")
        L.append(np.bincount(lbp.astype(int).ravel(), minlength=10)[:10] / lbp.size)
    return np.array(H, np.float32), np.array(L, np.float32)


def extrair(recortes):
    H, L = _hog_lbp(recortes)
    return np.hstack([H, _perfil_radial(recortes), _gabor(recortes), L]).astype(np.float32)


NOMES_GRUPOS = {"HOG": slice(0, 324), "perfil radial": slice(324, 337),
                "Gabor": slice(337, 353), "LBP": slice(353, 363)}
