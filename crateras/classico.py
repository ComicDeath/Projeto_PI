"""Degrau 1, PI clássico (Aulas 7 e 8): Fourier, filtros, bordas e transformada de Hough.

Pipeline por imagem:
  1. bordas pretas da projeção são preenchidas com a média (senão viram "bordas" falsas);
  2. passa-alta gaussiano no domínio de Fourier: tira o relevo regional (escala
     maior que as crateras) e deixa bordas e fundos de cratera;
  3. suavização gaussiana leve e detector de Canny;
  4. transformada de Hough circular para raios de rmin a rmax px;
  5. picos do acumulador = candidatos (x, y, r, pontuação).

A pontuação é o valor do acumulador normalizado pelo perímetro (fração do
círculo coberta por bordas). Guardamos muitos candidatos com limiar baixo; o
limiar final de cada método é escolhido na validação.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.transform import hough_circle, hough_circle_peaks

from .dados import mascara_valida

PARAMS = dict(corte_px=60.0, sigma_suave=1.0, sigma_canny=1.5, q_baixo=0.80, q_alto=0.92,
              limiar_hough=0.20, max_por_imagem=300, dist_min=3)


def passa_alta_fourier(img, corte_px):
    """Passa-alta gaussiano: remove estruturas maiores que ~corte_px pixels."""
    ny, nx = img.shape
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.fftfreq(nx)[None, :]
    f2 = fx ** 2 + fy ** 2
    f0 = 1.0 / corte_px
    H = 1.0 - np.exp(-f2 / (2 * f0 ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * H))


def preprocessar(img, p=PARAMS):
    m = mascara_valida(img, erosao=0)
    x = img.astype(np.float32) / 255.0
    if m.any():
        x[~m] = x[m].mean()
    x = passa_alta_fourier(x, p["corte_px"])
    x = ndi.gaussian_filter(x, p["sigma_suave"])
    return x


def bordas(img, p=PARAMS):
    x = preprocessar(img, p)
    e = canny(x, sigma=p["sigma_canny"], low_threshold=p["q_baixo"],
              high_threshold=p["q_alto"], use_quantiles=True)
    e &= mascara_valida(img, erosao=4)
    return x, e


def detectar(img, rmin=5, rmax=40, p=PARAMS):
    """Candidatos de uma imagem: array (k, 4) com colunas x, y, r, pontuação."""
    _, e = bordas(img, p)
    raios = np.arange(rmin, rmax + 1)
    if e.sum() == 0:
        return np.zeros((0, 4))
    acc = hough_circle(e, raios, normalize=True, full_output=False)
    s, cx, cy, rr = hough_circle_peaks(acc, raios, min_xdistance=p["dist_min"],
                                       min_ydistance=p["dist_min"], threshold=p["limiar_hough"],
                                       total_num_peaks=p["max_por_imagem"])
    ok = mascara_valida(img, erosao=0)[cy, cx]
    return np.column_stack([cx, cy, rr, s])[ok].astype(float)
