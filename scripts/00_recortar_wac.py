"""Recortes de FOTOGRAFIAS do mosaico global LROC WAC, no mesmo formato dos arquivos do DeepMoon.

Entrada:
  - mosaico WAC global de 100 m/px (GeoTIFF, projeção cilíndrica simples), do USGS:
    Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif
  - catálogo do Robbins (CSV): vira a resposta certa principal (catálogo "embutido")
  - catálogo Head (2010) + Povilaitis (2017), que vem no pacote: vira a 2ª referência

Saída (em --saida), lida pelos scripts 01 a 06 sem mudança:
  dev_images.hdf5,  dev_craters.hdf5,  dev_craters_ref2.hdf5
  test_images.hdf5, test_craters.hdf5, test_craters_ref2.hdf5
  ref2_nome.txt

Cada recorte:
  1. centro sorteado dentro da faixa de longitude do conjunto (dev: -60° a 60°,
     test: 60° a 180°, como no DeepMoon) e com |lat| <= --latmax;
  2. lado sorteado (log-uniforme) entre --lado-min e --lado-max px do mosaico na
     vertical; na horizontal, lado / cos(lat), para o recorte ser quadrado em km;
  3. lido já reduzido para 256 x 256 (média dos pixels), o que também corrige o
     esticamento da projeção cilíndrica;
  4. crateras do catálogo com centro no recorte convertidas para x, y, raio em px;
  5. alvo da U-Net: anéis de 1 px nas bordas das crateras do Robbins.

O valor 0 fica reservado para "fora da imagem" (como no DeepMoon): os pixels
das fotos vão de 1 a 255.

Uso:
  python scripts/00_recortar_wac.py --mosaico dados/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif \
      --robbins dados/robbins_2018.csv --saida dados_wac --n-dev 10000 --n-test 1000
"""
import argparse
import os
import sys
import warnings

import h5py
import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, RAIZ)
from crateras.robbins import ler_catalogo  # noqa: E402

R_LUA = 1737.4
ILEN = 256
FAIXAS = {"dev": (-60.0, 60.0), "test": (60.0, 180.0)}


def ler_head_povilaitis():
    v = os.path.join(RAIZ, "ferramentas", "deepmoon_vendor")
    lroc = pd.read_csv(os.path.join(v, "LROCCraters.csv"), header=0, usecols=list(range(2, 6)))
    lroc = lroc[["Long", "Lat", "Diameter (km)"]]
    head = pd.read_csv(os.path.join(v, "HeadCraters.csv"), header=0, names=["Long", "Lat", "Diameter (km)"])
    c = pd.concat([lroc, head], ignore_index=True)
    c.columns = ["Long", "Lat", "D_km"]
    return c


class Mosaico:
    """GeoTIFF global em cilíndrica simples, lido por janelas (rasterio)."""

    def __init__(self, caminho, extensao=None):
        import rasterio
        self.ds = rasterio.open(caminho)
        if extensao is None:
            b = self.ds.bounds
            if max(abs(b.left), abs(b.right), abs(b.top), abs(b.bottom)) > 1000:  # metros
                m_por_grau = np.pi / 180.0 * R_LUA * 1000.0
                extensao = (b.left / m_por_grau, b.right / m_por_grau,
                            b.bottom / m_por_grau, b.top / m_por_grau)
            else:
                extensao = (b.left, b.right, b.bottom, b.top)
        self.lon0, self.lon1, self.lat0, self.lat1 = extensao
        self.W, self.H = self.ds.width, self.ds.height
        self.ppd_x = self.W / (self.lon1 - self.lon0)
        self.ppd_y = self.H / (self.lat1 - self.lat0)
        self.km_px = np.pi / 180.0 * R_LUA / self.ppd_y
        self.faixa, self.lin0 = None, 0
        self.lon_360 = self.lon0 > -1.0 and self.lon1 > 181.0  # mosaico em 0..360 °E
        print(f"[mosaico] {self.W} x {self.H} px, lon {self.lon0:.1f}..{self.lon1:.1f}, "
              f"lat {self.lat0:.1f}..{self.lat1:.1f}, {self.km_px * 1000:.0f} m/px")

    def carregar_faixa(self, latmax, lado_max):
        """Lê de uma vez a faixa de latitudes usada (~3 GB para |lat| <= 47°).

        Ler janela por janela de um GeoTIFF em faixas horizontais relê linhas
        inteiras do mosaico a cada recorte; com a faixa na memória é rápido.
        """
        from rasterio.windows import Window
        folga = lado_max / self.ppd_y
        l0 = max(int((self.lat1 - (latmax + folga)) * self.ppd_y), 0)
        l1 = min(int((self.lat1 - (-latmax - folga)) * self.ppd_y) + 1, self.H)
        print(f"[mosaico] lendo linhas {l0}..{l1} para a memória "
              f"({(l1 - l0) * self.W / 1e9:.1f} GB)...", flush=True)
        self.faixa = self.ds.read(1, window=Window(0, l0, self.W, l1 - l0))
        self.lin0 = l0

    def recorte(self, lon_c, lat_c, lado_px):
        """Devolve (img 256x256 uint8, llbd) ou None se sair do mosaico."""
        from rasterio.enums import Resampling
        from rasterio.windows import Window
        h = lado_px
        w = lado_px / np.cos(np.radians(lat_c)) * (self.ppd_x / self.ppd_y)
        col = (lon_c - self.lon0) * self.ppd_x - w / 2
        lin = (self.lat1 - lat_c) * self.ppd_y - h / 2
        col, lin, w, h = int(round(col)), int(round(lin)), int(round(w)), int(round(h))
        if col < 0 or lin < 0 or col + w > self.W or lin + h > self.H:
            return None
        if self.faixa is not None:
            from skimage.transform import resize
            a = lin - self.lin0
            if a < 0 or a + h > self.faixa.shape[0]:
                return None
            img = resize(self.faixa[a:a + h, col:col + w].astype(np.float32), (ILEN, ILEN),
                         order=1, anti_aliasing=True, preserve_range=True)
        else:
            img = self.ds.read(1, window=Window(col, lin, w, h), out_shape=(ILEN, ILEN),
                               resampling=Resampling.average).astype(np.float32)
        if np.dtype(self.ds.dtypes[0]) != np.uint8:  # 16 bits ou float: estica para 1..255
            lo, hi = np.percentile(img, [0.5, 99.5])
            img = (img - lo) / max(hi - lo, 1e-6) * 254 + 1
        img = np.clip(np.round(img), 1, 255).astype(np.uint8)
        llbd = (self.lon0 + col / self.ppd_x, self.lon0 + (col + w) / self.ppd_x,
                self.lat1 - (lin + h) / self.ppd_y, self.lat1 - lin / self.ppd_y)
        return img, np.array(llbd)


def crateras_no_recorte(cat_lat_sorted, llbd, minpix=1.0):
    lon, lat, d = cat_lat_sorted
    a = np.searchsorted(lat, llbd[2], "left")
    b = np.searchsorted(lat, llbd[3], "right")
    lo, la, dd = lon[a:b], lat[a:b], d[a:b]
    m = (lo >= llbd[0]) & (lo <= llbd[1])
    lo, la, dd = lo[m], la[m], dd[m]
    x = (lo - llbd[0]) / (llbd[1] - llbd[0]) * ILEN
    y = (llbd[3] - la) / (llbd[3] - llbd[2]) * ILEN
    km_px = (llbd[3] - llbd[2]) * np.pi / 180.0 * R_LUA / ILEN
    dpix = dd / km_px
    k = dpix >= minpix
    return pd.DataFrame({"Long": lo[k], "Lat": la[k], "Diameter (km)": dd[k],
                         "x": x[k], "y": y[k], "Diameter (pix)": dpix[k]})


def aneis(tab):
    from skimage.draw import circle_perimeter
    m = np.zeros((ILEN, ILEN), np.float32)
    for x, y, d in tab[["x", "y", "Diameter (pix)"]].to_numpy():
        r = int(round(d / 2))
        if r < 1:
            continue
        rr, cc = circle_perimeter(int(round(y)), int(round(x)), r, shape=m.shape)
        m[rr, cc] = 1.0
    return m


def preparar(cat):
    o = np.argsort(cat["Lat"].to_numpy())
    return (cat["Long"].to_numpy()[o], cat["Lat"].to_numpy()[o], cat["D_km"].to_numpy()[o])


def gerar(mos, nome, n, cat1, cat2, args, rng):
    lon_a, lon_b = FAIXAS[nome]
    pasta = args.saida
    margem = 2.0
    f = h5py.File(os.path.join(pasta, f"{nome}_images.hdf5"), "w")
    imgs = f.create_dataset("input_images", (n, ILEN, ILEN), "uint8", chunks=(1, ILEN, ILEN))
    alvos = f.create_dataset("target_masks", (n, ILEN, ILEN), "float32", chunks=(1, ILEN, ILEN),
                             compression="gzip", compression_opts=1)
    gll, gdc = f.create_group("longlat_bounds"), f.create_group("pix_distortion_coefficient")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s1 = pd.HDFStore(os.path.join(pasta, f"{nome}_craters.hdf5"), "w")
        s2 = pd.HDFStore(os.path.join(pasta, f"{nome}_craters_ref2.hdf5"), "w")
        i = tent = 0
        while i < n:
            tent += 1
            if tent > 20 * n:
                raise SystemExit("muitas tentativas falharam: confira --latmax e a extensão do mosaico")
            lon_c = rng.uniform(lon_a + margem, lon_b - margem)
            if mos.lon_360:
                lon_c %= 360.0
            lat_c = rng.uniform(-args.latmax, args.latmax)
            lado = int(np.exp(rng.uniform(np.log(args.lado_min), np.log(args.lado_max))))
            r = mos.recorte(lon_c, lat_c, lado)
            if r is None:
                continue
            img, llbd = r
            if (img <= 1).mean() > 0.2:  # recorte sem dados
                continue
            chave = f"img_{i:05d}"
            t1 = crateras_no_recorte(cat1, llbd)
            t2 = crateras_no_recorte(cat2, llbd)
            imgs[i] = img
            alvos[i] = aneis(t1)
            gll.create_dataset(chave, data=llbd)
            gdc.create_dataset(chave, data=np.array([1.0]))  # já corrigido no recorte
            s1.put(chave, t1)
            s2.put(chave, t2)
            i += 1
            if i % 500 == 0:
                print(f"  {nome}: {i}/{n}")
        s1.close()
        s2.close()
    f.close()
    print(f"{nome}: {n} recortes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mosaico", required=True)
    ap.add_argument("--robbins", required=True)
    ap.add_argument("--col-lon")
    ap.add_argument("--col-lat")
    ap.add_argument("--col-diam")
    ap.add_argument("--saida", default="dados_wac")
    ap.add_argument("--n-dev", type=int, default=10000, help=">= n_val + n_treino (da U-Net)")
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--latmax", type=float, default=45.0,
                    help="|lat| máxima dos centros (longe dos polos a iluminação muda pouco)")
    ap.add_argument("--lado-min", type=int, default=256, help="lado mínimo do recorte, em px do mosaico")
    ap.add_argument("--lado-max", type=int, default=1024)
    ap.add_argument("--extensao", type=float, nargs=4, metavar=("LON0", "LON1", "LAT0", "LAT1"),
                    help="extensão do mosaico em graus, se não der para ler do GeoTIFF")
    ap.add_argument("--ler-por-janela", action="store_true",
                    help="não carrega a faixa na memória (economiza ~3 GB, mas é bem mais lento)")
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.saida, exist_ok=True)

    mos = Mosaico(args.mosaico, args.extensao)
    if not args.ler_por_janela:
        mos.carregar_faixa(args.latmax, args.lado_max)
    rob = ler_catalogo(args.robbins, args.col_lon, args.col_lat, args.col_diam, dmin_km=0.0,
                       latmax=90.0)
    hp = ler_head_povilaitis()
    if mos.lon_360:  # catálogos na mesma convenção de longitude do mosaico
        rob["Long"] %= 360.0
        hp["Long"] %= 360.0
    cat1, cat2 = preparar(rob), preparar(hp)
    with open(os.path.join(args.saida, "ref2_nome.txt"), "w") as f:
        f.write("Head + Povilaitis")
    rng = np.random.default_rng(args.semente)
    for nome, n in (("dev", args.n_dev), ("test", args.n_test)):
        gerar(mos, nome, n, cat1, cat2, args, rng)
    previa(args.saida)
    print("pronto:", sorted(os.listdir(args.saida)))


def previa(pasta, n=8):
    """Figura de conferência: recortes de teste com as crateras do Robbins por cima.

    Abra e confira que os círculos caem SOBRE as crateras. Se estiverem deslocados,
    a georreferência do mosaico foi lida errado (use --extensao).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with h5py.File(os.path.join(pasta, "test_images.hdf5"), "r") as f:
        imgs = f["input_images"][:n]
        llbd = [f["longlat_bounds"][f"img_{i:05d}"][...] for i in range(n)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pd.HDFStore(os.path.join(pasta, "test_craters.hdf5"), "r") as st:
            tabs = [st[f"img_{i:05d}"] for i in range(n)]
    fig, axs = plt.subplots(2, n // 2, figsize=(2.2 * n // 2, 4.6))
    for ax, im, t, bd in zip(axs.ravel(), imgs, tabs, llbd):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        t = t[t["Diameter (pix)"] >= 6]
        for x, y, d in t[["x", "y", "Diameter (pix)"]].to_numpy():
            ax.add_patch(plt.Circle((x, y), d / 2, fill=False, color="#00b894", lw=0.6))
        ax.set_title(f"lon {bd[0]:.1f}, lat {bd[2]:.1f}", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "previa_recortes.png"), dpi=150)
    print(f"[conferir] abra {os.path.join(pasta, 'previa_recortes.png')}: os círculos devem cair sobre as crateras")


if __name__ == "__main__":
    main()
