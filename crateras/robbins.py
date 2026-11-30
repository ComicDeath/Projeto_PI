"""Catálogo do Robbins (2019) projetado nos recortes do DeepMoon.

Os recortes do DeepMoon foram reprojetados de Plate Carrée para a projeção
ortográfica centrada no recorte (input_data_gen.PlateCarree_to_Orthographic).
Aqui a mesma conta é refeita em numpy, sem cartopy:

  1. projeção ortográfica (esfera de raio 1737,4 km) centrada no meio do recorte;
  2. extensão da saída = mín/máx dos 9 pontos (cantos e pontos médios das bordas);
  3. tamanho da imagem distorcida (regrid de 1,2 x 256 px no lado menor, depois
     redimensionada para caber em 256 px mantendo o aspecto) e o deslocamento do
     preenchimento preto;
  4. km -> px com o coeficiente de distorção gravado no próprio arquivo.

A função verificar_contra_embutido() aplica exatamente isso às crateras do
catálogo embutido (que têm Long/Lat e também x/y gravados pelo DeepMoon) e
mede a diferença: deve ficar abaixo de ~1 px. Se não ficar, não use o Robbins.
"""
import numpy as np
import pandas as pd

R_LUA = 1737.4
ILEN = 256
RGCOEFF = 1.2


def _orto(lon, lat, lon0, lat0):
    lam, phi = np.radians(lon), np.radians(lat)
    lam0, phi0 = np.radians(lon0), np.radians(lat0)
    x = R_LUA * np.cos(phi) * np.sin(lam - lam0)
    y = R_LUA * (np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(lam - lam0))
    return x, y


def geometria(llbd):
    """Extensão ortográfica, tamanho útil (w, h) e deslocamento (ox, oy) de um recorte."""
    lon0, lat0 = np.mean(llbd[:2]), np.mean(llbd[2:])
    xs, ys = np.meshgrid([llbd[0], lon0, llbd[1]], [llbd[2], lat0, llbd[3]])
    X, Y = _orto(xs.ravel(), ys.ravel(), lon0, lat0)
    ext = (X.min(), X.max(), Y.min(), Y.max())
    alvo = int(RGCOEFF * ILEN)
    asp = (ext[1] - ext[0]) / (ext[3] - ext[2])
    nx, ny = (int(alvo * asp), alvo) if asp >= 1 else (alvo, int(alvo / asp))
    loh = nx / ny
    if loh > 1:
        w, h = ILEN, int(np.round(ILEN / loh))
    else:
        w, h = int(np.round(loh * ILEN)), ILEN
    return ext, (w, h), ((ILEN - w) // 2, (ILEN - h) // 2), (lon0, lat0)


def projetar(lon, lat, d_km, llbd, dc, minpix=1.0):
    """Converte crateras (lon, lat, diâmetro em km) para (x, y, r) em px de um recorte."""
    lon = ((np.asarray(lon) + 180.0) % 360.0) - 180.0
    lat, d_km = np.asarray(lat), np.asarray(d_km)
    dentro = (lon >= llbd[0]) & (lon <= llbd[1]) & (lat >= llbd[2]) & (lat <= llbd[3])
    # mesmo corte de tamanho mínimo do DeepMoon (feito com dc = 1)
    pxkm_pc = (180.0 / np.pi) * ILEN / (llbd[3] - llbd[2]) / R_LUA
    dentro &= d_km * pxkm_pc >= minpix
    ext, (w, h), (ox, oy), (lon0, lat0) = geometria(llbd)
    X, Y = _orto(lon[dentro], lat[dentro], lon0, lat0)
    x = w * (X - ext[0]) / (ext[1] - ext[0]) + ox
    y = h * (ext[3] - Y) / (ext[3] - ext[2]) + oy
    pxkm = (180.0 / np.pi) * ILEN * dc / (llbd[3] - llbd[2]) / R_LUA
    return np.flatnonzero(dentro), x, y, d_km[dentro] * pxkm / 2.0


def ler_catalogo(caminho, col_lon=None, col_lat=None, col_diam=None, dmin_km=1.0,
                 latmax=62.0):
    """Lê o CSV do Robbins (ou outro catálogo) e devolve Long, Lat, D_km.

    Se os nomes das colunas não forem dados, procura LON_CIRC_IMG, LAT_CIRC_IMG e
    DIAM_CIRC_IMG (nomes do arquivo do USGS) ou equivalentes.
    """
    cab = pd.read_csv(caminho, nrows=0).columns
    def achar(dado, *opcoes):
        if dado:
            return dado
        for o in opcoes:
            for c in cab:
                if c.strip().upper() == o:
                    return c
        for o in opcoes:
            for c in cab:
                if o.split("_")[0] in c.upper() and "CIRC" in c.upper():
                    return c
        raise KeyError(f"coluna não encontrada entre {list(cab)[:20]} (procurei {opcoes})")
    cl = achar(col_lon, "LON_CIRC_IMG", "LONG", "LON")
    ca = achar(col_lat, "LAT_CIRC_IMG", "LAT")
    cd = achar(col_diam, "DIAM_CIRC_IMG", "DIAMETER (KM)", "DIAM_KM", "DIAM")
    df = pd.read_csv(caminho, usecols=[cl, ca, cd])[[cl, ca, cd]]  # usecols não preserva a ordem
    df.columns = ["Long", "Lat", "D_km"]
    df["Long"] = ((df["Long"] + 180.0) % 360.0) - 180.0
    df = df[(df["Lat"].abs() <= latmax) & (df["D_km"] >= dmin_km)].reset_index(drop=True)
    print(f"[robbins] {len(df)} crateras lidas de {caminho} (D >= {dmin_km} km, |lat| <= {latmax})")
    return df


def catalogo_no_conjunto(conj, cat):
    """Projeta um catálogo global em todas as imagens de um Conjunto."""
    lon, lat, d = cat["Long"].to_numpy(), cat["Lat"].to_numpy(), cat["D_km"].to_numpy()
    ordem = np.argsort(lat)
    lon, lat, d = lon[ordem], lat[ordem], d[ordem]
    partes = []
    for i in range(len(conj)):
        bd = conj.llbd[i]
        a = np.searchsorted(lat, bd[2], side="left")
        b = np.searchsorted(lat, bd[3], side="right")
        sel, x, y, r = projetar(lon[a:b], lat[a:b], d[a:b], bd, conj.dc[i])
        partes.append(pd.DataFrame({"img": i, "x": x, "y": y, "r": r, "D_km": d[a:b][sel],
                                    "Long": lon[a:b][sel], "Lat": lat[a:b][sel]}))
    return pd.concat(partes, ignore_index=True)


def verificar_contra_embutido(conj):
    """Projeta o catálogo embutido a partir de Long/Lat e compara com o x/y/r gravados."""
    erros_pos, erros_r = [], []
    for i in range(len(conj)):
        t = conj.crateras(i)
        if len(t) == 0:
            continue
        sel, x, y, r = projetar(t["Long"].to_numpy(), t["Lat"].to_numpy(), t["D_km"].to_numpy(),
                                conj.llbd[i], conj.dc[i], minpix=0.0)
        tt = t.iloc[sel]
        erros_pos.append(np.hypot(x - tt["x"].to_numpy(), y - tt["y"].to_numpy()))
        erros_r.append(np.abs(r - tt["r"].to_numpy()))
    ep, er = np.concatenate(erros_pos), np.concatenate(erros_r)
    res = {"n": int(len(ep)), "pos_mediana_px": float(np.median(ep)),
           "pos_p99_px": float(np.percentile(ep, 99)), "pos_max_px": float(ep.max()),
           "r_max_px": float(er.max())}
    return res
