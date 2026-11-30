"""Supressão de duplicatas, casamento com o catálogo e métricas.

Critério de casamento (Eq. 3 do artigo do DeepMoon, Silburt et al. 2019):
  ((x1-x2)^2 + (y1-y2)^2) / min(r1, r2)^2 < D_XY   e   |r1 - r2| / min(r1, r2) < D_R
com D_XY = 1,8 e D_R = 1,0. O critério "estrito" (D_XY = 0,5, D_R = 0,5)
serve para checar se a conclusão depende da tolerância.

Casamento um-para-um: detecções em ordem decrescente de pontuação; cada uma
fica com a cratera do catálogo mais próxima ainda livre que satisfaça o critério.

Faixa de avaliação: só crateras do catálogo com rmin <= r <= rmax entram na
revocação; uma detecção casada com cratera fora da faixa é ignorada (não é nem
acerto nem erro); detecção sem par é falso positivo.
"""
import numpy as np
import pandas as pd

CRITERIOS = {"deepmoon": (1.8, 1.0), "estrito": (0.5, 0.5)}


def _parecidos(x, y, r, X, Y, R, dxy, dr):
    mr = np.minimum(r, R)
    return (((X - x) ** 2 + (Y - y) ** 2) / mr ** 2 < dxy) & (np.abs(R - r) / mr < dr)


def suprimir_duplicatas(det, dxy=1.8, dr=1.0):
    """det: array (k, 4) [x, y, r, score] de UMA imagem. Mantém o de maior score."""
    if len(det) == 0:
        return det
    det = det[np.argsort(-det[:, 3])]
    vivo = np.ones(len(det), bool)
    for i in range(len(det)):
        if not vivo[i]:
            continue
        x, y, r = det[i, :3]
        dup = _parecidos(x, y, r, det[:, 0], det[:, 1], det[:, 2], dxy, dr)
        dup[: i + 1] = False
        vivo &= ~dup
    return det[vivo]


def casar(det, gt, criterio="deepmoon"):
    """det (k,4) ordenável por score, gt (m,3) [x,y,r]. Devolve índice do gt casado (-1 se nenhum)."""
    dxy, dr = CRITERIOS[criterio]
    par = -np.ones(len(det), int)
    if len(det) == 0 or len(gt) == 0:
        return par
    livre = np.ones(len(gt), bool)
    for i in np.argsort(-det[:, 3]):
        x, y, r = det[i, :3]
        ok = _parecidos(x, y, r, gt[:, 0], gt[:, 1], gt[:, 2], dxy, dr) & livre
        if ok.any():
            j = np.flatnonzero(ok)
            d = (gt[j, 0] - x) ** 2 + (gt[j, 1] - y) ** 2
            k = j[np.argmin(d)]
            par[i] = k
            livre[k] = False
    return par


def tabela_casamento(dets, cat, n_img, criterio="deepmoon", rmin=5, rmax=40):
    """dets: DataFrame img,x,y,r,score; cat: DataFrame img,x,y,r.

    Devolve (det_out, gt_out): det_out ganha colunas 'par' (índice global do gt
    ou -1) e 'conta' (False se casou com cratera fora da faixa); gt_out é o
    catálogo na faixa com a pontuação da detecção que o achou (NaN se nenhuma).
    """
    det_g = {i: g for i, g in dets.groupby("img")}
    cat_g = {i: g for i, g in cat.groupby("img")}
    linhas_d, linhas_g = [], []
    for i in range(n_img):
        d = det_g.get(i)
        g = cat_g.get(i)
        D = d[["x", "y", "r", "score"]].to_numpy() if d is not None else np.zeros((0, 4))
        G = g[["x", "y", "r"]].to_numpy() if g is not None else np.zeros((0, 3))
        par = casar(D, G, criterio)
        na_faixa = (G[:, 2] >= rmin) & (G[:, 2] <= rmax) if len(G) else np.zeros(0, bool)
        if d is not None:
            dd = d.copy()
            dd["tp"] = [(p >= 0 and na_faixa[p]) for p in par]
            dd["conta"] = [(p < 0) or na_faixa[p] for p in par]
            linhas_d.append(dd)
        if g is not None:
            gg = g.copy()
            sc = np.full(len(G), np.nan)
            for k, p in enumerate(par):
                if p >= 0:
                    sc[p] = D[k, 3]
            gg["score_achado"] = sc
            linhas_g.append(gg[na_faixa])
    det_out = pd.concat(linhas_d, ignore_index=True) if linhas_d else dets.assign(tp=False, conta=True)
    gt_out = pd.concat(linhas_g, ignore_index=True) if linhas_g else cat.iloc[:0].assign(score_achado=np.nan)
    return det_out, gt_out


def metricas_no_limiar(det_out, gt_out, limiar):
    d = det_out[(det_out["score"] >= limiar) & det_out["conta"]]
    tp = int(d["tp"].sum())
    fp = int(len(d) - tp)
    n_gt = len(gt_out)
    achados = int((gt_out["score_achado"] >= limiar).sum())
    p = tp / max(tp + fp, 1)
    r = achados / max(n_gt, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    return dict(limiar=float(limiar), tp=tp, fp=fp, n_catalogo=n_gt, precisao=p, revocacao=r, f1=f1)


def curva_pr(det_out, gt_out, n_pontos=200):
    s = det_out.loc[det_out["conta"], "score"].to_numpy()
    if len(s) == 0:
        return pd.DataFrame([metricas_no_limiar(det_out, gt_out, np.inf)])
    qs = np.unique(np.quantile(s, np.linspace(0, 1, n_pontos)))
    return pd.DataFrame([metricas_no_limiar(det_out, gt_out, q) for q in qs])


def melhor_limiar(det_out, gt_out):
    c = curva_pr(det_out, gt_out, 400)
    return float(c.loc[c["f1"].idxmax(), "limiar"])


def revocacao_por_raio(gt_out, limiar, bordas):
    achou = gt_out["score_achado"] >= limiar
    cats = pd.cut(gt_out["r"], bordas)
    t = pd.DataFrame({"faixa": cats, "achou": achou}).groupby("faixa", observed=False)["achou"]
    return pd.DataFrame({"r_centro": [(b.left + b.right) / 2 for b in t.mean().index],
                         "revocacao": t.mean().to_numpy(), "n": t.size().to_numpy()})


def nms_df(df, rmin=5, rmax=40):
    """Supressão de duplicatas imagem a imagem num DataFrame img,x,y,r,score."""
    df = df[(df.r >= rmin) & (df.r <= rmax)]
    partes = []
    for i, g in df.groupby("img"):
        d = suprimir_duplicatas(g[["x", "y", "r", "score"]].to_numpy())
        partes.append(pd.DataFrame(d, columns=["x", "y", "r", "score"]).assign(img=i))
    return pd.concat(partes, ignore_index=True)[["img", "x", "y", "r", "score"]] if partes else df


def f1_validacao(dets, cat, n_img, rmin=5, rmax=40):
    """Melhor F1 (escolhendo o limiar) de um conjunto de detecções, critério do DeepMoon."""
    d = nms_df(dets, rmin, rmax)
    if len(d) == 0:
        return 0.0, 0.0
    do, go = tabela_casamento(d, cat, n_img, "deepmoon", rmin, rmax)
    lim = melhor_limiar(do, go)
    return metricas_no_limiar(do, go, lim)["f1"], lim
