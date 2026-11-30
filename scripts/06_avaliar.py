"""Avaliação final: tabelas e figuras para o letter.

Para cada método com detecções (hough, rf, cnn, unet):
  1. suprime duplicatas em cada imagem (mantém a maior pontuação);
  2. escolhe o limiar que maximiza o F1 na VALIDAÇÃO (catálogo embutido);
  3. mede no TESTE, com esse limiar: precisão, revocação e F1 contra o catálogo
     embutido (critérios deepmoon e estrito) e contra a 2ª referência, se existir
     (Robbins na rota do DEM; Head + Povilaitis na rota das fotos WAC);
  4. curvas precisão-revocação, revocação por raio, distribuição de tamanhos.

Saídas em <saida>/tabelas e <saida>/figuras (PDF e PNG).
"""
import json
import os

import numpy as np
import pandas as pd

import comum
from crateras import avaliacao as av

METODOS = ["hough", "rf", "cnn", "unet"]
NOMES = {"hough": "Hough (PI clássico)", "rf": "Random Forest", "cnn": "CNN de recortes",
         "unet": "U-Net"}
CURTO = {"hough": "Hough", "rf": "RF", "cnn": "CNN", "unet": "U-Net"}
# paleta categórica validada (ordem fixa) + marcador/traço como segunda codificação
COR = {"hough": "#257de0", "rf": "#f47230", "cnn": "#00b894", "unet": "#f2a600"}
MARC = {"hough": "o", "rf": "s", "cnn": "^", "unet": "D"}
TRACO = {"hough": "-", "rf": "--", "cnn": "-.", "unet": ":"}
BORDAS_R = [5, 7, 10, 14, 20, 28, 40]


def extra(ap):
    ap.add_argument("--imagem-exemplo", type=int, default=-1,
                    help="índice da imagem de teste para a figura de exemplo (-1: escolhe sozinho)")


def nms_df(df, rmin, rmax):
    df = df[(df.r >= rmin) & (df.r <= rmax)]
    partes = []
    for i, g in df.groupby("img"):
        d = av.suprimir_duplicatas(g[["x", "y", "r", "score"]].to_numpy())
        partes.append(pd.DataFrame(d, columns=["x", "y", "r", "score"]).assign(img=i))
    return pd.concat(partes, ignore_index=True)[["img", "x", "y", "r", "score"]] if partes else df


def km_por_px(conj):
    """Diâmetro em km de 1 px em cada imagem (mesma fórmula do DeepMoon)."""
    lat = conj.llbd[:, 3] - conj.llbd[:, 2]
    pxkm = (180.0 / np.pi) * 256 * conj.dc / lat / 1737.4
    return 1.0 / pxkm


def estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666",
                         "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 300,
                         "figure.dpi": 120, "pdf.fonttype": 42})
    return plt


def salvar(fig, a, nome):
    pasta = os.path.join(a.saida, "figuras")
    os.makedirs(pasta, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(pasta, f"{nome}.{ext}"), bbox_inches="tight")
    print(f"[figura] {nome}")


def main():
    a = comum.argumentos(__doc__, extra)
    conjs = comum.carregar(a, quais=("validacao", "teste"))
    pasta_cat = os.path.join(a.saida, "catalogos")
    if conjs["teste"].catalogo_ref2 is not None:  # rota das fotos: veio com os recortes
        ref2 = {n: c.catalogo_ref2 for n, c in conjs.items()}
        nome2 = conjs["teste"].nome_ref2
    else:  # rota do DEM: Robbins projetado pelo 02_robbins.py
        ref2 = {n: pd.read_csv(os.path.join(pasta_cat, f"robbins_{n}.csv.gz"))
                for n in ("validacao", "teste")
                if os.path.exists(os.path.join(pasta_cat, f"robbins_{n}.csv.gz"))}
        nome2 = "Robbins"
    tempos = json.load(open(os.path.join(a.saida, "tempos.json"))) \
        if os.path.exists(os.path.join(a.saida, "tempos.json")) else {}

    nt = len(conjs["teste"])
    cat_te = conjs["teste"].catalogo
    res, curvas, recs, det_teste, casam = [], {}, {}, {}, {}
    for m in METODOS:
        dv, dt = comum.ler_det(a, m, "validacao"), comum.ler_det(a, m, "teste")
        if dv is None or dt is None:
            print(f"[avaliar] {m}: sem detecções, pulando")
            continue
        dv, dt = nms_df(dv, a.rmin, a.rmax), nms_df(dt, a.rmin, a.rmax)
        do_v, go_v = av.tabela_casamento(dv, conjs["validacao"].catalogo, len(conjs["validacao"]),
                                         "deepmoon", a.rmin, a.rmax)
        lim = av.melhor_limiar(do_v, go_v)
        for crit in ("deepmoon", "estrito"):
            refs = {"embutido": cat_te}
            if "teste" in ref2 and crit == "deepmoon":
                refs["ref2"] = ref2["teste"]
            for ref, cat in refs.items():
                do, go = av.tabela_casamento(dt, cat, nt, crit, a.rmin, a.rmax)
                r = av.metricas_no_limiar(do, go, lim)
                r.update(metodo=m, referencia=ref, criterio=crit)
                res.append(r)
                if crit == "deepmoon":
                    curvas[(m, ref)] = av.curva_pr(do, go)
                    casam[(m, ref)] = (do, go)
                    if ref == "embutido":
                        recs[m] = av.revocacao_por_raio(go, lim, BORDAS_R)
        det_teste[m] = (dt, lim)
        print(f"[avaliar] {m}: limiar {lim:.3f}")

    if not res:
        raise SystemExit("nenhum método com detecções")
    tab = pd.DataFrame(res)

    # teto dos métodos que dependem dos candidatos: revocação com TODOS os candidatos do Hough
    teto = None
    if ("hough", "embutido") in casam:
        do, go = casam[("hough", "embutido")]
        teto = av.metricas_no_limiar(do, go, -np.inf)["revocacao"]
        teto_r = av.revocacao_por_raio(go, -np.inf, BORDAS_R)

    # falsos positivos (contra o embutido) que existem na 2ª referência
    fp_reais = {}
    if "teste" in ref2:
        for m, (dt, lim) in det_teste.items():
            do_e, _ = casam[(m, "embutido")]
            do_r, _ = casam[(m, "ref2")]
            fp = (do_e.score >= lim) & do_e.conta & ~do_e.tp
            chave = ["img", "x", "y", "r"]
            j = do_e.loc[fp, chave].merge(do_r[chave + ["tp"]], on=chave, how="left")
            fp_reais[m] = float(j["tp"].fillna(False).mean()) if len(j) else float("nan")

    # ---------------- tabelas ----------------
    pt = os.path.join(a.saida, "tabelas")
    os.makedirs(pt, exist_ok=True)
    tab.to_csv(os.path.join(pt, "metricas_completas.csv"), index=False)
    linhas = []
    for m in [x for x in METODOS if x in det_teste]:
        e = tab[(tab.metodo == m) & (tab.referencia == "embutido") & (tab.criterio == "deepmoon")].iloc[0]
        s = tab[(tab.metodo == m) & (tab.referencia == "embutido") & (tab.criterio == "estrito")].iloc[0]
        lin = {"Método": NOMES[m], "P": e.precisao, "R": e.revocacao, "F1": e.f1, "F1 estrito": s.f1}
        rb = tab[(tab.metodo == m) & (tab.referencia == "ref2")]
        if len(rb):
            lin[f"R {nome2}"] = rb.iloc[0].revocacao
            lin[f"F1 {nome2}"] = rb.iloc[0].f1
            lin[f"FP em {nome2}"] = fp_reais.get(m, np.nan)
        t = tempos.get(f"{m}/teste", {}).get("s_por_img", np.nan)
        if m in ("rf", "cnn"):
            t += tempos.get("hough/teste", {}).get("s_por_img", 0) + \
                tempos.get("recortes/teste", {}).get("s_por_img", 0)
        lin["s/imagem"] = t
        linhas.append(lin)
    resumo = pd.DataFrame(linhas)
    resumo.to_csv(os.path.join(pt, "resumo.csv"), index=False)
    fmt = {c: (lambda v: f"{v:.2f}") for c in resumo.columns if c != "Método"}
    fmt["s/imagem"] = lambda v: f"{v:.3f}"
    with open(os.path.join(pt, "resumo.tex"), "w") as f:
        f.write(resumo.to_latex(index=False, formatters=fmt, column_format="l" + "c" * (resumo.shape[1] - 1)))
    extras = {"teto_revocacao_candidatos_hough": teto, "segunda_referencia": nome2 if ref2 else None,
              "fp_que_estao_na_ref2": fp_reais,
              "n_imagens_teste": nt,
              "n_crateras_teste_na_faixa": int(((cat_te.r >= a.rmin) & (cat_te.r <= a.rmax)).sum())}
    json.dump(extras, open(os.path.join(pt, "extras.json"), "w"), indent=1)
    print(resumo.to_string(index=False))
    print(extras)

    # ---------------- figuras ----------------
    plt = estilo()
    ms = [m for m in METODOS if m in det_teste]

    # (a) precisão-revocação e (b) revocação por raio
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for m in ms:
        c = curvas[(m, "embutido")]
        ax[0].plot(c.revocacao, c.precisao, TRACO[m], color=COR[m], label=CURTO[m])
        e = tab[(tab.metodo == m) & (tab.referencia == "embutido") & (tab.criterio == "deepmoon")].iloc[0]
        ax[0].plot(e.revocacao, e.precisao, MARC[m], color=COR[m], ms=6, mec="white", mew=1.2)
        if (m, "ref2") in curvas:
            c = curvas[(m, "ref2")]
            ax[0].plot(c.revocacao, c.precisao, TRACO[m], color=COR[m], lw=1, alpha=0.45)
    if teto is not None:
        ax[0].axvline(teto, color="#999999", lw=1, ls=(0, (2, 2)))
        ax[0].text(teto - 0.02, 0.04, "teto dos\ncandidatos", ha="right", va="bottom", fontsize=7,
                   color="#666666")
    ax[0].set(xlabel="revocação", ylabel="precisão", xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(loc="center left")
    ax[0].set_title("(a) teste; marcador = limiar da validação", fontsize=8, loc="left")
    for m in ms:
        r = recs[m]
        ax[1].plot(r.r_centro, r.revocacao, TRACO[m], marker=MARC[m], color=COR[m], ms=5,
                   mec="white", mew=1, label=CURTO[m])
    if teto is not None:
        ax[1].plot(teto_r.r_centro, teto_r.revocacao, color="#999999", lw=1, ls=(0, (2, 2)),
                   label="teto (candidatos)")
    ax[1].set(xlabel="raio da cratera (px)", ylabel="revocação", ylim=(0, 1), xscale="log")
    ax[1].set_xticks([6, 10, 20, 35]); ax[1].set_xticklabels(["6", "10", "20", "35"])
    ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
    ax[1].legend(loc="lower right", fontsize=7)
    ax[1].set_title("(b) revocação por tamanho", fontsize=8, loc="left")
    fig.tight_layout()
    salvar(fig, a, "fig_pr_e_raio")
    plt.close(fig)

    # (c) imagem de exemplo com as detecções de cada método
    c = conjs["teste"]
    if a.imagem_exemplo >= 0:
        ie = a.imagem_exemplo
    else:  # imagem com bastante cratera na faixa e pouca borda preta
        na = cat_te[(cat_te.r >= a.rmin) & (cat_te.r <= a.rmax)].groupby("img").size()
        borda = np.array([(im == 0).mean() for im in c.imagens])
        cand = na[na.index.map(lambda i: borda[i] < 0.05)]
        ie = int(cand.sort_values().index[int(0.8 * (len(cand) - 1))]) if len(cand) else 0
    painel = ["catálogo"] + ms
    fig, axs = plt.subplots(1, len(painel), figsize=(1.75 * len(painel), 1.95))
    g = cat_te[(cat_te.img == ie) & (cat_te.r >= a.rmin) & (cat_te.r <= a.rmax)]
    for k, nome in enumerate(painel):
        ax = axs[k]
        ax.imshow(c.imagens[ie], cmap="gray")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        if nome == "catálogo":
            for _, q in g.iterrows():
                ax.add_patch(plt.Circle((q.x, q.y), q.r, fill=False, color="#00b894", lw=0.8))
            ax.set_title(f"catálogo ({len(g)})", fontsize=7)
            continue
        do, _ = casam[(nome, "embutido")]
        dt, lim = det_teste[nome]
        d = do[(do.img == ie) & (do.score >= lim) & do.conta]
        for _, q in d.iterrows():
            ax.add_patch(plt.Circle((q.x, q.y), q.r, fill=False, lw=0.8,
                                    color="#257de0" if q.tp else "#ec4647",
                                    ls="-" if q.tp else (0, (2, 1))))
        ax.set_title(f"{CURTO[nome]} ({int(d.tp.sum())} acertos, {int((~d.tp).sum())} FP)", fontsize=7)
    fig.tight_layout(w_pad=0.3)
    salvar(fig, a, "fig_exemplo")
    plt.close(fig)

    # (d) distribuição cumulativa de tamanhos N(>=D), catálogo vs métodos
    kmpx = km_por_px(c)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    D = (2 * g.r).to_numpy()
    gk = cat_te[(cat_te.r >= a.rmin) & (cat_te.r <= a.rmax)]
    Dc = np.sort(2 * gk.r.to_numpy() * kmpx[gk.img.to_numpy()])[::-1]
    ax.loglog(Dc, np.arange(1, len(Dc) + 1), color="#191919", lw=2, label="catálogo")
    for m in ms:
        dt, lim = det_teste[m]
        dd = dt[dt.score >= lim]
        Dm = np.sort(2 * dd.r.to_numpy() * kmpx[dd.img.to_numpy().astype(int)])[::-1]
        ax.loglog(Dm, np.arange(1, len(Dm) + 1), TRACO[m], color=COR[m], label=CURTO[m])
    ax.set(xlabel="diâmetro D (km)", ylabel="N(≥ D) no conjunto de teste")
    ax.legend(fontsize=7)
    fig.tight_layout()
    salvar(fig, a, "fig_distribuicao_tamanhos")
    plt.close(fig)
    del D


if __name__ == "__main__":
    main()
