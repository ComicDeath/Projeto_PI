"""Degrau 1: candidatos por transformada de Hough em treino, validação e teste.

Antes de rodar, ajusta os parâmetros do pré-processamento na VALIDAÇÃO (busca em
grade), o equivalente, para o método clássico, ao treino dos outros métodos:
  - corte do passa-alta de Fourier (px)
  - sigma do detector de Canny
  - limiares do Canny (quantis baixo/alto das intensidades de gradiente)
Critério: o maior F1 do Hough sozinho (com o melhor limiar de pontuação), pelo
mesmo casamento usado na avaliação final. O teste não é tocado nessa etapa.

As detecções do Hough são também os candidatos que o RF e a CNN reavaliam.
Roda em paralelo nos núcleos do nó (multiprocessing); só CPU.
"""
import itertools
import json
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd

import comum
from crateras import avaliacao as av
from crateras import classico

GRADE = {
    "corte_px": [15.0, 30.0, 60.0, 120.0],
    "sigma_canny": [1.0, 1.5, 2.5],
    "quantis": [(0.70, 0.85), (0.80, 0.92), (0.88, 0.96), (0.93, 0.98)],
}


def _uma(img, rmin, rmax, p):
    return classico.detectar(img, rmin, rmax, p)


def rodar(imagens, a, p):
    with Pool(a.nucleos) as pool:
        res = pool.map(partial(_uma, rmin=a.rmin, rmax=a.rmax, p=p), list(imagens), chunksize=8)
    linhas = [np.column_stack([np.full(len(d), i), d]) for i, d in enumerate(res) if len(d)]
    df = pd.DataFrame(np.vstack(linhas) if linhas else np.zeros((0, 5)),
                      columns=["img", "x", "y", "r", "score"])
    df["img"] = df["img"].astype(int)
    return df


def nota(df, cat, n_img, a):
    """F1 (melhor limiar) e teto de revocação de um conjunto de detecções."""
    partes = []
    for i, g in df.groupby("img"):
        d = av.suprimir_duplicatas(g[["x", "y", "r", "score"]].to_numpy())
        partes.append(pd.DataFrame(d, columns=["x", "y", "r", "score"]).assign(img=i))
    dd = pd.concat(partes, ignore_index=True) if partes else df
    do, go = av.tabela_casamento(dd, cat, n_img, "deepmoon", a.rmin, a.rmax)
    m = av.metricas_no_limiar(do, go, av.melhor_limiar(do, go))
    teto = av.metricas_no_limiar(*av.tabela_casamento(df, cat, n_img, "deepmoon", a.rmin, a.rmax),
                                 -np.inf)["revocacao"]
    return m, teto


def ajustar(c, a, base):
    n = min(a.n_ajuste, len(c))
    cat = c.catalogo[c.catalogo.img < n]
    linhas = []
    combos = list(itertools.product(GRADE["corte_px"], GRADE["sigma_canny"], GRADE["quantis"]))
    print(f"[ajuste] {len(combos)} combinações em {n} imagens de validação")
    for corte, sig, (qb, qa) in combos:
        p = dict(base, corte_px=corte, sigma_canny=sig, q_baixo=qb, q_alto=qa)
        m, teto = nota(rodar(c.imagens[:n], a, p), cat, n, a)
        linhas.append(dict(corte_px=corte, sigma_canny=sig, q_baixo=qb, q_alto=qa,
                           f1=m["f1"], precisao=m["precisao"], revocacao=m["revocacao"],
                           teto_candidatos=teto))
        print(f"  corte={corte:>5} sigma={sig} q=({qb},{qa}) -> F1={m['f1']:.3f} teto={teto:.3f}")
    grade = pd.DataFrame(linhas).sort_values("f1", ascending=False)
    grade.to_csv(os.path.join(a.saida, "hough_ajuste_grade.csv"), index=False)
    b = grade.iloc[0]
    melhor = dict(base, corte_px=float(b.corte_px), sigma_canny=float(b.sigma_canny),
                  q_baixo=float(b.q_baixo), q_alto=float(b.q_alto))
    print(f"[ajuste] escolhido: {melhor} (F1 validação {b.f1:.3f})")
    return melhor


def extra(ap):
    ap.add_argument("--max-candidatos", type=int, default=classico.PARAMS["max_por_imagem"],
                    help="candidatos por imagem (mais = teto de revocação maior, RF/CNN mais lentos)")
    ap.add_argument("--sem-ajuste", action="store_true", help="usa os parâmetros padrão, sem busca")
    ap.add_argument("--n-ajuste", type=int, default=300,
                    help="imagens de validação usadas na busca de parâmetros")


def main():
    a = comum.argumentos(__doc__, extra)
    p = dict(classico.PARAMS, max_por_imagem=a.max_candidatos)
    conjs = comum.carregar(a)
    if not a.sem_ajuste:
        with comum.cronometro("ajuste dos parâmetros do Hough") as t:
            p = ajustar(conjs["validacao"], a, p)
        comum.registrar_tempo(a, "hough_ajuste", "validacao", t["s"], min(a.n_ajuste, len(conjs["validacao"])))
    json.dump(p, open(os.path.join(a.saida, "hough_parametros.json"), "w"), indent=1)
    for nome, c in conjs.items():
        with comum.cronometro(f"hough {nome}") as t:
            df = rodar(c.imagens, a, p)
        comum.salvar_det(a, "hough", nome, df)
        comum.registrar_tempo(a, "hough", nome, t["s"], len(c), nota=f"{a.nucleos} núcleos")
        print(f"{nome}: {len(df)} candidatos ({len(df) / len(c):.0f} por imagem)")


if __name__ == "__main__":
    main()
