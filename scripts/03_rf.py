"""Degrau 2: Random Forest sobre atributos feitos à mão, reavaliando os candidatos do Hough.

Rótulo de cada candidato de treino: 1 se casa (critério do DeepMoon) com alguma
cratera do catálogo embutido, 0 se não. Negativos são subamostrados (no máximo
--neg-por-pos por positivo). O modelo pontua os candidatos de validação e teste.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

import comum
from crateras import atributos, recortes
from crateras.avaliacao import CRITERIOS, _parecidos


def extra(ap):
    ap.add_argument("--neg-por-pos", type=float, default=3.0)
    ap.add_argument("--arvores", type=int, default=300)
    ap.add_argument("--optuna", type=int, default=0,
                    help="nº de tentativas da busca de hiperparâmetros (0 = valores fixos)")
    ap.add_argument("--n-busca", type=int, default=150000,
                    help="candidatos de treino usados em cada tentativa da busca")


MAX_FEAT = {"sqrt": "sqrt", "log2": "log2", "0.1": 0.1, "0.2": 0.2}


def buscar_hiperparametros(a, X, y, Xv, yv):
    """Optuna: maximiza a AUC nos candidatos de validação (o teste não é usado)."""
    import optuna
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), min(a.n_busca, len(X)), replace=False)
    Xb, yb = X[idx], y[idx]

    def objetivo(trial):
        prof = trial.suggest_categorical("max_depth", ["nenhuma", "10", "20", "30"])
        rf = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, step=100),
            max_depth=None if prof == "nenhuma" else int(prof),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            max_features=MAX_FEAT[trial.suggest_categorical("max_features", list(MAX_FEAT))],
            class_weight="balanced_subsample", n_jobs=a.nucleos, random_state=0)
        rf.fit(Xb, yb)
        return roc_auc_score(yv, rf.predict_proba(Xv)[:, 1])

    estudo = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    estudo.optimize(objetivo, n_trials=a.optuna)
    estudo.trials_dataframe().to_csv(os.path.join(a.saida, "rf_optuna_tentativas.csv"), index=False)
    bp = dict(estudo.best_params)
    json.dump({"melhores": bp, "auc_validacao": estudo.best_value},
              open(os.path.join(a.saida, "rf_optuna_melhor.json"), "w"), indent=1)
    print(f"[optuna RF] melhor AUC validação {estudo.best_value:.4f} com {bp}")
    return dict(n_estimators=bp["n_estimators"],
                max_depth=None if bp["max_depth"] == "nenhuma" else int(bp["max_depth"]),
                min_samples_leaf=bp["min_samples_leaf"], max_features=MAX_FEAT[bp["max_features"]])


def rotular(cands, cat):
    dxy, dr = CRITERIOS["deepmoon"]
    y = np.zeros(len(cands), np.int8)
    cg = {i: g[["x", "y", "r"]].to_numpy() for i, g in cat.groupby("img")}
    for i, g in cands.groupby("img"):
        G = cg.get(i)
        if G is None:
            continue
        for k, (x, yy, r) in zip(g.index, g[["x", "y", "r"]].to_numpy()):
            y[k] = _parecidos(x, yy, r, G[:, 0], G[:, 1], G[:, 2], dxy, dr).any()
    return y


def subamostrar(y, razao, semente=0):
    rng = np.random.default_rng(semente)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    neg = rng.choice(neg, min(len(neg), int(razao * len(pos))), replace=False)
    return np.sort(np.concatenate([pos, neg]))


def candidatos(a, nome):
    df = comum.ler_det(a, "hough", nome)
    if df is None:
        raise SystemExit("rode antes scripts/01_hough.py")
    return df.reset_index(drop=True)


def main():
    from sklearn.ensemble import RandomForestClassifier
    a = comum.argumentos(__doc__, extra)
    conjs = comum.carregar(a)
    cache = os.path.join(a.saida, "cache")

    c_tr = candidatos(a, "treino")
    y_tr = rotular(c_tr, conjs["treino"].catalogo)
    sel = subamostrar(y_tr, a.neg_por_pos)
    print(f"treino: {len(c_tr)} candidatos, {y_tr.mean():.1%} positivos; usando {len(sel)}")
    with comum.cronometro("recortes + atributos (treino)"):
        c_sel = c_tr.iloc[sel].reset_index(drop=True)
        R = recortes.recortes(conjs["treino"], c_sel, os.path.join(cache, "recortes_treino_sel.npy"))
        X = atributos.extrair(R)
    hp = dict(n_estimators=a.arvores, max_depth=None, min_samples_leaf=2, max_features="sqrt")
    if a.optuna:
        # validação para a busca: o mesmo sorteio de candidatos que a CNN usa
        c_va = candidatos(a, "validacao")
        y_va = rotular(c_va, conjs["validacao"].catalogo)
        sel_va = subamostrar(y_va, a.neg_por_pos, semente=1)
        with comum.cronometro("recortes + atributos (validação da busca)"):
            Rv = recortes.recortes(conjs["validacao"], c_va, os.path.join(cache, "recortes_validacao.npy"))
            Xv = atributos.extrair(Rv[sel_va])
        with comum.cronometro("busca de hiperparâmetros do RF") as tb:
            hp = buscar_hiperparametros(a, X, y_tr[sel], Xv, y_va[sel_va])
        comum.registrar_tempo(a, "rf_optuna", "validacao", tb["s"], len(conjs["validacao"]))
        del Rv, Xv
    rf = RandomForestClassifier(**hp, class_weight="balanced_subsample", n_jobs=a.nucleos,
                                random_state=0)
    with comum.cronometro("treino do RF") as t:
        rf.fit(X, y_tr[sel])
    comum.registrar_tempo(a, "rf_treino", "treino", t["s"], len(conjs["treino"]))
    os.makedirs(os.path.join(a.saida, "modelos"), exist_ok=True)
    joblib.dump(rf, os.path.join(a.saida, "modelos", "rf.joblib"))

    imp = rf.feature_importances_
    grupos = {g: float(imp[s].sum()) for g, s in atributos.NOMES_GRUPOS.items()}
    pd.Series(grupos).to_csv(os.path.join(a.saida, "rf_importancia_grupos.csv"))
    print("importância por grupo de atributos:", grupos)

    for nome in ("validacao", "teste"):
        c = candidatos(a, nome)
        with comum.cronometro(f"recortes de {nome}") as tr:
            R = recortes.recortes(conjs[nome], c, os.path.join(cache, f"recortes_{nome}.npy"))
        if tr["s"] > 1.0:  # não sobrescreve com o tempo de leitura do cache
            comum.registrar_tempo(a, "recortes", nome, tr["s"], len(conjs[nome]))
        with comum.cronometro(f"RF em {nome}") as t:
            p = np.empty(len(c))
            for i in range(0, len(c), 50000):
                p[i:i + 50000] = rf.predict_proba(atributos.extrair(R[i:i + 50000]))[:, 1]
        out = c[["img", "x", "y", "r"]].copy()
        out["score"] = p
        comum.salvar_det(a, "rf", nome, out)
        comum.registrar_tempo(a, "rf", nome, t["s"], len(conjs[nome]),
                              nota="atributos + predição (sem Hough e recortes)")


if __name__ == "__main__":
    main()
