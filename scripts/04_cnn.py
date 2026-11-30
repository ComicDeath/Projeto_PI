"""Degrau 3a: a CNN da Aula 9 reavaliando os mesmos candidatos do Hough que o RF recebe.

Mesmos rótulos e mesma subamostragem do RF. Validação: candidatos do conjunto
de validação (também subamostrados), com early stopping na AUC.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json

import numpy as np

import comum
from crateras import recortes, redes

rf_mod = __import__("03_rf")


def extra(ap):
    ap.add_argument("--neg-por-pos", type=float, default=3.0)
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--lote", type=int, default=256)
    ap.add_argument("--optuna", type=int, default=0,
                    help="nº de tentativas da busca de hiperparâmetros (0 = valores da Aula 9)")
    ap.add_argument("--epocas-busca", type=int, default=15, help="máximo de épocas por tentativa")


def buscar_hiperparametros(a, dados, pesos):
    """Optuna: maximiza a melhor AUC de validação em até --epocas-busca épocas."""
    import keras
    import optuna

    def objetivo(trial):
        keras.backend.clear_session()
        keras.utils.set_random_seed(0)
        hp = dict(lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
                  largura=trial.suggest_categorical("largura", [0.5, 1.0, 2.0]),
                  densa=trial.suggest_categorical("densa", [64, 128, 256]),
                  dropout=trial.suggest_float("dropout", 0.0, 0.5),
                  aumento=trial.suggest_categorical("aumento", ["nenhum", "vertical", "completo"]))
        lote = trial.suggest_categorical("lote", [128, 256, 512])
        m = redes.cnn_recortes(recortes.LADO, **hp)
        h = m.fit(*dados["treino"], validation_data=dados["validacao"], epochs=a.epocas_busca,
                  batch_size=lote, class_weight=pesos, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=3)])
        melhor = float(max(h.history["val_auc"]))
        print(f"  tentativa {trial.number}: AUC={melhor:.4f} {trial.params}", flush=True)
        return melhor

    estudo = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    estudo.optimize(objetivo, n_trials=a.optuna)
    estudo.trials_dataframe().to_csv(os.path.join(a.saida, "cnn_optuna_tentativas.csv"), index=False)
    bp = dict(estudo.best_params)
    json.dump({"melhores": bp, "auc_validacao": estudo.best_value},
              open(os.path.join(a.saida, "cnn_optuna_melhor.json"), "w"), indent=1)
    print(f"[optuna CNN] melhor AUC validação {estudo.best_value:.4f} com {bp}")
    keras.backend.clear_session()
    lote = bp.pop("lote")
    return bp, lote


def main():
    import keras
    a = comum.argumentos(__doc__, extra)
    keras.utils.set_random_seed(0)
    conjs = comum.carregar(a)
    cache = os.path.join(a.saida, "cache")

    dados = {}
    for nome in ("treino", "validacao"):
        c = rf_mod.candidatos(a, nome)
        y = rf_mod.rotular(c, conjs[nome].catalogo)
        sel = rf_mod.subamostrar(y, a.neg_por_pos, semente=1 if nome == "validacao" else 0)
        if nome == "treino":  # o mesmo sorteio do RF: reaproveita o cache dele
            c_sel = c.iloc[sel].reset_index(drop=True)
            R = recortes.recortes(conjs[nome], c_sel, os.path.join(cache, "recortes_treino_sel.npy"))
        else:
            R = recortes.recortes(conjs[nome], c, os.path.join(cache, f"recortes_{nome}.npy"))[sel]
        dados[nome] = (R[..., None], y[sel].astype(np.float32))
        print(f"{nome}: {len(sel)} recortes, {y[sel].mean():.1%} positivos")

    pesos = {0: 1.0, 1: float((dados["treino"][1] == 0).sum() / max((dados["treino"][1] == 1).sum(), 1))}
    hp, lote = {}, a.lote
    if a.optuna:
        with comum.cronometro("busca de hiperparâmetros da CNN") as tb:
            hp, lote = buscar_hiperparametros(a, dados, pesos)
        comum.registrar_tempo(a, "cnn_optuna", "validacao", tb["s"], len(conjs["validacao"]))
        keras.utils.set_random_seed(0)
    m = redes.cnn_recortes(recortes.LADO, **hp)
    m.summary()
    os.makedirs(os.path.join(a.saida, "modelos"), exist_ok=True)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6,
                                         restore_best_weights=True),
           keras.callbacks.CSVLogger(os.path.join(a.saida, "cnn_historico.csv")),
           keras.callbacks.ModelCheckpoint(os.path.join(a.saida, "modelos", "cnn.keras"),
                                           monitor="val_auc", mode="max", save_best_only=True)]
    with comum.cronometro("treino da CNN") as t:
        m.fit(*dados["treino"], validation_data=dados["validacao"], epochs=a.epocas,
              batch_size=lote, class_weight=pesos, callbacks=cbs, verbose=2)
    comum.registrar_tempo(a, "cnn_treino", "treino", t["s"], len(conjs["treino"]))

    for nome in ("validacao", "teste"):
        c = rf_mod.candidatos(a, nome)
        with comum.cronometro(f"CNN em {nome}") as t:
            R = recortes.recortes(conjs[nome], c, os.path.join(cache, f"recortes_{nome}.npy"))
            p = m.predict(R[..., None], batch_size=2048, verbose=0).ravel()
        out = c[["img", "x", "y", "r"]].copy()
        out["score"] = p
        comum.salvar_det(a, "cnn", nome, out)
        comum.registrar_tempo(a, "cnn", nome, t["s"], len(conjs[nome]),
                              nota="predição (sem Hough e recortes)")


if __name__ == "__main__":
    main()
