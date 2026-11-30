"""Degrau 3b: U-Net na imagem inteira, sem depender dos candidatos do Hough.

Alvo: anéis nas bordas das crateras do catálogo (target_masks). As crateras saem
do mapa previsto por correlação com anéis-modelo (como no DeepMoon).

Aumento de dados (--aumento):
  completo  espelhos + rotações de 90°
  vertical  só espelho de cima para baixo: nas fotos WAC o Sol vem de leste/oeste,
            e esse é o único espelho que mantém a iluminação realista
  nenhum

Com --optuna N, busca hiperparâmetros na VALIDAÇÃO (o teste não é usado):
  taxa de aprendizado, nº de filtros, dropout, lote e tipo de aumento.
  Cada tentativa treina em --n-busca imagens por até --epocas-busca épocas, e a
  nota é o F1 em --n-val-busca imagens de validação (mesmo critério da avaliação).
  Depois, o melhor conjunto é treinado com todo o treino, e o limiar do mapa
  usado na extração é escolhido também na validação.
Precisa de GPU para o conjunto completo (no CPU, use --teste-rapido).
"""
import json
import multiprocessing as mp
import os
from functools import partial

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd

import comum
from crateras import avaliacao as av
from crateras import redes

LIMIARES_MAPA = [0.05, 0.1, 0.2, 0.3, 0.5]


def extra(ap):
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--aumento", choices=["completo", "vertical", "nenhum"], default="vertical")
    ap.add_argument("--sem-aumento", action="store_true", help="o mesmo que --aumento nenhum")
    ap.add_argument("--optuna", type=int, default=0, help="nº de tentativas (0 = valores fixos)")
    ap.add_argument("--n-busca", type=int, default=2000, help="imagens de treino por tentativa")
    ap.add_argument("--epocas-busca", type=int, default=10)
    ap.add_argument("--n-val-busca", type=int, default=300,
                    help="imagens de validação usadas para dar nota às tentativas")


def lotes(X, Y, lote, aumento, semente=0):
    """Lotes embaralhados, com o mesmo aumento aplicado à imagem e ao alvo."""
    import keras

    class Lotes(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.rng = np.random.default_rng(semente)
            self.ordem = self.rng.permutation(len(X))

        def __len__(self):
            return int(np.ceil(len(X) / lote))

        def __getitem__(self, i):
            idx = np.sort(self.ordem[i * lote:(i + 1) * lote])
            x, y = X[idx].copy(), Y[idx].copy()
            for j in range(len(idx)):
                if aumento == "completo":
                    k = self.rng.integers(4)
                    x[j], y[j] = np.rot90(x[j], k), np.rot90(y[j], k)
                    if self.rng.random() < 0.5:
                        x[j], y[j] = x[j][:, ::-1], y[j][:, ::-1]
                elif aumento == "vertical" and self.rng.random() < 0.5:
                    x[j], y[j] = x[j][::-1], y[j][::-1]
            return x, y

        def on_epoch_end(self):
            self.ordem = self.rng.permutation(len(X))

    return Lotes()


def extrair(mapas, pool, a, limiar_mapa=0.1):
    extrai = partial(redes.extrair_crateras_do_mapa, rmin=a.rmin, rmax=a.rmax,
                     limiar_mapa=limiar_mapa, limiar_corr=0.2)
    res = pool.map(extrai, list(mapas), chunksize=4)
    linhas = [np.column_stack([np.full(len(d), i), d]) for i, d in enumerate(res) if len(d)]
    df = pd.DataFrame(np.vstack(linhas) if linhas else np.zeros((0, 5)),
                      columns=["img", "x", "y", "r", "score"])
    df["img"] = df["img"].astype(int)
    return df


def construir(hp):
    b = hp["filtros"]
    return redes.unet(filtros=(b, 2 * b, 4 * b, 8 * b), lr=hp["lr"], dropout=hp["dropout"])


def buscar(a, Xtr, Ytr, Xva, Yva, cat_va, pool):
    import keras
    import optuna
    rng = np.random.default_rng(0)
    it = rng.choice(len(Xtr), min(a.n_busca, len(Xtr)), replace=False)
    nv = min(a.n_val_busca, len(Xva))
    cat_nv = cat_va[cat_va.img < nv]

    def objetivo(trial):
        keras.backend.clear_session()
        keras.utils.set_random_seed(0)
        hp = dict(lr=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
                  filtros=trial.suggest_categorical("filtros", [16, 32, 48]),
                  dropout=trial.suggest_float("dropout", 0.0, 0.3),
                  lote=trial.suggest_categorical("lote", [4, 8, 16]),
                  aumento=trial.suggest_categorical("aumento", ["nenhum", "vertical", "completo"]))
        m = construir(hp)
        m.fit(lotes(Xtr[it], Ytr[it], hp["lote"], hp["aumento"]), validation_data=(Xva, Yva),
              epochs=a.epocas_busca, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                       restore_best_weights=True)])
        mapas = m.predict(Xva[:nv], batch_size=16, verbose=0)[..., 0]
        f1, _ = av.f1_validacao(extrair(mapas, pool, a), cat_nv, nv, a.rmin, a.rmax)
        print(f"  tentativa {trial.number}: F1={f1:.4f} {trial.params}", flush=True)
        return f1

    estudo = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    estudo.optimize(objetivo, n_trials=a.optuna)
    estudo.trials_dataframe().to_csv(os.path.join(a.saida, "unet_optuna_tentativas.csv"), index=False)
    json.dump({"melhores": estudo.best_params, "f1_validacao_busca": estudo.best_value},
              open(os.path.join(a.saida, "unet_optuna_melhor.json"), "w"), indent=1)
    print(f"[optuna U-Net] melhor F1 validação {estudo.best_value:.4f} com {estudo.best_params}")
    keras.backend.clear_session()
    return dict(estudo.best_params)


def main():
    import keras
    a = comum.argumentos(__doc__, extra)
    if a.sem_aumento:
        a.aumento = "nenhum"
    keras.utils.set_random_seed(0)
    conjs = comum.carregar(a, com_alvos=True)
    Xtr, Ytr = redes.normalizar_dem(conjs["treino"].imagens), conjs["treino"].alvos[..., None]
    Xva, Yva = redes.normalizar_dem(conjs["validacao"].imagens), conjs["validacao"].alvos[..., None]
    cat_va = conjs["validacao"].catalogo
    # processos de extração criados uma vez, por "spawn" (fork + TensorFlow pode travar)
    pool = mp.get_context("spawn").Pool(a.nucleos)

    hp = dict(lr=3e-4, filtros=32, dropout=0.15, lote=a.lote, aumento=a.aumento)
    if a.optuna:
        with comum.cronometro("busca de hiperparâmetros da U-Net") as tb:
            hp = buscar(a, Xtr, Ytr, Xva, Yva, cat_va, pool)
        comum.registrar_tempo(a, "unet_optuna", "validacao", tb["s"], len(conjs["validacao"]))
        keras.utils.set_random_seed(0)
    print(f"[U-Net] hiperparâmetros do treino final: {hp}")

    m = construir(hp)
    os.makedirs(os.path.join(a.saida, "modelos"), exist_ok=True)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
           keras.callbacks.CSVLogger(os.path.join(a.saida, "unet_historico.csv")),
           keras.callbacks.ModelCheckpoint(os.path.join(a.saida, "modelos", "unet.keras"),
                                           monitor="val_loss", save_best_only=True)]
    with comum.cronometro("treino da U-Net") as t:
        m.fit(lotes(Xtr, Ytr, hp["lote"], hp["aumento"]), validation_data=(Xva, Yva),
              epochs=a.epocas, callbacks=cbs, verbose=2)
    comum.registrar_tempo(a, "unet_treino", "treino", t["s"], len(conjs["treino"]))
    del Xtr, Ytr

    mapas_va = m.predict(Xva, batch_size=16, verbose=0)[..., 0]
    # limiar do mapa na extração: escolhido na validação (n_val_busca imagens)
    nv = min(a.n_val_busca, len(Xva))
    notas = {}
    for lm in LIMIARES_MAPA:
        notas[lm], _ = av.f1_validacao(extrair(mapas_va[:nv], pool, a, lm),
                                       cat_va[cat_va.img < nv], nv, a.rmin, a.rmax)
    lm = max(notas, key=notas.get)
    print(f"[U-Net] F1 de validação por limiar do mapa: {notas} -> escolhido {lm}")
    json.dump({"hiperparametros": hp, "limiar_mapa": lm, "f1_por_limiar_mapa": notas},
              open(os.path.join(a.saida, "unet_config_final.json"), "w"), indent=1)

    for nome in ("validacao", "teste"):
        c = conjs[nome]
        with comum.cronometro(f"U-Net em {nome}") as t1:
            mapas = mapas_va if nome == "validacao" else \
                m.predict(redes.normalizar_dem(c.imagens), batch_size=16, verbose=0)[..., 0]
            df = extrair(mapas, pool, a, lm)
        comum.salvar_det(a, "unet", nome, df)
        comum.registrar_tempo(a, "unet", nome, t1["s"], len(c),
                              nota=f"predição + extração ({a.nucleos} núcleos na extração)")
        if nome == "teste":
            np.save(os.path.join(a.saida, "unet_mapas_teste_amostra.npy"), mapas[:20].astype(np.float16))
    pool.close()


if __name__ == "__main__":
    main()
