"""Opções comuns a todos os scripts e funções de leitura/escrita dos resultados."""
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def argumentos(descricao, extra=None):
    ap = argparse.ArgumentParser(description=descricao)
    ap.add_argument("--dados", default="dados", help="pasta com dev_*.hdf5 e test_*.hdf5")
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--n-treino", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-teste", type=int, default=1000)
    ap.add_argument("--rmin", type=int, default=5)
    ap.add_argument("--rmax", type=int, default=40)
    ap.add_argument("--nucleos", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--teste-rapido", action="store_true",
                    help="usa só 40/20/20 imagens, para conferir que tudo roda")
    if extra:
        extra(ap)
    a = ap.parse_args()
    if a.teste_rapido:
        a.n_treino, a.n_val, a.n_teste = 40, 20, 20
    os.makedirs(a.saida, exist_ok=True)
    with open(os.path.join(a.saida, f"args_{os.path.basename(sys.argv[0])}.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    return a


def carregar(a, quais=("treino", "validacao", "teste"), com_alvos=False):
    from crateras import dados
    return dados.carregar(a.dados, quais, a.n_treino, a.n_val, a.n_teste, com_alvos=com_alvos)


def cam_det(a, metodo, conj):
    return os.path.join(a.saida, "deteccoes", f"{metodo}_{conj}.csv.gz")


def salvar_det(a, metodo, conj, df):
    os.makedirs(os.path.join(a.saida, "deteccoes"), exist_ok=True)
    df.to_csv(cam_det(a, metodo, conj), index=False)


def ler_det(a, metodo, conj):
    c = cam_det(a, metodo, conj)
    return pd.read_csv(c) if os.path.exists(c) else None


def registrar_tempo(a, metodo, conj, segundos, n_img, nota=""):
    cam = os.path.join(a.saida, "tempos.json")
    t = json.load(open(cam)) if os.path.exists(cam) else {}
    t[f"{metodo}/{conj}"] = {"s_total": segundos, "n_img": n_img,
                             "s_por_img": segundos / max(n_img, 1), "nota": nota}
    json.dump(t, open(cam, "w"), indent=1)


@contextmanager
def cronometro(rotulo):
    t0 = time.perf_counter()
    caixa = {}
    yield caixa
    caixa["s"] = time.perf_counter() - t0
    print(f"[tempo] {rotulo}: {caixa['s']:.1f} s")
