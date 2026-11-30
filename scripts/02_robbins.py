"""Segunda referência (opcional): catálogo do Robbins projetado nos recortes de validação e teste.

Antes de projetar, confere a conversão de coordenadas no catálogo embutido
(que tem Long/Lat e x/y gravados). Se a diferença passar de 1 px, para com erro.

Uso:
  python scripts/02_robbins.py --dados dados --robbins lunar_crater_database_robbins_2018.csv
"""
import json
import os

import comum
from crateras import robbins


def extra(ap):
    ap.add_argument("--robbins", required=True, help="CSV do catálogo do Robbins (USGS)")
    ap.add_argument("--col-lon")
    ap.add_argument("--col-lat")
    ap.add_argument("--col-diam")
    ap.add_argument("--tolerancia-px", type=float, default=1.0)


def main():
    a = comum.argumentos(__doc__, extra)
    conjs = comum.carregar(a, quais=("validacao", "teste"))
    pasta = os.path.join(a.saida, "catalogos")
    os.makedirs(pasta, exist_ok=True)
    checagem = {}
    for nome, c in conjs.items():
        r = robbins.verificar_contra_embutido(c)
        checagem[nome] = r
        print(f"[checagem] {nome}: {r}")
        if r["pos_p99_px"] > a.tolerancia_px:
            raise SystemExit(f"Conversão de coordenadas não bate com o DeepMoon em {nome} "
                             f"(p99 = {r['pos_p99_px']:.2f} px). Não use o Robbins sem investigar.")
    json.dump(checagem, open(os.path.join(pasta, "checagem_projecao.json"), "w"), indent=1)

    cat = robbins.ler_catalogo(a.robbins, a.col_lon, a.col_lat, a.col_diam)
    for nome, c in conjs.items():
        proj = robbins.catalogo_no_conjunto(c, cat)
        proj.to_csv(os.path.join(pasta, f"robbins_{nome}.csv.gz"), index=False)
        na_faixa = proj[(proj.r >= a.rmin) & (proj.r <= a.rmax)]
        emb = c.catalogo[(c.catalogo.r >= a.rmin) & (c.catalogo.r <= a.rmax)]
        print(f"{nome}: Robbins {len(na_faixa)} crateras na faixa de raios "
              f"vs {len(emb)} no catálogo embutido")


if __name__ == "__main__":
    main()
