"""2.2 parte 2: simulación de la detección de noticias nuevas. SOLO LECTURA, todo en memoria.

    python simular_nuevas.py                 -> usa la caché de pendientes si existe
    python simular_nuevas.py --recalcular    -> vuelve a correr clasificar_lote (~15 min)
    python simular_nuevas.py --muestras DIR  -> carpeta para muestra_<umbral>.md (por defecto, la actual)
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
import json
import os
import re
import sys

import numpy as np
import pandas as pd

import nuevas_noticias as nn

UMBRALES = (0.50, 0.55, 0.60)
CACHE = "pendientes_simulacion.json"
MUESTRA = 25
SEMILLA = 7


def pendientes_ids():
    if os.path.exists(CACHE) and "--recalcular" not in sys.argv:
        with open(CACHE) as f:
            datos = json.load(f)
        print(f"Pendientes desde la caché {CACHE} ({datos['fecha']}): {len(datos['tweetids'])}")
        return datos["tweetids"]
    import main
    tweets = main.get_tweet_embedding(30)
    asignados, pendientes = main.clasificar_lote(tweets, main.get_topic_embeddings(), main.get_especial_topics())
    ids = [int(t) for t in pendientes["tweetid"]] if len(pendientes) else []
    with open(CACHE, "w") as f:
        json.dump({"fecha": pd.Timestamp.now().isoformat(timespec="seconds"), "sin_topico": len(tweets),
                   "asignados": int(asignados["tweetid"].nunique()) if len(asignados) else 0,
                   "tweetids": ids}, f)
    print(f"Tweets sin tópico: {len(tweets)} | pendientes tras clasificar_lote: {len(ids)}")
    return ids


def corto(texto, n=150):
    return re.sub(r"\s+", " ", str(texto)).strip()[:n].replace("|", "/")


def ejemplos(df, grupo, n=5):
    filas = grupo["filas"]
    X = np.vstack(df["embedding"].iloc[filas].to_list())
    orden = np.argsort(-(X @ grupo["centroide"]))
    return [df.iloc[filas[i]] for i in orden[:n]]


def describir(df, g, activos):
    filas = df.iloc[g["filas"]]
    destino = {"existente": f"→ tópico {g['topic_id']} ({activos.get(g['topic_id'], {}).get('nombre', '?')[:60]})",
               "reabrir": f"→ reabre {g['topic_id']} ({activos.get(g['topic_id'], {}).get('nombre', '?')[:60]})",
               "nuevo": "→ NUEVO"}[g["destino"]]
    return (f"{len(filas)} tweets, {filas['medio'].nunique()} medios, "
            f"{filas['created'].min():%Y-%m-%d} → {filas['created'].max():%Y-%m-%d}, "
            f"sim. con el tópico más parecido {g['similitud']:.2f} {destino}")


def main():
    carpeta = sys.argv[sys.argv.index("--muestras") + 1] if "--muestras" in sys.argv else "."
    ids = pendientes_ids()
    todos = nn.leer_tweets(ids)
    df = nn.con_contenido(todos)
    activos, cerrados = nn.leer_topicos()
    ahora = df["created"].max()
    print(f"Pendientes con embedding v2: {len(todos)} | con contenido (>= {nn.MIN_PALABRAS} palabras): {len(df)} "
          f"| sin contenido: {len(todos) - len(df)}")
    print(f"Tópicos activos (centroide v2): {len(activos)} | inactivos con tweets v2: {len(cerrados)} | "
          f"rango: {df['created'].min():%Y-%m-%d %H:%M} → {ahora:%Y-%m-%d %H:%M}")
    rng = np.random.default_rng(SEMILLA)

    for u in UMBRALES:
        grupos, finales, n_ventanas = nn.backfill(df, activos, cerrados, umbral=u)
        cubiertos = sum(len(g["filas"]) for g in grupos)
        tam = pd.Series([len(g["filas"]) for g in grupos], dtype=int)
        med = pd.Series([df["medio"].iloc[g["filas"]].nunique() for g in grupos], dtype=int)
        dest = pd.Series([g["destino"] if g["destino"] != "existente" else
                          ("existente (previo)" if g["origen_topico"] == "previo" else
                           f"existente ({g['origen_topico']} en el backfill)") for g in grupos])
        apagar = nn.ciclo_de_vida(finales, ahora)
        origen_apagar = pd.Series([finales[t]["origen"] for t in apagar]).value_counts()

        print(f"\n{'=' * 70}\nUMBRAL_GRUPO = {u:.2f}")
        print(f"Ventanas: {n_ventanas} | grupos válidos: {len(grupos)} | tweets cubiertos: {cubiertos} "
              f"({cubiertos / max(len(df), 1):.1%} de los pendientes con contenido)")
        print("Destino de los grupos:\n" + (dest.value_counts().to_string() if len(dest) else "  (ninguno)"))
        if len(tam):
            print("Tamaño:", pd.cut(tam, [3, 4, 6, 10, 20, 10_000], labels=["4", "5-6", "7-10", "11-20", ">20"])
                  .value_counts().sort_index().to_dict(), f"| mediana {tam.median():.0f}, máx {tam.max()}")
            print("Medios:", pd.cut(med, [1, 2, 3, 5, 100], labels=["2", "3", "4-5", "6+"])
                  .value_counts().sort_index().to_dict())
        print(f"Ciclo de vida al final: se desactivarían {len(apagar)} de {len(finales)} tópicos activos "
              f"({origen_apagar.to_dict()})")

        nuevos = [g for g in grupos if g["destino"] == "nuevo"]
        with open(f"grupos_{u:.2f}.md", "w", encoding="utf-8") as f:
            f.write(f"# Grupos NUEVOS con UMBRAL_GRUPO = {u:.2f} ({len(nuevos)} grupos)\n")
            for g in nuevos:
                f.write(f"\n## {finales[g['topic_id']]['nombre']} — ventana {g['ventana']:%Y-%m-%d}\n")
                f.write(f"- {describir(df, g, finales)}\n")
                for r in ejemplos(df, g):
                    f.write(f"  - {r['created']:%m-%d} m{r['medio']} | {corto(r['text'])}\n")

        elegidos = rng.choice(len(grupos), size=min(MUESTRA, len(grupos)), replace=False) if grupos else []
        with open(os.path.join(carpeta, f"muestra_{u:.2f}.md"), "w", encoding="utf-8") as f:
            for k, i in enumerate(sorted(elegidos)):
                g = grupos[i]
                f.write(f"\n[{k + 1}] grupo {i} — {describir(df, g, finales)}\n")
                for r in ejemplos(df, g):
                    f.write(f"  - {r['created']:%m-%d} m{r['medio']} | {corto(r['text'], 120)}\n")
        print(f"Guardado: grupos_{u:.2f}.md y {os.path.join(carpeta, f'muestra_{u:.2f}.md')}")


HISTORIAS = {"Saucedo": r"saucedo", "caso maletas": r"\bmaletas\b", "magisterio": r"magisterio|maestr[oa]s"}
UMBRAL_FRAGMENTACION = 0.75


def pares_parecidos(topicos):
    if len(topicos) < 2:
        return 0
    C = np.vstack([d["centroide"] for d in topicos.values()])
    S = C @ C.T
    return int(np.triu(S >= UMBRAL_FRAGMENTACION, k=1).sum())


def destino_txt(g):
    if g["destino"] != "existente":
        return g["destino"]
    return "existente (previo)" if g["origen_topico"] == "previo" else f"existente ({g['origen_topico']} en el backfill)"


def ficha_topico(t, d):
    ej = " // ".join(corto(x, 90) for x in d.get("ejemplos", [])[:3])
    return f"tópico {t} «{d['nombre'][:60]}» ({d['origen']}): {ej}"


def main_ajustes():
    carpeta = sys.argv[sys.argv.index("--muestras") + 1] if "--muestras" in sys.argv else "."
    umbral = nn.UMBRAL_GRUPO
    df = nn.con_contenido(nn.leer_tweets(pendientes_ids()))
    activos, cerrados = nn.leer_topicos(con_referencias=True)
    ahora = df["created"].max()
    print(f"Pendientes con contenido: {len(df)} | activos: {len(activos)} | inactivos: {len(cerrados)} | "
          f"pares activos con centroide >= {UMBRAL_FRAGMENTACION} antes del backfill: {pares_parecidos(activos)}")
    texto = df["text"].fillna("").str.casefold()
    filas_historia = {h: set(np.where(texto.str.contains(p, regex=True))[0]) for h, p in HISTORIAS.items()}
    rng = np.random.default_rng(SEMILLA)

    for cfg in (nn.CONFIG_SIN_AJUSTES, nn.CONFIG_A, nn.CONFIG_B):
        grupos, finales, _ = nn.backfill(df, activos, cerrados, umbral=umbral, cfg=cfg)
        dest = pd.Series([destino_txt(g) for g in grupos])
        cubiertos = sum(len(g["filas"]) for g in grupos)
        apagar = nn.ciclo_de_vida(finales, ahora)
        print(f"\n{'=' * 70}\n{cfg['nombre']} — UMBRAL_GRUPO {umbral:.2f}")
        print(f"Grupos: {len(grupos)} | tweets cubiertos: {cubiertos} ({cubiertos / len(df):.1%})")
        print("Destino:\n" + dest.value_counts().to_string())
        print(f"Tópicos al final: {len(finales)} | pares con centroide >= {UMBRAL_FRAGMENTACION}: {pares_parecidos(finales)}")
        print(f"Ciclo de vida: se desactivarían {len(apagar)} "
              f"({pd.Series([finales[t]['origen'] for t in apagar]).value_counts().to_dict()})")
        topico_de = {f: g["topic_id"] for g in grupos for f in g["filas"]}
        for h, filas in filas_historia.items():
            por_topico = pd.Series([topico_de[f] for f in filas if f in topico_de]).value_counts()
            print(f"Historia {h}: {len(filas)} tweets pendientes, {int(por_topico.sum())} agrupados | "
                  f"tópicos con >= 3 de sus tweets: {(por_topico >= 3).sum()} | con >= 1: {len(por_topico)}")

        if cfg is nn.CONFIG_SIN_AJUSTES:
            continue
        clave = cfg["nombre"][0]
        with open(os.path.join(carpeta, f"muestra_ajustes_{clave}.md"), "w", encoding="utf-8") as f:
            for titulo, tipo, n in (("ASIGNACIONES", "existente", 20), ("REAPERTURAS", "reabrir", 10),
                                    ("NUEVOS", "nuevo", MUESTRA)):
                cand = [i for i, g in enumerate(grupos) if g["destino"] == tipo]
                elegidos = sorted(rng.choice(len(cand), size=min(n, len(cand)), replace=False)) if cand else []
                f.write(f"\n# {titulo} ({len(elegidos)} de {len(cand)})\n")
                for k, j in enumerate(elegidos):
                    g = grupos[cand[j]]
                    f.write(f"\n[{titulo[0]}{k + 1}] {describir(df, g, finales)}\n")
                    if tipo != "nuevo":
                        f.write(f"  DESTINO: {ficha_topico(g['topic_id'], finales[g['topic_id']])}\n")
                    for r in ejemplos(df, g, 4 if tipo != "nuevo" else 5):
                        f.write(f"  - {r['created']:%m-%d} m{r['medio']} | {corto(r['text'], 110)}\n")
        print(f"Muestra: {os.path.join(carpeta, f'muestra_ajustes_{clave}.md')}")


if __name__ == "__main__":
    main_ajustes() if "--ajustes" in sys.argv else main()
