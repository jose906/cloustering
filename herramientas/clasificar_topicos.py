"""Tarea 3, paso 1: ficha de cada tópico activo y no especial para clasificarlo como NOTICIA / TEMA / FORMATO.
Solo lectura (SELECT). Genera topicos_para_revisar.md.

    python clasificar_topicos.py
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
import json

import numpy as np
import pandas as pd

import helper
from main import get_db_connection, TOPICS_ESPECIALES, MODEL_NAME

ARCHIVO = "topicos_para_revisar.md"
SEMILLA = 3


def leer():
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    marcas = ",".join(["%s"] * len(TOPICS_ESPECIALES))
    cur.execute(f"""
        SELECT tp.topic_id, tp.topic_name, tp.first_seen, tp.last_seen, tp.total_tweets,
               te.embedding_vector AS centroide
        FROM topics tp
        LEFT JOIN topic_embeddings te ON te.topic_id = tp.topic_id
        WHERE tp.active = 1 AND tp.topic_name NOT IN ({marcas})
    """, tuple(TOPICS_ESPECIALES))
    topicos = pd.DataFrame(cur.fetchall())
    ids = topicos["topic_id"].astype(int).tolist()
    marcas_ids = ",".join(["%s"] * len(ids))
    cur.execute(f"""
        SELECT tt.topic_id, tt.tweetid, t.text, t.created, t.TweetUser_idTweetUser AS medio, e.embedding_vector
        FROM topic_tweets tt
        JOIN Tweets t ON t.tweetid = tt.tweetid
        JOIN tweet_embeddings e ON e.tweetid = tt.tweetid AND e.model_name = %s
        WHERE tt.topic_id IN ({marcas_ids}) AND {helper.TOPIC_PRINCIPAL_SQL}
    """, (MODEL_NAME, *ids))
    tweets = pd.DataFrame(cur.fetchall())
    cur.close()
    conn.close()
    return topicos, tweets


def cohesion(X):
    """Mediana, sobre los tweets del tópico, del promedio de sus 5 vecinos más parecidos del mismo tópico
    (sin contarse a sí mismo ni casi duplicados), como las referencias de helper.py."""
    if len(X) < 2:
        return None
    S = X @ X.T
    np.fill_diagonal(S, -1)
    S[S >= helper.SIMILITUD_MAX_ENTRE_REFERENCIAS] = -1
    top = np.sort(S, axis=1)[:, -5:]
    top = np.where(top < -0.5, np.nan, top)
    valores = np.nanmean(top, axis=1)
    valores = valores[np.isfinite(valores)]
    return float(np.median(valores)) if len(valores) else None


def corto(texto, n=200):
    return " ".join(str(texto).split())[:n].replace("|", "/")


def main():
    topicos, tweets = leer()
    tweets["topic_id"] = tweets["topic_id"].astype(int)
    tweets["created"] = pd.to_datetime(tweets["created"])
    tweets["embedding"] = list(helper.centrar([json.loads(v) for v in tweets["embedding_vector"]]))
    rng = np.random.default_rng(SEMILLA)

    lineas = [f"# Tópicos para revisar ({len(topicos)} activos no especiales; tweets con embedding {MODEL_NAME})\n"]
    resumen = []
    for tp in topicos.sort_values("topic_id").itertuples():
        g = tweets[tweets["topic_id"] == int(tp.topic_id)].drop_duplicates("tweetid")
        n = len(g)
        X = np.vstack(g["embedding"].to_list()) if n else np.zeros((0, 768), dtype=np.float32)
        coh = cohesion(X)
        cercanos = []
        if n and tp.centroide:
            c = np.asarray(json.loads(tp.centroide), dtype=np.float32)
            if c.shape[0] == X.shape[1]:
                sims = X @ (c / np.linalg.norm(c))
                orden = np.argsort(-sims)
                cercanos = [(float(sims[i]), g.iloc[i]) for i in orden[:4]]
        usados = {r["tweetid"] for _, r in cercanos}
        resto = g[~g["tweetid"].isin(usados)]
        azar = resto.iloc[rng.choice(len(resto), size=min(4, len(resto)), replace=False)] if len(resto) else resto

        medios = g["medio"].nunique()
        dias = g["created"].dt.date.nunique()
        desde = g["created"].min().date() if n else None
        hasta = g["created"].max().date() if n else None
        resumen.append((int(tp.topic_id), tp.topic_name, n, medios, dias, desde, hasta, coh))

        lineas.append(f"\n## {tp.topic_id} — {tp.topic_name}")
        lineas.append(f"- Tweets v2: {n} (total histórico: {tp.total_tweets}) | medios distintos: {medios} | "
                      f"días con actividad: {dias}")
        lineas.append(f"- Fechas (tweets v2): {desde} → {hasta} | first_seen/last_seen del tópico: "
                      f"{str(tp.first_seen)[:10]} → {str(tp.last_seen)[:10]}")
        lineas.append(f"- Cohesión mediana (top-5): {coh:.3f}" if coh is not None else "- Cohesión mediana (top-5): —")
        if cercanos:
            lineas.append("- Más cercanos al centroide:")
            for s, r in cercanos:
                lineas.append(f"  - [{s:.2f}] {r['created']:%Y-%m-%d} m{r['medio']} | {corto(r['text'])}")
        if len(azar):
            lineas.append("- Al azar:")
            for r in azar.itertuples():
                lineas.append(f"  - {r.created:%Y-%m-%d} m{r.medio} | {corto(r.text)}")
        if not n:
            lineas.append("- (sin tweets con embedding v2)")

    with open(ARCHIVO, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")
    df = pd.DataFrame(resumen, columns=["topic_id", "nombre", "tweets_v2", "medios", "dias", "desde", "hasta", "cohesion"])
    print(f"Tópicos: {len(df)} | sin tweets v2: {(df.tweets_v2 == 0).sum()} | con menos de 5: {(df.tweets_v2 < 5).sum()}")
    print(f"Generado: {ARCHIVO}")


if __name__ == "__main__":
    main()
