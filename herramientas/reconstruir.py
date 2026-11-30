"""
Paso 2.1: migra los centroides de topic_embeddings al modelo nuevo y mide
qué umbrales corresponden ahora.

    python reconstruir_centroides.py            -> solo diagnóstico, no escribe nada
    python reconstruir_centroides.py --guardar  -> actualiza topic_embeddings

Antes de escribir guarda un respaldo JSON con todos los centroides actuales.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import helper
from main import (get_db_connection, calcular_centroide_robusto,
                  TOPICS_ESPECIALES, MODEL_NAME)

SIMULAR = "--guardar" not in sys.argv
MIN_TWEETS = 3
MAX_CONSULTAS = 3000      # tweets de muestra para medir referencias



def auc(positivos, negativos):
    """Probabilidad de que un valor 'propio' supere a uno 'ajeno' (1.0 = separación perfecta)."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(positivos)), np.zeros(len(negativos))]
    return roc_auc_score(y, np.r_[positivos, negativos])


def pct(valores):
    q = np.percentile(valores, [5, 10, 25, 50, 75, 90, 95])
    return " | ".join(f"p{k}={v:.3f}" for k, v in zip([5, 10, 25, 50, 75, 90, 95], q))


def normalizar(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


def diagnostico_centroides(d, nuevos):
    ids = list(nuevos)
    pos = {tid: k for k, tid in enumerate(ids)}
    C = np.array([nuevos[t][0] for t in ids], dtype=np.float32)
    X = normalizar(d["embedding"].tolist())
    S = X @ C.T
    filas = np.arange(len(d))
    col = d["topic_id"].map(pos).to_numpy()
    propio = S[filas, col].copy()
    S[filas, col] = -1
    ajeno = S.max(axis=1)
    print("\n=== CENTROIDES (para UMBRAL_CANDIDATO / UMBRAL) ===")
    print("Tweet vs SU centroide:        ", pct(propio))
    print("Tweet vs OTRO centroide (máx):", pct(ajeno))
    print("Margen (propio - otro):       ", pct(propio - ajeno))
    print(f"Tweets más cerca de otro tópico que del suyo: {(ajeno > propio).mean():.1%}")
    CC = C @ C.T
    np.fill_diagonal(CC, -1)
    print("\n=== ENTRE TÓPICOS (para UMBRAL_NUEVO_TOPIC / fusión) ===")
    print("Centroide vs centroide más parecido:", pct(CC.max(axis=1)))
    print(f"AUC centroide (propio vs otro): {auc(propio, ajeno):.3f}")


def diagnostico_referencias(d, nuevos):
    tam = d["topic_id"].value_counts()
    validos = [t for t in tam.index if tam[t] >= helper.MIN_REFERENCIAS_TOPIC and t in nuevos]
    d = d[d["topic_id"].isin(validos)].reset_index(drop=True)
    if len(validos) < 2:
        print("\nPocos tópicos con referencias suficientes para medir.")
        return
    X = normalizar(d["embedding"].tolist())
    etiquetas = d["topic_id"].to_numpy()

    C = np.array([nuevos[t][0] for t in validos], dtype=np.float32)
    CC = C @ C.T
    np.fill_diagonal(CC, -1)
    vecino = {validos[k]: validos[int(np.argmax(CC[k]))] for k in range(len(validos))}

    rng = np.random.default_rng(42)
    consultas = rng.choice(len(d), size=min(MAX_CONSULTAS, len(d)), replace=False)
    top5_propio, top5_ajeno, coinc_propio, coinc_ajeno = [], [], [], []

    for inicio in range(0, len(consultas), 500):
        idx = consultas[inicio:inicio + 500]
        S = X[idx] @ X.T
        for fila, i in zip(S, idx):
            fila = fila.copy()
            fila[i] = -1
            fila[fila >= helper.SIMILITUD_MAX_ENTRE_REFERENCIAS] = -1   # casi duplicados
            t = etiquetas[i]
            p = fila[etiquetas == t]
            a = fila[etiquetas == vecino[t]]
            top5_propio.append(float(np.mean(np.sort(p)[-5:])))
            top5_ajeno.append(float(np.mean(np.sort(a)[-5:])))
            coinc_propio.append(np.sort(p)[-helper.MIN_COINCIDENCIAS_REFERENCIA])
            coinc_ajeno.append(np.sort(a)[-helper.MIN_COINCIDENCIAS_REFERENCIA])

    print("\n=== REFERENCIAS (helper.py) ===")
    print("Promedio top-5 con SU tópico:          ", pct(top5_propio))
    print("Promedio top-5 con tópico VECINO:      ", pct(top5_ajeno))
    n = helper.MIN_COINCIDENCIAS_REFERENCIA
    print(f"{n}.ª mejor similitud con SU tópico:     ", pct(coinc_propio))
    print(f"{n}.ª mejor similitud con tópico VECINO: ", pct(coinc_ajeno))
    print(f"AUC promedio top-5: {auc(top5_propio, top5_ajeno):.3f}")
    print(f"AUC 3.ª mejor:      {auc(coinc_propio, coinc_ajeno):.3f}")


def main():
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    cur.execute("SELECT topic_id, embedding_vector FROM topic_embeddings")
    centroides_actuales = {r["topic_id"]: r["embedding_vector"] for r in cur.fetchall()}

    marcas = ",".join(["%s"] * len(TOPICS_ESPECIALES))
    cur.execute(f"""
        SELECT tt.topic_id, tt.tweetid, t.text, e.embedding_vector
        FROM topic_tweets tt
        JOIN topics tp ON tp.topic_id = tt.topic_id
        JOIN Tweets t ON t.tweetid = tt.tweetid
        JOIN tweet_embeddings e ON e.tweetid = tt.tweetid AND e.model_name = %s
        WHERE tp.topic_name NOT IN ({marcas})
          AND {helper.TOPIC_PRINCIPAL_SQL}
    """, (MODEL_NAME, *TOPICS_ESPECIALES))
    df = pd.DataFrame(cur.fetchall())
    if df.empty:
        print("No hay tweets asignados con el modelo nuevo todavía.")
        return
    df["topic_id"] = df["topic_id"].astype(int)
    df["embedding"] = df["embedding_vector"].map(json.loads)
    df["embedding"] = list(helper.centrar(df["embedding"].tolist()))

    nuevos = {}
    for topic_id, grupo in df.groupby("topic_id"):
        centroide, usados, mediana = calcular_centroide_robusto(grupo)
        if centroide is not None and usados >= MIN_TWEETS:
            nuevos[int(topic_id)] = (centroide, usados, mediana)

    print(f"Tweets asignados con embedding nuevo: {df['tweetid'].nunique()}")
    print(f"Tópicos con tweets del modelo nuevo: {df['topic_id'].nunique()}")
    print(f"Tópicos reconstruibles (>= {MIN_TWEETS} textos únicos): {len(nuevos)}")
    print("Similitud mediana interna:", pct([m for _, _, m in nuevos.values()]))

    d = df[df["topic_id"].isin(nuevos)].drop_duplicates("tweetid").reset_index(drop=True)
    if len(nuevos) > 1:
        diagnostico_centroides(d, nuevos)
        diagnostico_referencias(d, nuevos)

    # Tópicos activos y no especiales que no se pudieron recalcular: su centroide quedaría en el espacio
    # anterior (mismas 768 dims, así que main.py no lo descartaría). Se desactivan.
    cur.execute(f"SELECT topic_id FROM topics WHERE active = 1 AND topic_name NOT IN ({marcas})",
                tuple(TOPICS_ESPECIALES))
    desactivar = sorted(int(r["topic_id"]) for r in cur.fetchall() if int(r["topic_id"]) not in nuevos)
    print(f"\nTópicos activos no especiales sin recalcular (se desactivan con --guardar): {len(desactivar)}")

    archivo = f"respaldo_centroides_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(archivo, "w") as f:
        json.dump({"centroides": centroides_actuales, "topicos_desactivados": desactivar}, f)
    print(f"Respaldo guardado: {archivo} ({len(centroides_actuales)} centroides, "
          f"{len(desactivar)} ids a desactivar)")

    if SIMULAR:
        print("\nSIMULACIÓN: no se modificó la base. Ejecuta con --guardar para aplicar.")
        cur.close()
        conn.close()
        return

    try:
        cur.executemany(
            "UPDATE topic_embeddings SET embedding_vector = %s, updated_at = NOW() WHERE topic_id = %s",
            [(json.dumps(c), tid) for tid, (c, _, _) in nuevos.items()],
        )
        if desactivar:
            cur.executemany("UPDATE topics SET active = 0 WHERE topic_id = %s", [(t,) for t in desactivar])
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()
    print(f"\nCentroides actualizados: {len(nuevos)} | tópicos desactivados: {len(desactivar)}")


if __name__ == "__main__":
    main()