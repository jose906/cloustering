"""Detección de noticias nuevas con grupos chicos de varios medios (2.2 partes 2 y 4).
Reemplaza en main.py el flujo UMAP+HDBSCAN. Este módulo NO escribe en la base: devuelve decisiones;
main.py las aplica (o solo las registra con DRY_RUN=1) y simular_nuevas.py las cuenta.
"""
import json
import re
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

import helper

MODEL_NAME = helper.MODEL_NAME


def _main():
    """main importa este módulo, así que `main` se importa recién al usarlo (evita la importación circular)."""
    import main
    return main


def get_db_connection():
    return _main().get_db_connection()

UMBRAL_GRUPO = 0.60              # aprobado en 2.2-2 (22/25 COHERENTE, 0 MEZCLADO)
MARGEN_PERIFERIA = 0.05          # fuera si la similitud con el centroide < UMBRAL_GRUPO - margen
MIN_TWEETS_GRUPO = 4
MIN_MEDIOS_GRUPO = 2
MIN_TEXTOS_UNICOS = 3
SIMILITUD_CASI_DUPLICADO = 0.95
MIN_PALABRAS = 4                 # menos palabras = sin contenido (parte 4: __SOLO_LINK__)
HORAS_VENTANA = 72
HORAS_PASO = 24
DIAS_REAPERTURA = 14
HORAS_VIDA = 72                  # ciclo de vida: se desactiva si su tweet más reciente es más viejo

# Cuentas que publican los mismos textos (>= 30% de textos limpios idénticos en 30 días, 2.2-2b).
# Cuentan como UN solo medio. Clave: cuenta (TweetUser_idTweetUser) -> cuenta principal del grupo.
MEDIOS_HERMANOS = {
    129827792: 209279715,        # @GrupoFides (Radio Fides Bolivia) -> @noticiasfides (Agencia de Noticias Fides): 33,8%
}

# Destino de un grupo (variante A, aprobada en 2.2-2b): centroide del grupo vs centroide del tópico.
UMBRAL_ASIGNAR_GRUPO = 0.75      # a un tópico activo
UMBRAL_REABRIR_GRUPO = 0.75      # a un inactivo reabrible con último tweet de hace < DIAS_REAPERTURA

# Tópicos que nunca se reabren (lista fija; Cloud Run no tiene los CSV). Los especiales ya quedan
# fuera por nombre. Generada el 30-11-2026 desde auditoria_topicos.csv, decisiones_manuales.csv,
# clasificacion_topicos.csv y respaldo_limpieza_20261129_213419.json.
_NO_REABRIBLES_AUDITORIA_3 = frozenset({  # auditoría 3 (sin_contenido, tema_amplio, desactivar, formato) + clasificar_topicos (TEMA, FORMATO): 69
    3, 4, 6, 8, 19, 21, 24, 25, 29, 30, 31, 33, 34, 35, 36, 38, 40, 60, 68, 92, 96, 99, 111,
    113, 116, 129, 130, 133, 134, 135, 136, 137, 138, 144, 152, 163, 165, 169, 176, 178, 185,
    268, 270, 273, 288, 295, 308, 310, 311, 320, 326, 369, 399, 438, 459, 475, 476, 512, 523,
    533, 538, 552, 578, 615, 715, 734, 788, 803, 938,
})
_NO_REABRIBLES_AUDITORIA_21 = frozenset({  # desactivados por la auditoría del 2.1: 98
    7, 35, 36, 42, 53, 56, 58, 65, 66, 67, 72, 74, 75, 78, 81, 82, 84, 94, 95, 103, 112, 114,
    115, 116, 118, 129, 130, 134, 149, 152, 155, 161, 164, 165, 166, 169, 171, 174, 177, 184,
    185, 197, 202, 203, 245, 249, 272, 306, 308, 314, 320, 321, 329, 345, 362, 364, 367, 369,
    377, 382, 386, 389, 401, 427, 431, 438, 445, 450, 452, 471, 476, 485, 507, 519, 530, 576,
    610, 613, 724, 741, 800, 805, 813, 816, 823, 832, 839, 840, 880, 892, 908, 923, 931, 933,
    935, 937, 960, 970,
})
_NO_REABRIBLES_FUSION = frozenset({  # 'fusionar_con_X' con X no reabrible (161 -> 33, TEMA)
    161,
})
TOPICS_NO_REABRIBLES = _NO_REABRIBLES_AUDITORIA_3 | _NO_REABRIBLES_AUDITORIA_21 | _NO_REABRIBLES_FUSION  # 152

# Configuraciones de la simulación 2.2-2b
CONFIG_SIN_AJUSTES = {"nombre": "sin ajustes", "hermanos": False, "modo": "centroide",
                      "umbral_asignar": 0.80, "umbral_reabrir": 0.85}
CONFIG_A = {"nombre": "A (centroide 0.75)", "hermanos": True, "modo": "centroide",
            "umbral_asignar": UMBRAL_ASIGNAR_GRUPO, "umbral_reabrir": UMBRAL_REABRIR_GRUPO}
CONFIG_PRODUCCION = CONFIG_A
CONFIG_B = {"nombre": "B (referencias)", "hermanos": True, "modo": "referencias",
            "candidatos": 3, "umbral_candidato": 0.60, "fraccion_acepta": 0.50}


def medio_canonico(medio, hermanos=True):
    medio = int(medio)
    return MEDIOS_HERMANOS.get(medio, medio) if hermanos else medio


# ---------------------------------------------------------------------------
# Lectura (solo SELECT)
# ---------------------------------------------------------------------------
def leer_tweets(tweetids):
    """Vector v2 CENTRADO, fecha, medio y texto de los tweets indicados."""
    ids = [int(t) for t in tweetids]
    filas = []
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    for i in range(0, len(ids), 1000):
        lote = ids[i:i + 1000]
        marcas = ",".join(["%s"] * len(lote))
        cur.execute(f"""
            SELECT t.tweetid, t.created, t.TweetUser_idTweetUser AS medio, t.text,
                   e.texto_preprocesado, e.embedding_vector
            FROM Tweets t
            JOIN tweet_embeddings e ON e.tweetid = t.tweetid AND e.model_name = %s
            WHERE t.tweetid IN ({marcas})
        """, (MODEL_NAME, *lote))
        filas.extend(cur.fetchall())
    cur.close()
    conn.close()
    df = pd.DataFrame(filas)
    if df.empty:
        return df
    df["created"] = pd.to_datetime(df["created"])
    df["embedding"] = list(helper.centrar([json.loads(v) for v in df["embedding_vector"]]))
    return df.drop(columns="embedding_vector").sort_values("created").reset_index(drop=True)


def con_contenido(df):
    palabras = df["texto_preprocesado"].fillna("").str.split().str.len()
    return df[palabras >= MIN_PALABRAS].reset_index(drop=True)


def leer_topicos(con_referencias=False):
    """Tópicos no especiales. Activos: centroide guardado (v2, centrado). Inactivos: centroide recalculado
    en memoria con sus tweets v2. Incluye el tweet más reciente de cada uno, 3 textos de ejemplo y,
    si se pide, las referencias de helper.cargar_referencias_topics."""
    TOPICS_ESPECIALES = _main().TOPICS_ESPECIALES
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    marcas = ",".join(["%s"] * len(TOPICS_ESPECIALES))
    cur.execute(f"""
        SELECT tp.topic_id, tp.topic_name, tp.active, te.embedding_vector
        FROM topics tp LEFT JOIN topic_embeddings te ON te.topic_id = tp.topic_id
        WHERE tp.topic_name NOT IN ({marcas})
    """, tuple(TOPICS_ESPECIALES))
    topicos = {int(r["topic_id"]): r for r in cur.fetchall()}
    cur.execute("""
        SELECT tt.topic_id, MAX(t.created) AS ultimo
        FROM topic_tweets tt JOIN Tweets t ON t.tweetid = tt.tweetid
        GROUP BY tt.topic_id
    """)
    ultimo = {int(r["topic_id"]): pd.Timestamp(r["ultimo"]) for r in cur.fetchall() if r["ultimo"]}
    activos_ids = [t for t, r in topicos.items() if r["active"]]
    inactivos_ids = [t for t, r in topicos.items() if not r["active"]]
    miembros = []
    ids = activos_ids + inactivos_ids
    for i in range(0, len(ids), 500):
        lote = ids[i:i + 500]
        m = ",".join(["%s"] * len(lote))
        cur.execute(f"""
            SELECT tt.topic_id, t.text, e.embedding_vector
            FROM topic_tweets tt
            JOIN Tweets t ON t.tweetid = tt.tweetid
            JOIN tweet_embeddings e ON e.tweetid = tt.tweetid AND e.model_name = %s
            WHERE tt.topic_id IN ({m}) AND {helper.TOPIC_PRINCIPAL_SQL}
        """, (MODEL_NAME, *lote))
        miembros.extend(cur.fetchall())
    cur.close()
    conn.close()

    m = pd.DataFrame(miembros)
    m["embedding"] = list(helper.centrar([json.loads(v) for v in m["embedding_vector"]]))
    por_topico = {int(t): g for t, g in m.groupby("topic_id")}

    def ficha(t, centroide):
        g = por_topico.get(t)
        ejemplos = []
        if g is not None:
            sims = np.vstack(g["embedding"].to_list()) @ centroide
            ejemplos = [g["text"].iloc[i] for i in np.argsort(-sims)[:3]]
        return {"nombre": topicos[t]["topic_name"], "centroide": centroide, "ultimo": ultimo.get(t),
                "origen": "previo", "ejemplos": ejemplos, "refs": None}

    activos, cerrados = {}, {}
    for t in activos_ids:
        v = topicos[t]["embedding_vector"]
        if v:
            c = np.asarray(json.loads(v), dtype=np.float32)
            if c.shape[0] == 768:
                activos[t] = ficha(t, c / np.linalg.norm(c))
    for t in inactivos_ids:
        g = por_topico.get(t)
        if g is not None:
            c = np.mean(np.vstack(g["embedding"].to_list()), axis=0)
            cerrados[t] = ficha(t, c / np.linalg.norm(c))

    if con_referencias:
        lista = [{"topic_id": t, "embedding": d["centroide"]} for t, d in {**activos, **cerrados}.items()]
        refs = helper.cargar_referencias_topics(get_db_connection, [x["topic_id"] for x in lista], lista)
        for t, d in {**activos, **cerrados}.items():
            d["refs"] = refs.get(t)
    return activos, cerrados


def leer_ultimo_tweet(ahora):
    """Tópicos ACTIVOS no especiales -> (primer tweet, último tweet <= ahora). MAX(Tweets.created) de
    TODOS sus miembros (no topics.last_seen). Con `ahora` en el pasado, primero > ahora = aún no existía."""
    especiales = _main().TOPICS_ESPECIALES
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    marcas = ",".join(["%s"] * len(especiales))
    cur.execute(f"""
        SELECT tp.topic_id, MIN(t.created) AS primero,
               MAX(CASE WHEN t.created <= %s THEN t.created END) AS ultimo
        FROM topics tp
        LEFT JOIN topic_tweets tt ON tt.topic_id = tp.topic_id
        LEFT JOIN Tweets t ON t.tweetid = tt.tweetid
        WHERE tp.active = 1 AND tp.topic_name NOT IN ({marcas})
        GROUP BY tp.topic_id
    """, (ahora, *especiales))
    filas = cur.fetchall()
    cur.close()
    conn.close()
    a_ts = lambda v: pd.Timestamp(v) if v is not None else None
    return {int(r["topic_id"]): (a_ts(r["primero"]), a_ts(r["ultimo"])) for r in filas}


def leer_reabribles(ahora):
    """Inactivos no especiales y fuera de TOPICS_NO_REABRIBLES cuyo último tweet (<= ahora) es de hace menos
    de DIAS_REAPERTURA. Centroide en memoria: media de sus tweets v2 (asignación principal), centrada,
    igual que en la simulación 2.2-2b (el guardado puede ser del espacio v1)."""
    especiales = _main().TOPICS_ESPECIALES
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    marcas = ",".join(["%s"] * len(especiales))
    cur.execute(f"""
        SELECT tp.topic_id, tp.topic_name, MAX(t.created) AS ultimo
        FROM topics tp
        JOIN topic_tweets tt ON tt.topic_id = tp.topic_id
        JOIN Tweets t ON t.tweetid = tt.tweetid
        WHERE tp.active = 0 AND tp.topic_name NOT IN ({marcas}) AND t.created <= %s
        GROUP BY tp.topic_id, tp.topic_name
        HAVING MAX(t.created) >= %s
    """, (*especiales, ahora, ahora - timedelta(days=DIAS_REAPERTURA)))
    topicos = {int(r["topic_id"]): r for r in cur.fetchall() if int(r["topic_id"]) not in TOPICS_NO_REABRIBLES}
    miembros = []
    if topicos:
        m = ",".join(["%s"] * len(topicos))
        cur.execute(f"""
            SELECT tt.topic_id, e.embedding_vector
            FROM topic_tweets tt
            JOIN Tweets t ON t.tweetid = tt.tweetid
            JOIN tweet_embeddings e ON e.tweetid = tt.tweetid AND e.model_name = %s
            WHERE tt.topic_id IN ({m}) AND t.created <= %s AND {helper.TOPIC_PRINCIPAL_SQL}
        """, (MODEL_NAME, *topicos, ahora))
        miembros = cur.fetchall()
    cur.close()
    conn.close()
    por_topico = {}
    for r in miembros:
        por_topico.setdefault(int(r["topic_id"]), []).append(json.loads(r["embedding_vector"]))
    cerrados = {}
    for t, vectores in por_topico.items():
        cerrados[t] = {"nombre": topicos[t]["topic_name"], "ultimo": pd.Timestamp(topicos[t]["ultimo"]),
                       "centroide": _centroide(np.asarray(helper.centrar(vectores))), "origen": "previo",
                       "refs": None, "ejemplos": []}
    return cerrados


# ---------------------------------------------------------------------------
# Grupos
# ---------------------------------------------------------------------------
def _centroide(X):
    c = X.mean(axis=0)
    return c / np.clip(np.linalg.norm(c), 1e-12, None)


def textos_unicos(X):
    """Cuántos tweets quedan si se descartan los casi duplicados (similitud >= 0.95), en orden."""
    elegidos = []
    for i in range(len(X)):
        if all(float(X[i] @ X[j]) < SIMILITUD_CASI_DUPLICADO for j in elegidos):
            elegidos.append(i)
    return len(elegidos)


def agrupar(df, umbral=UMBRAL_GRUPO, hermanos=True):
    """Grupos válidos de una ventana. Devuelve una lista de arrays de índices de `df`."""
    if len(df) < MIN_TWEETS_GRUPO:
        return []
    X = np.vstack(df["embedding"].to_list())
    etiquetas = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                        distance_threshold=1 - umbral).fit_predict(X)
    medios = df["medio"].map(lambda m: medio_canonico(m, hermanos)).to_numpy()
    grupos = []
    for e in np.unique(etiquetas):
        idx = np.where(etiquetas == e)[0]
        if len(idx) < MIN_TWEETS_GRUPO:
            continue
        sims = X[idx] @ _centroide(X[idx])
        idx = idx[sims >= umbral - MARGEN_PERIFERIA]          # quitar la periferia
        if (len(idx) >= MIN_TWEETS_GRUPO
                and len(set(medios[idx])) >= MIN_MEDIOS_GRUPO
                and textos_unicos(X[idx]) >= MIN_TEXTOS_UNICOS):
            grupos.append(idx)
    return grupos


def _por_centroide(c, candidatos, umbral):
    mejor_id, mejor = None, -1.0
    for t, d in candidatos.items():
        s = float(c @ d["centroide"])
        if s > mejor:
            mejor_id, mejor = t, s
    return (mejor_id, mejor) if mejor >= umbral else (None, mejor)


def _por_referencias(X, c, candidatos, cfg):
    """Los `candidatos` tópicos más cercanos por centroide (>= umbral_candidato); se elige el que
    helper.puntuar_candidatos acepte para >= fraccion_acepta de los tweets del grupo."""
    sims = sorted(((float(c @ d["centroide"]), t) for t, d in candidatos.items()), reverse=True)
    opciones = [(t, s) for s, t in sims[:cfg["candidatos"]] if s >= cfg["umbral_candidato"]]
    if not opciones:
        return None, sims[0][0] if sims else -1.0
    refs = {t: candidatos[t]["refs"] for t, _ in opciones if candidatos[t]["refs"] is not None}
    votos = {t: 0 for t, _ in opciones}
    for x in X:
        for a in helper.puntuar_candidatos(x, opciones, refs):
            votos[a["topic_id"]] += 1
    t, v = max(votos.items(), key=lambda kv: kv[1])
    s = dict(opciones)[t]
    return (t, s) if v >= cfg["fraccion_acepta"] * len(X) else (None, sims[0][0])


def decidir_destino(X, c, activos, cerrados, ahora, cfg):
    """("existente", id, sim) | ("reabrir", id, sim) | ("nuevo", None, sim con el activo más parecido)."""
    limite = ahora - timedelta(days=DIAS_REAPERTURA)
    recientes = {t: d for t, d in cerrados.items()
                 if t not in TOPICS_NO_REABRIBLES and d["ultimo"] is not None and d["ultimo"] >= limite}
    if cfg["modo"] == "centroide":
        t, s = _por_centroide(c, activos, cfg["umbral_asignar"])
        if t is not None:
            return "existente", t, s
        r, rs = _por_centroide(c, recientes, cfg["umbral_reabrir"])
        if r is not None:
            return "reabrir", r, rs
        return "nuevo", None, s
    t, s = _por_referencias(X, c, activos, cfg)
    if t is not None:
        return "existente", t, s
    r, rs = _por_referencias(X, c, recientes, cfg)
    if r is not None:
        return "reabrir", r, rs
    return "nuevo", None, s


def _sumar_referencias(d, X):
    """Agrega los tweets del grupo a las referencias del tópico (sin casi duplicados, hasta el máximo)."""
    refs = d["refs"]
    for x in X:
        if refs is not None and len(refs) >= helper.REFERENCIAS_POR_TOPIC:
            break
        if refs is None or len(refs) == 0:
            refs = x[None, :]
        elif float(np.max(refs @ x)) < helper.SIMILITUD_MAX_ENTRE_REFERENCIAS:
            refs = np.vstack([refs, x])
    d["refs"] = refs


def ventanas(inicio, fin):
    """Ventanas de 72 h que avanzan de a 24 h, de la más antigua a la más nueva."""
    s = pd.Timestamp(inicio).floor("D")
    while s <= fin:
        yield s, s + timedelta(hours=HORAS_VENTANA)
        s += timedelta(hours=HORAS_PASO)


def nombre_provisional(df, filas, X, c, largo=100):
    """Hasta el nombrado con LLM (2.4): texto limpio del tweet más cercano al centroide del grupo."""
    i = filas[int(np.argmax(X @ c))]
    texto = df["texto_preprocesado"].iloc[i] if "texto_preprocesado" in df else None
    texto = re.sub(r"\s+", " ", str(texto or df["text"].iloc[i] or "")).strip()
    return texto[:largo] or "NUEVO_CLUSTER"


def procesar_ventana(df, en_ventana, activos, cerrados, ahora, cfg=CONFIG_PRODUCCION,
                     umbral=UMBRAL_GRUPO, siguiente_nuevo=-1):
    """Agrupa df.iloc[en_ventana] y decide el destino de cada grupo válido, en orden. Modifica `activos` y
    `cerrados` en memoria: un tópico creado o reabierto puede recibir los grupos siguientes. Los tópicos
    nuevos llevan ids negativos (quien escribe en la base los traduce). Devuelve (grupos, siguiente_nuevo)."""
    grupos = []
    if len(en_ventana) < MIN_TWEETS_GRUPO:
        return grupos, siguiente_nuevo
    sub = df.iloc[en_ventana].reset_index(drop=True)
    for idx in agrupar(sub, umbral, cfg["hermanos"]):
        filas = en_ventana[idx]
        X = np.vstack(df["embedding"].iloc[filas].to_list())
        c = _centroide(X)
        destino, tid, sim = decidir_destino(X, c, activos, cerrados, ahora, cfg)
        ultimo = df["created"].iloc[filas].max()
        if destino == "existente":
            origen = activos[tid]["origen"]
        elif destino == "reabrir":
            activos[tid] = cerrados.pop(tid)
            activos[tid]["origen"] = origen = "reabierto"
        else:
            tid, siguiente_nuevo = siguiente_nuevo, siguiente_nuevo - 1
            activos[tid] = {"nombre": nombre_provisional(df, filas, X, c), "centroide": c, "ultimo": None,
                            "origen": "nuevo", "refs": None,
                            "ejemplos": [df["text"].iloc[f] for f in filas[np.argsort(-(X @ c))[:3]]]}
            origen = "nuevo"
        d = activos[tid]
        d["ultimo"] = max(x for x in (d.get("ultimo"), ultimo) if x is not None)
        if cfg["modo"] == "referencias":
            _sumar_referencias(d, X)
        grupos.append({"filas": filas, "destino": destino, "topic_id": tid, "origen_topico": origen,
                       "similitud": sim, "centroide": c,
                       "similitudes": X @ activos[tid]["centroide"]})   # de cada tweet con su tópico destino
    return grupos, siguiente_nuevo


def backfill(df, activos, cerrados, umbral=UMBRAL_GRUPO, cfg=None):
    """Recorre los tweets pendientes (con contenido) ventana por ventana. Todo en memoria:
    los tópicos creados o reabiertos pasan a `activos` para las ventanas siguientes."""
    cfg = cfg or CONFIG_SIN_AJUSTES
    copia = lambda d: {**d, "refs": None if d.get("refs") is None else d["refs"].copy()}
    activos = {t: copia(d) for t, d in activos.items()}
    cerrados = {t: copia(d) for t, d in cerrados.items()}
    usados = np.zeros(len(df), dtype=bool)
    grupos, n_ventanas, siguiente_nuevo = [], 0, -1
    for desde, hasta in ventanas(df["created"].min(), df["created"].max()):
        en_ventana = np.where((df["created"] >= desde) & (df["created"] < hasta) & ~usados)[0]
        n_ventanas += 1
        nuevos, siguiente_nuevo = procesar_ventana(df, en_ventana, activos, cerrados,
                                                   min(hasta, df["created"].max()), cfg, umbral, siguiente_nuevo)
        for g in nuevos:
            usados[g["filas"]] = True
            g["ventana"] = desde
        grupos.extend(nuevos)
    return grupos, activos, n_ventanas


def ciclo_de_vida(activos, ahora):
    """Tópicos (no especiales) cuyo tweet más reciente tiene más de 72 h."""
    limite = ahora - timedelta(hours=HORAS_VIDA)
    return [t for t, d in activos.items() if d["ultimo"] is None or d["ultimo"] < limite]
