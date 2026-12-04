"""Netvora: clasifica los tweets sin tópico y detecta noticias nuevas (2.2 parte 4).

En cada ejecución (ventana: últimas HORAS_PROCESO horas):
  1. Especiales y __FORMATO__ (helper.detectar_topic_especial, incluye el minuto a minuto).
  2. clasificar_lote contra los tópicos activos (UMBRAL_CANDIDATO = 0.60 + referencias).
  3. Los que quedan sin asignar (con embedding v2 y contenido) se agrupan con nuevas_noticias.
     Cada grupo válido: activo con centroide >= 0.75 -> asignar; si no, inactivo reabrible >= 0.75 -> reabrir;
     si no, tópico nuevo.
  4. Ciclo de vida: se desactivan los tópicos no especiales cuyo MAX(Tweets.created) tiene más de 72 h.
  5. Se recalculan los centroides de los tópicos que recibieron tweets.

DRY_RUN=1 (por defecto): calcula todo y registra qué se insertaría/actualizaría/desactivaría, SIN escribir.
DRY_RUN=0: escribe en MySQL.
AHORA="2026-11-20 12:00" (opcional, solo para pruebas): simula la ejecución en ese momento (hora de Tweets.created).
"""
import json
import os
import sys
import threading
import time
from datetime import timedelta

import mysql.connector
from mysql.connector.pooling import MySQLConnectionPool
import pandas as pd
import numpy as np
import helper

# Al ejecutar `python main.py` el módulo se llama __main__; nuevas_noticias hace `import main` y debe
# recibir este mismo módulo, no una segunda copia.
sys.modules.setdefault("main", sys.modules[__name__])


MODEL_NAME = "gemini-embedding-001-v2"   # limpieza v2 (2.2-3b)
EMB_DIM = 768

DRY_RUN = os.getenv("DRY_RUN", "1").strip().lower() not in ("0", "false", "no")   # por defecto: simular
HORAS_PROCESO = 72               # ventana de cada ejecución (= ventana de grupos y ciclo de vida)
HORAS_UTC_TWEETS = -4            # Tweets.created está en hora de Bolivia (UTC-4); NOW() de la base es UTC

# Umbrales en el espacio CENTRADO
UMBRAL_CANDIDATO = 0.60          # validado en 2.2-1b: precisión 30/45 (67%), asigna 14%
CANDIDATOS_POR_TWEET = 5         # antes 2: el centroide falla ~13%, las referencias corrigen
MARGEN_REFERENCIAS = 0.05        # antes 0.03; empate si los dos mejores difieren menos que esto

MAX_TOPICS_PER_TWEET = max(1, int(os.getenv("MAX_TOPICS_PER_TWEET", "3")))
SECONDARY_TOPIC_THRESHOLD = float(os.getenv("SECONDARY_TOPIC_THRESHOLD", "0.70"))  # v2: > p90 ajeno 0.691

# Detección de noticias nuevas: ver nuevas_noticias.py (UMBRAL_GRUPO, UMBRAL_ASIGNAR_GRUPO,
# UMBRAL_REABRIR_GRUPO, DIAS_REAPERTURA, HORAS_VIDA, MEDIOS_HERMANOS, TOPICS_NO_REABRIBLES).
# 2.2-4: aquí estaban las constantes del camino UMAP+HDBSCAN, eliminado (MIN_TWEETS_CLUSTER = 38,
# MIN_TEXTOS_UNICOS_CLUSTER, SIMILITUD_MINIMA_MIEMBRO, VENTANAS_DIAS = (14, 30), UMBRAL_NUEVO_TOPIC,
# UMBRAL_NOVEDAD_CENTROIDE, UMBRAL_TWEET_CLUSTER, MARGEN_TOPIC, APOYO_MINIMO_FUSION,
# MAX_FRACCION_COINCIDENCIAS_EXISTENTES, UMBRAL). Versión anterior: git (commit 410d34a).

# Estabilidad de los centroides existentes (se revisa en el paso 2.3)
PESO_CENTROIDE_NUEVO = 0.20
SIMILITUD_MINIMA_ACTUALIZACION = 0.97
MIN_EMBEDDINGS_RECALCULO = 10

def _cargar_env(ruta=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Solo en local: carga .env sin pisar variables ya definidas. En la imagen no hay .env."""
    if not os.path.exists(ruta):
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(ruta, override=False)
    except ImportError:                      # cargador mínimo: CLAVE=valor por línea
        with open(ruta, encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if linea and not linea.startswith("#") and "=" in linea:
                    clave, valor = linea.split("=", 1)
                    os.environ.setdefault(clave.strip(), valor.strip().strip("'\""))


_cargar_env()


def _config_db():
    """DB_HOST (local, por IP) o, si no está, el socket de Cloud SQL (INSTANCE_CONNECTION_NAME)."""
    base = {"user": os.getenv("DB_USER"), "password": os.getenv("DB_PASS"), "database": os.getenv("DB_NAME"),
            "connection_timeout": 10, "charset": "utf8mb4"}
    if os.getenv("DB_HOST"):
        return {**base, "host": os.environ["DB_HOST"], "port": int(os.getenv("DB_PORT", "3306"))}
    return {**base, "unix_socket": f"/cloudsql/{os.getenv('INSTANCE_CONNECTION_NAME')}"}




DB_CONFIG = _config_db()



_POOL = None


TOPICS_ESPECIALES = [
    "__SOLO_LINK__",
    "__SALUDO__",
    "__PORTADA__",
    "__EPAPER__",
    "__PROMOCION__",
    "__PROGRAMACION__",
    "__RESUMEN__",
    "__FORMATO__",
]

def get_db_connection():
    """Conexión del pool; conn.close() la devuelve al pool. El pool se crea en el primer uso
    (MySQLConnectionPool abre las pool_size conexiones al crearse; las herramientas importan main)."""
    global _POOL
    if _POOL is None:
        _POOL = MySQLConnectionPool(
            pool_name="main",
            pool_size=20,
            pool_reset_session=True,
            **DB_CONFIG
        )
    return _POOL.get_connection()


def get_topic_embeddings():
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    placeholders = ",".join(["%s"] * len(TOPICS_ESPECIALES))

    query = f"""
        SELECT
            te.topic_id,
            te.embedding_vector,
            t.topic_name,
            t.active
        FROM topic_embeddings te
        JOIN topics t
            ON t.topic_id = te.topic_id
        WHERE t.topic_name NOT IN ({placeholders})
        AND t.active = 1
        ORDER BY te.topic_id
    """

    cursor.execute(query, TOPICS_ESPECIALES)
    results = cursor.fetchall()

    cursor.close()
    connection.close()

    topics = []
    ignorados = 0

    for row in results:
        embedding = json.loads(row["embedding_vector"])

        # Centroides del modelo viejo (384 dims) no son comparables
        if len(embedding) != EMB_DIM:
            ignorados += 1
            continue

        topics.append({
            "topic_id": row["topic_id"],
            "embedding": embedding,
            "topic_name": row["topic_name"],
            "active": row["active"],
        })

    if ignorados:
        print(f"Centroides ignorados por dimensión distinta: {ignorados}")

    return topics


def leer_ahora():
    """Momento de la ejecución en la hora de Tweets.created. La variable AHORA lo fija (solo pruebas)."""
    if os.getenv("AHORA"):
        return pd.Timestamp(os.getenv("AHORA")).to_pydatetime()
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT UTC_TIMESTAMP() + INTERVAL %s HOUR", (HORAS_UTC_TWEETS,))
    ahora = cursor.fetchone()[0]
    cursor.close()
    connection.close()
    return ahora


def get_tweet_embedding(dias=HORAS_PROCESO / 24, ahora=None):
    """Tweets sin tópico, con embedding v2, creados en [ahora - dias, ahora]. Vector CENTRADO."""
    ahora = ahora or leer_ahora()
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    query = """
        SELECT
            t.tweetid,
            t.text,
            t.created,
            t.TweetUser_idTweetUser AS medio,
            e.texto_preprocesado,
            e.embedding_vector
        FROM Tweets t
        JOIN tweet_embeddings e
            ON t.tweetid = e.tweetid
           AND e.model_name = %s
        LEFT JOIN topic_tweets tt
            ON t.tweetid = tt.tweetid
        WHERE tt.tweetid IS NULL
          AND t.created >= %s
          AND t.created <= %s
        ORDER BY t.created, t.tweetid
    """

    cursor.execute(query, (MODEL_NAME, ahora - timedelta(hours=dias * 24), ahora))
    results = cursor.fetchall()

    cursor.close()
    connection.close()

    tweets = []

    for row in results:
        tweets.append({
            "tweetid": row["tweetid"],
            "text": row["text"],
            "created": row["created"],
            "medio": row["medio"],
            "texto_preprocesado": row["texto_preprocesado"],
            "embedding": helper.centrar(json.loads(row["embedding_vector"])).tolist()
        })

    return tweets

def get_especial_topics():

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    placeholders = ",".join(["%s"] * len(TOPICS_ESPECIALES))

    query = f"""
        SELECT topic_id, topic_name
        FROM topics
        WHERE topic_name IN ({placeholders})
    """

    cursor.execute(query, TOPICS_ESPECIALES)
    results = cursor.fetchall()

    cursor.close()
    connection.close()

    topicos = {}

    for row in results:
        topicos[row["topic_name"]] = row["topic_id"]

    return topicos


def guardar_asignaciones(cursor, asignaciones):
    filas = [
        (int(fila.topic_id), int(fila.tweetid), float(fila.similarity))
        for fila in asignaciones.itertuples(index=False)
    ]
    return helper.guardar_relaciones_nuevas(cursor, filas)


def insert_tweets_topic(df):
    if df.empty:
        return set()

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)
    try:
        nuevas = guardar_asignaciones(cursor, df)
        connection.commit()
        return helper.topics_principales(nuevas)
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


def recalcular_centroide_topic(topic_id, simular=False):

    topic_id = int(topic_id)

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:

        # 1. Obtener centroide actual
        query_centroide = """
            SELECT embedding_vector
            FROM topic_embeddings
            WHERE topic_id = %s
        """
        if not simular:
            query_centroide += " FOR UPDATE"
        cursor.execute(query_centroide, (topic_id,))

        actual = cursor.fetchone()

        if not actual:
            print(f"Topic {topic_id}: sin centroide")
            return False

        centroide_anterior = np.asarray(
            json.loads(actual["embedding_vector"]),
            dtype=np.float64
        )

        # Centroide del modelo viejo: se reemplaza sin mezclar
        centroide_viejo = centroide_anterior.shape[0] != EMB_DIM

        if not centroide_viejo:
            norma_anterior = np.linalg.norm(centroide_anterior)

            if (
                not np.isfinite(centroide_anterior).all()
                or norma_anterior <= 0
            ):
                return False

            centroide_anterior /= norma_anterior

        # 2. Obtener los embeddings existentes (solo modelo nuevo)
        cursor.execute(
            f"""
            SELECT
                tt.tweetid,
                t.text,
                e.embedding_vector
            FROM topic_tweets tt
            JOIN Tweets t
                ON t.tweetid = tt.tweetid
            JOIN tweet_embeddings e
                ON e.tweetid = tt.tweetid
               AND e.model_name = %s
            WHERE tt.topic_id = %s
              AND {helper.TOPIC_PRINCIPAL_SQL}
            """,
            (MODEL_NAME, topic_id)
        )

        resultados = cursor.fetchall()

        if not resultados:
            return False

        df = pd.DataFrame([
            {
                "tweetid": row["tweetid"],
                "text": row["text"],
                "embedding": helper.centrar(json.loads(row["embedding_vector"])).tolist()
            }
            for row in resultados
        ])

        # 3. Calcular centroide robusto
        nuevo, utilizados, mediana = calcular_centroide_robusto(df)

        if nuevo is None or utilizados < MIN_EMBEDDINGS_RECALCULO:
            print(f"Topic {topic_id}: embeddings insuficientes")
            return False

        centroide_nuevo = np.asarray(nuevo, dtype=np.float64)

        if centroide_nuevo.shape[0] != EMB_DIM:
            print(f"Topic {topic_id}: dimensión inesperada {centroide_nuevo.shape}")
            return False

        print(f"\nTOPIC {topic_id}")
        print(f"Tweets: {len(df)}")
        print(f"Embeddings únicos: {utilizados}")
        print(f"Similitud mediana: {mediana:.4f}")

        if centroide_viejo:
            # Migración: el centroide viejo no se puede combinar con el nuevo
            print(f"Topic {topic_id}: centroide migrado al modelo nuevo")
            centroide_final = centroide_nuevo

        else:
            # 4. Medir cuánto cambió el centroide
            similitud = float(centroide_anterior @ centroide_nuevo)
            print(f"Similitud antiguo/nuevo: {similitud:.4f}")

            # 5. Evitar cambios demasiado grandes
            if similitud < SIMILITUD_MINIMA_ACTUALIZACION:
                print(
                    f"Topic {topic_id}: actualización bloqueada "
                    "por cambio excesivo"
                )
                return False

            # 6. Combinar centroide anterior y nuevo
            centroide_final = (
                (1 - PESO_CENTROIDE_NUEVO) * centroide_anterior
                + PESO_CENTROIDE_NUEVO * centroide_nuevo
            )

        norma = np.linalg.norm(centroide_final)

        if norma <= 0:
            return False

        centroide_final = centroide_final / norma

        if simular:
            print("SIMULACIÓN: centroide no guardado")
            return True

        # 7. Guardar en la misma tabla
        cursor.execute(
            """
            UPDATE topic_embeddings
            SET embedding_vector = %s,
                updated_at = NOW()
            WHERE topic_id = %s
            """,
            (json.dumps(centroide_final.tolist()), topic_id)
        )

        connection.commit()

        print(f"Topic {topic_id}: centroide actualizado")

        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()
        
        
        
def recalcular_total_tweets_topic(topic_id):
    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        query = """
            UPDATE topics
            SET total_tweets = (
                SELECT COUNT(DISTINCT tweetid)
                FROM topic_tweets
                WHERE topic_tweets.topic_id = topics.topic_id
            )
            WHERE topic_id = %s
        """

        cursor.execute(query, (topic_id,))
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()
        
def normalizar_vectores(vectores):
    matriz = np.asarray(vectores, dtype=np.float32)
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    return np.divide(matriz, normas, out=np.zeros_like(matriz), where=normas > 0)


def clasificar_lote(tweets, topics, topicos_especiales):

    asignados = []
    pendientes = []
    ids_asignados = set()

    for tweet in tweets:

        especial = helper.detectar_topic_especial(
            tweet["text"]
        )

        topic_id = topicos_especiales.get(especial)

        if topic_id is not None:

            if tweet["tweetid"] in ids_asignados:
                continue
            asignados.append({
                "tweetid": tweet["tweetid"],
                "topic_id": int(topic_id),
                "similarity": 1.0
            })
            ids_asignados.add(tweet["tweetid"])

        else:
            pendientes.append(tweet)

    if not topics or not pendientes:
        return (
            pd.DataFrame(
                asignados,
                columns=["tweetid", "topic_id", "similarity"]
            ),
            pd.DataFrame(pendientes)
        )

    eventos = helper.eventos_de_topics(topics) if MAX_TOPICS_PER_TWEET > 1 else {}
    candidatos = obtener_candidatos_topics(
        [t["embedding"] for t in pendientes],
        topics,
        eventos,
    )

    ids_topics = {
        topic_id
        for opciones in candidatos
        for topic_id, _ in opciones
    }

    referencias = get_referencias_topics(
        ids_topics,
        topics
    )

    no_asignados = []

    for tweet, opciones in zip(pendientes, candidatos):
        tweetid = tweet["tweetid"]
        if tweetid in ids_asignados:
            continue
        ids_principales = {
            topic_id for topic_id, score in opciones[:CANDIDATOS_POR_TWEET]
            if score >= UMBRAL_CANDIDATO
        }
        aprobados = puntuar_candidatos(tweet["embedding"], opciones, referencias)
        principales = [opcion for opcion in aprobados if opcion["topic_id"] in ids_principales]
        if not principales:
            no_asignados.append(tweet)
            continue

        principal = principales[0]
        competidor = principales[1]["topic_id"] if hay_empate(principales) else None
        opciones_secundarias = [
            (opcion["topic_id"], opcion["similarity"])
            for opcion in aprobados
            if opcion["topic_id"] != principal["topic_id"] and opcion["topic_id"] in eventos
            and opcion["similarity"] >= SECONDARY_TOPIC_THRESHOLD
        ]
        if competidor is not None:
            opciones_secundarias.sort(key=lambda opcion: opcion[0] != competidor)
        secundarios = helper.elegir_topics_secundarios(
            tweet["text"],
            principal["topic_id"],
            opciones_secundarias,
            eventos,
            MAX_TOPICS_PER_TWEET - 1,
        )
        if competidor is not None and competidor not in {
            topic_id for topic_id, _ in secundarios
        }:
            no_asignados.append(tweet)
            continue

        asignados.extend(
            {"tweetid": tweetid, "topic_id": topic_id, "similarity": similarity}
            for topic_id, similarity in [
                (principal["topic_id"], principal["similarity"]), *secundarios
            ]
        )
        ids_asignados.add(tweetid)

    no_asignados = [tweet for tweet in no_asignados if tweet["tweetid"] not in ids_asignados]

    print(
        f"Clasificación precisa: "
        f"{len(ids_asignados)} asignados | "
        f"{len(no_asignados)} pendientes"
    )

    return (
        pd.DataFrame(
            asignados,
            columns=["tweetid", "topic_id", "similarity"]
        ),
        pd.DataFrame(no_asignados)
    )


def calcular_centroide_robusto(grupo):

    grupo = grupo.drop_duplicates(
        subset="tweetid"
    ).copy()

    # Evitar que textos repetidos dominen el centroide.
    textos = (
        grupo["text"]
        .fillna("")
        .astype(str)
        .str.casefold()
        .str.replace(r"https?://\S+", "", regex=True)
        .str.replace(r"^rt\s+@\w+:\s*", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    grupo["_texto_normalizado"] = textos

    grupo = grupo[
        grupo["_texto_normalizado"] != ""
    ].drop_duplicates(
        subset="_texto_normalizado"
    )

    matriz = np.asarray(
        grupo["embedding"].tolist(),
        dtype=np.float64
    )

    if matriz.size == 0:
        return None, 0, 0.0

    # Descartar vectores inválidos.
    normas = np.linalg.norm(matriz, axis=1)

    validos = (
        np.isfinite(matriz).all(axis=1)
        & np.isfinite(normas)
        & (normas > 0)
    )

    matriz = matriz[validos]
    normas = normas[validos]

    if len(matriz) == 0:
        return None, 0, 0.0

    matriz = matriz / normas[:, None]

    # Centroide inicial utilizando toda la muestra.
    centroide = matriz.mean(axis=0)

    norma = np.linalg.norm(centroide)

    if norma < 1e-12:
        return None, 0, 0.0

    centroide /= norma

    # Refinamiento iterativo.
    for _ in range(3):

        similitudes = matriz @ centroide

        p20, p80 = np.percentile(
            similitudes, [20, 80]
        )

        if p80 - p20 < 1e-8:
            pesos = np.ones(len(matriz))
        else:
            pesos = np.clip(
                (similitudes - p20) / (p80 - p20),
                0.25,
                1.0
            )

        # Los tweets periféricos siguen contribuyendo,
        # pero con menor influencia.
        nuevo_centroide = np.average(
            matriz,
            axis=0,
            weights=pesos
        )

        norma = np.linalg.norm(nuevo_centroide)

        if norma < 1e-12:
            break

        centroide = nuevo_centroide / norma

    similitudes_finales = matriz @ centroide

    return (
        centroide.astype(np.float32).tolist(),
        len(matriz),
        float(np.median(similitudes_finales))
    )


REFERENCIAS_TTL = 0          # segundos; 0 = sin caché (Job). El servicio Flask lo sube (ruta /clasificar).
_CACHE_REFERENCIAS = {}      # topic_id -> (expira, referencias)
_LOCK_REFERENCIAS = threading.Lock()


def get_referencias_topics(topic_ids, topics_existentes):
    """Referencias de los tópicos pedidos. Con REFERENCIAS_TTL > 0 se cachean por tópico en memoria.
    Solo se devuelven tópicos presentes en `topics_existentes` (activos), y los que ya no lo están se
    borran del caché: nunca se usan referencias de un tópico desactivado."""
    if REFERENCIAS_TTL <= 0:
        return helper.cargar_referencias_topics(get_db_connection, topic_ids, topics_existentes)
    activos = {int(t["topic_id"]) for t in topics_existentes}
    ids = {int(t) for t in topic_ids} & activos
    with _LOCK_REFERENCIAS:
        ahora = time.time()
        for t in [t for t in _CACHE_REFERENCIAS if t not in activos]:
            del _CACHE_REFERENCIAS[t]
        faltan = sorted(t for t in ids if t not in _CACHE_REFERENCIAS or _CACHE_REFERENCIAS[t][0] < ahora)
        if faltan:
            nuevas = helper.cargar_referencias_topics(get_db_connection, faltan, topics_existentes)
            for t in faltan:
                _CACHE_REFERENCIAS[t] = (ahora + REFERENCIAS_TTL, nuevas.get(t))
        return {t: _CACHE_REFERENCIAS[t][1] for t in ids if _CACHE_REFERENCIAS[t][1] is not None}


def obtener_candidatos_topics(embeddings, topics, eventos=()):

    if not topics or not embeddings:
        return [[] for _ in embeddings]

    ids = [int(t["topic_id"]) for t in topics]

    matriz_topics = normalizar_vectores(
        [t["embedding"] for t in topics]
    )

    resultados = []

    for inicio in range(0, len(embeddings), 500):

        lote = normalizar_vectores(
            embeddings[inicio:inicio + 500]
        )

        similitudes = lote @ matriz_topics.T

        for fila in similitudes:

            indices = np.argsort(fila)[::-1]

            candidatos = [
                (ids[i], float(fila[i]))
                for i in indices[:CANDIDATOS_POR_TWEET]
                if fila[i] >= UMBRAL_CANDIDATO
            ]
            if eventos:
                for i in indices[CANDIDATOS_POR_TWEET:]:
                    if fila[i] < SECONDARY_TOPIC_THRESHOLD:
                        break
                    if ids[i] in eventos:
                        candidatos.append((ids[i], float(fila[i])))

            resultados.append(candidatos)

    return resultados


def puntuar_candidatos(embedding, candidatos, referencias):
    vector = normalizar_vectores([embedding])[0]
    return helper.puntuar_candidatos(vector, candidatos, referencias)


def hay_empate(aprobados):
    return (
        len(aprobados) > 1
        and aprobados[0]["score_referencias"] - aprobados[1]["score_referencias"] < MARGEN_REFERENCIAS
    )


# 2.2-4: aquí estaba el camino UMAP+HDBSCAN (detectar_nuevos_clusters, filtrar_clusters_por_calidad,
# calcular_centroides_nuevos, comparar_centroides_con_topics, preparar_clusters_similares,
# diagnosticar_fusiones, crear_todos_los_topics_nuevos, evaluar_novedad_cluster, mostrar_muestras,
# mejores_topics, seleccionar_topic_preciso y classify_tweets). Lo reemplaza nuevas_noticias.procesar_ventana.


# ---------------------------------------------------------------------------
# Escritura (solo con DRY_RUN=0)
# ---------------------------------------------------------------------------
def crear_topic_nuevo(nombre, centroide, asignaciones):
    """Crea el tópico (nombre provisional hasta el 2.4), su centroide y sus asignaciones en una transacción."""

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            INSERT INTO topics (topic_name, topic_keywords, first_seen, last_seen, total_tweets, active, created_at)
            VALUES (%s, NULL, NOW(), NOW(), 0, 1, NOW())
            """,
            (nombre,)
        )
        nuevo_topic_id = cursor.lastrowid

        cursor.execute(
            "INSERT INTO topic_embeddings (topic_id, embedding_vector, updated_at) VALUES (%s, %s, NOW())",
            (nuevo_topic_id, json.dumps(np.asarray(centroide, dtype=float).tolist()))
        )

        nuevas = guardar_asignaciones(cursor, asignaciones.assign(topic_id=nuevo_topic_id))
        if len(nuevas) != asignaciones["tweetid"].nunique():
            # El centroide de un grupo solo es válido para la muestra que lo formó.
            connection.rollback()
            print(f"Tópico NO creado (tweets ya asignados): {nombre}")
            return None
        connection.commit()

        print(f"Tópico creado: {nuevo_topic_id} | {nombre}")
        return nuevo_topic_id

    except Exception as error:
        connection.rollback()
        print("Error creando el tópico:", error)
        return None

    finally:
        cursor.close()
        connection.close()


def reabrir_topic(topic_id, centroide, asignaciones):
    """Reactiva un tópico, guarda su centroide v2 (calculado en memoria) y le asigna los tweets del grupo."""
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)
    try:
        cursor.execute("UPDATE topics SET active = 1 WHERE topic_id = %s AND active = 0", (int(topic_id),))
        if cursor.rowcount != 1:
            connection.rollback()
            print(f"Tópico {topic_id}: no se reabrió (ya estaba activo o no existe)")
            return False
        cursor.execute(
            """
            INSERT INTO topic_embeddings (topic_id, embedding_vector, updated_at) VALUES (%s, %s, NOW())
            ON DUPLICATE KEY UPDATE embedding_vector = VALUES(embedding_vector), updated_at = NOW()
            """,
            (int(topic_id), json.dumps(np.asarray(centroide, dtype=float).tolist()))
        )
        guardar_asignaciones(cursor, asignaciones.assign(topic_id=int(topic_id)))
        connection.commit()
        print(f"Tópico reabierto: {topic_id}")
        return True
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


def desactivar_topics(topic_ids):
    """Ciclo de vida: active = 0 (nunca a los especiales)."""
    ids = sorted({int(t) for t in topic_ids})
    if not ids:
        return 0
    connection = get_db_connection()
    cursor = connection.cursor()
    try:
        marcas = ",".join(["%s"] * len(ids))
        especiales = ",".join(["%s"] * len(TOPICS_ESPECIALES))
        cursor.execute(
            f"UPDATE topics SET active = 0 WHERE topic_id IN ({marcas}) AND active = 1 "
            f"AND topic_name NOT IN ({especiales})",
            (*ids, *TOPICS_ESPECIALES)
        )
        n = cursor.rowcount
        connection.commit()
        return n
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()


# ---------------------------------------------------------------------------
# Flujo principal
# ---------------------------------------------------------------------------
def _log(dry_run, texto):
    print(("[DRY_RUN] " if dry_run else "") + texto)


def clasificar_pendientes(horas=HORAS_PROCESO, dry_run=DRY_RUN, ahora=None, topics=None, lote=None,
                          tiempo_max=None):
    """Especiales, __FORMATO__ y clasificar_lote sobre los tweets sin tópico (embedding v2) de las últimas
    `horas`. NO agrupa, no crea, no reabre, no desactiva ni recalcula centroides (eso es del Job).
    `lote` y `tiempo_max` (segundos) limitan cada llamada: los tweets que no se alcanzan quedan para la
    siguiente. Con dry_run solo registra lo que insertaría."""
    inicio = time.time()
    ahora = ahora or leer_ahora()
    tweets = get_tweet_embedding(horas / 24, ahora)
    especiales = get_especial_topics()
    ids_especiales = set(especiales.values())
    id_formato = especiales.get("__FORMATO__")
    topics = get_topic_embeddings() if topics is None else topics
    nombres = {int(t["topic_id"]): t["topic_name"] for t in topics}
    nombres.update({v: k for k, v in especiales.items()})

    lote = lote or max(len(tweets), 1)
    partes_a, partes_p, procesados, recibieron = [], [], [], set()
    for i in range(0, len(tweets), lote):
        if tiempo_max is not None and i > 0 and time.time() - inicio >= tiempo_max:
            break
        parte = tweets[i:i + lote]
        asignados, pendientes = clasificar_lote(parte, topics, especiales)
        if dry_run:
            for topic_id, n in asignados.groupby("topic_id")["tweetid"].nunique().sort_values(ascending=False).items():
                _log(True, f"INSERT topic_tweets: {n} tweets -> tópico {topic_id} «{str(nombres.get(topic_id, '?'))[:60]}»")
            recibieron |= set(asignados.drop_duplicates("tweetid")["topic_id"].astype(int)) - ids_especiales
        elif not asignados.empty:
            recibieron |= insert_tweets_topic(asignados) - ids_especiales
        partes_a.append(asignados)
        partes_p.append(pendientes)
        procesados.extend(parte)

    asignados = (pd.concat(partes_a, ignore_index=True) if partes_a
                 else pd.DataFrame(columns=["tweetid", "topic_id", "similarity"]))
    pendientes = pd.concat(partes_p, ignore_index=True) if partes_p else pd.DataFrame()
    principales = asignados.drop_duplicates("tweetid")      # la primera fila de cada tweet es la principal
    formato = int((principales["topic_id"] == id_formato).sum())
    especiales_n = int(principales["topic_id"].isin(ids_especiales).sum()) - formato
    return {
        "tweets": procesados, "especiales_ids": especiales, "topics": topics, "nombres": nombres,
        "asignados": asignados, "pendientes": pendientes, "recibieron": recibieron,
        "conteos": {"leidos": len(procesados), "sin_procesar": len(tweets) - len(procesados),
                    "especiales": especiales_n, "formato": formato,
                    "asignados": len(principales) - especiales_n - formato, "pendientes": len(pendientes),
                    "segundos": round(time.time() - inicio, 1)},
    }


def ejecutar_procesamiento(dry_run=DRY_RUN, ahora=None):
    import nuevas_noticias as nn

    inicio = time.time()
    ahora = ahora or leer_ahora()
    ahora_ts = pd.Timestamp(ahora)
    resumen = {"tweets": 0, "especiales": 0, "formato": 0, "clasificados": 0, "pendientes": 0,
               "con_contenido": 0, "grupos": 0, "tweets_en_grupos": 0, "asignados": 0, "reabiertos": 0,
               "nuevos": 0, "desactivados": 0, "centroides": 0}

    print("=" * 70)
    print("NETVORA - PROCESAMIENTO DE TOPICOS")
    print("=" * 70)
    print("MODO:", "DRY_RUN (no escribe en MySQL)" if dry_run else "PRODUCCION")
    print(f"Ahora: {ahora_ts:%Y-%m-%d %H:%M} (hora de Tweets.created) | ventana: {HORAS_PROCESO} h")

    # ==========================================
    # 1. DATOS
    # ==========================================
    marca = lambda etapa: print(f"[{time.time() - inicio:6.1f} s] {etapa}")
    estado = nn.leer_ultimo_tweet(ahora)                      # activos: (primer tweet, último <= ahora)
    marca("último tweet de los tópicos activos leído")
    futuros = {t for t, (primero, _) in estado.items() if primero is not None and primero > ahora_ts}
    topics = [t for t in get_topic_embeddings() if int(t["topic_id"]) not in futuros]

    # ==========================================
    # 2. ESPECIALES, FORMATO Y CLASIFICACION (lo mismo que la ruta /clasificar del servicio)
    # ==========================================
    c = clasificar_pendientes(HORAS_PROCESO, dry_run, ahora, topics=topics)
    marca("tweets leídos y clasificados")
    tweets, asignados, pendientes = c["tweets"], c["asignados"], c["pendientes"]
    especiales, nombres, recibieron = c["especiales_ids"], c["nombres"], c["recibieron"]
    ids_especiales = set(especiales.values())
    resumen["tweets"] = len(tweets)
    resumen["formato"], resumen["especiales"] = c["conteos"]["formato"], c["conteos"]["especiales"]
    resumen["clasificados"] = c["conteos"]["asignados"]
    print(f"Tweets sin tópico en la ventana: {len(tweets)} | tópicos activos: {len(topics)}"
          + (f" (ignorados {len(futuros)} creados después de AHORA)" if futuros else ""))

    creado = {t["tweetid"]: pd.Timestamp(t["created"]) for t in tweets}
    ultimo_en_corrida = {}                                                   # topic_id -> último tweet asignado
    for fila in asignados.itertuples(index=False):
        t, c_ = int(fila.topic_id), creado[fila.tweetid]
        ultimo_en_corrida[t] = max(ultimo_en_corrida.get(t, c_), c_)

    # ==========================================
    # 3. GRUPOS DE NOTICIAS NUEVAS
    # ==========================================
    df = pendientes.copy()
    resumen["pendientes"] = len(df)
    if not df.empty:
        df["created"] = pd.to_datetime(df["created"])
        df = nn.con_contenido(df)
    resumen["con_contenido"] = len(df)

    activos = {
        int(t["topic_id"]): {
            "nombre": t["topic_name"],
            "centroide": normalizar_vectores([t["embedding"]])[0].astype(np.float64),
            "ultimo": estado.get(int(t["topic_id"]), (None, None))[1],
            "origen": "previo", "refs": None, "ejemplos": [],
        }
        for t in topics
    }
    cerrados = nn.leer_reabribles(ahora)
    marca("inactivos reabribles leídos")
    grupos = []
    if len(df):
        grupos, _ = nn.procesar_ventana(df, np.arange(len(df)), activos, cerrados, ahora_ts, nn.CONFIG_PRODUCCION)
    marca("grupos")
    resumen["grupos"] = len(grupos)
    resumen["tweets_en_grupos"] = sum(len(g["filas"]) for g in grupos)
    print(f"\nGRUPOS: {len(grupos)} válidos con {resumen['tweets_en_grupos']} tweets "
          f"(de {len(df)} pendientes con contenido) | inactivos reabribles: {len(cerrados)}")

    # ==========================================
    # 4. ASIGNAR / REABRIR / CREAR
    # ==========================================
    ids_reales = {}          # id negativo (nuevo en esta corrida) -> topic_id real
    for k, g in enumerate(grupos, 1):
        filas = df.iloc[g["filas"]]
        asign = pd.DataFrame({"tweetid": filas["tweetid"].to_numpy(), "similarity": g["similitudes"]})
        medios = filas["medio"].map(nn.medio_canonico).nunique()
        tid = ids_reales.get(g["topic_id"], g["topic_id"])
        nombre = activos[g["topic_id"]]["nombre"]
        cab = f"grupo {k}: {len(filas)} tweets, {medios} medios, sim {g['similitud']:.2f}"
        t_max = filas["created"].max()

        if g["destino"] == "existente":
            resumen["asignados"] += 1
            _log(dry_run, f"{cab} -> INSERT topic_tweets en tópico {tid} «{str(nombre)[:60]}»")
            if not dry_run and tid > 0:
                insert_tweets_topic(asign.assign(topic_id=tid))
            if tid > 0:
                recibieron.add(tid)
        elif g["destino"] == "reabrir":
            resumen["reabiertos"] += 1
            _log(dry_run, f"{cab} -> UPDATE topics SET active = 1 (reabrir {tid} «{str(nombre)[:60]}») "
                          f"+ centroide + INSERT topic_tweets")
            if not dry_run:
                reabrir_topic(tid, activos[tid]["centroide"], asign)
            recibieron.add(tid)
        else:
            resumen["nuevos"] += 1
            _log(dry_run, f"{cab} -> INSERT topics «{nombre}» + topic_embeddings + {len(filas)} topic_tweets")
            if not dry_run:
                real = crear_topic_nuevo(nombre, g["centroide"], asign)
                if real is not None:
                    ids_reales[g["topic_id"]] = real
            for r in filas.iloc[np.argsort(-g["similitudes"])[:3]].itertuples():
                print(f"      · m{r.medio} | {' '.join(str(r.text).split())[:110]}")
        if tid > 0:
            ultimo_en_corrida[tid] = max(ultimo_en_corrida.get(tid, t_max), t_max)

    # ==========================================
    # 5. CICLO DE VIDA
    # ==========================================
    limite = ahora_ts - timedelta(hours=nn.HORAS_VIDA)
    apagar = []
    for topic_id, (primero, ultimo) in estado.items():
        if topic_id in futuros:
            continue
        ultimo = max([x for x in (ultimo, ultimo_en_corrida.get(topic_id)) if x is not None], default=None)
        if ultimo is None or ultimo < limite:
            apagar.append((topic_id, ultimo))
    resumen["desactivados"] = len(apagar)
    print(f"\nCICLO DE VIDA: {len(apagar)} de {len(estado) - len(futuros)} tópicos activos sin tweets desde "
          f"{limite:%Y-%m-%d %H:%M}")
    for topic_id, ultimo in sorted(apagar, key=lambda x: (x[1] is not None, x[1])):
        _log(dry_run, f"UPDATE topics SET active = 0: {topic_id} «{str(nombres.get(topic_id, '?'))[:60]}» "
                      f"(último tweet {'—' if ultimo is None else f'{ultimo:%Y-%m-%d %H:%M}'})")
    if not dry_run:
        desactivar_topics([t for t, _ in apagar])

    # ==========================================
    # 6. CENTROIDES
    # ==========================================
    recalcular = sorted(t for t in recibieron - {t for t, _ in apagar} - ids_especiales if t > 0)
    resumen["centroides"] = len(recalcular)
    if dry_run:
        _log(True, f"Se recalcularían los centroides de {len(recalcular)} tópicos: {recalcular}")
    else:
        for topic_id in recalcular:
            recalcular_centroide_topic(topic_id)

    # ==========================================
    # 7. RESUMEN
    # ==========================================
    resumen["segundos"] = round(time.time() - inicio, 1)
    print("\n" + "=" * 70)
    print("RESUMEN" + (" (DRY_RUN: no se modificó MySQL)" if dry_run else ""))
    print("=" * 70)
    print(f"Tweets en la ventana: {resumen['tweets']} | especiales: {resumen['especiales']} | "
          f"formato: {resumen['formato']} | clasificados: {resumen['clasificados']} | "
          f"pendientes: {resumen['pendientes']} (con contenido: {resumen['con_contenido']})")
    print(f"Grupos: {resumen['grupos']} ({resumen['tweets_en_grupos']} tweets) | asignados: {resumen['asignados']} | "
          f"reabiertos: {resumen['reabiertos']} | nuevos: {resumen['nuevos']} | "
          f"desactivados: {resumen['desactivados']} | centroides: {resumen['centroides']} | "
          f"tiempo total: {resumen['segundos']} s")
    return resumen


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Ejecuta main.py sin argumentos (usa las variables DRY_RUN y AHORA).")
    ejecutar_procesamiento()
