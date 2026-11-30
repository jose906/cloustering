import html, re, os, json, time, unicodedata
import numpy as np
import mysql.connector
from google import genai
from google.genai.types import EmbedContentConfig

       # segundos máximos por llamada

# 1. Modelo de embeddings (Vertex AI, no se carga nada en memoria)
model_name = "gemini-embedding-001"          # modelo que se llama en la API
MODEL_TAG = "gemini-embedding-001-v2"        # lo que se guarda en tweet_embeddings.model_name (limpieza v2)
EMB_DIM = 768          # suficiente para clustering y liviano para guardar en JSON
LOTE = 250             # tweets por vuelta (antes 50)

client = genai.Client(
    vertexai=True,
    project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
    location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
)
EMB_CONFIG = EmbedContentConfig(task_type="CLUSTERING", output_dimensionality=EMB_DIM)

DB_CONFIG = {
    "user": os.environ.get("DB_USER"),
    "password": os.environ.get("DB_PASS"),
    "database": os.environ.get("DB_NAME"),
    "unix_socket": f"/cloudsql/{os.environ.get('INSTANCE_CONNECTION_NAME')}",
    "charset": "utf8mb4",
}


_RE_URL = re.compile(r"https?://\S+|www\.\S+|\bpic\.twitter\.com/\S+", re.I)
_RE_RT = re.compile(r"^\s*RT\s+@\w+\s*:\s*", re.I)
_RE_MENCIONES_BORDE = re.compile(
    r"^(?:\s*@\w+[\s,:]*)+|"
    r"(?:\s*(?:\||vía|via|por:?)\s*@\w+)+\s*$|"
    r"(?:\s+@\w+){2,}\s*$",
    re.I,
)
_RE_HASHTAGS_COLA = re.compile(r"(?:\s*#\w+)+\s*$")
_RE_CAMEL = re.compile(r"(?<=[a-záéíóúñ])(?=[A-ZÁÉÍÓÚÑ])")
_MULETILLAS_V2 = re.compile(
    r"\b(?:lee|lea|leer|mira|conoce|descubre|entérate|enterate|accede)\s+(?:más|mas|aquí|aqui|"   # + "lea"
    r"la nota|el video|el vídeo|los detalles)\b[^.\n]*|"
    r"\b(?:más|mas) (?:información|info|detalles)\b[^.\n]*|"
    r"\b(?:en vivo|envivo|último momento|ultimo momento|ahora|urgente|atención|atencion|"
    r"lo último|lo ultimo|exclusivo)\b\s*[:|\-–—]\s*|"
    r"\binf[oó]rmate en\b[^.\n]*|"                                   # nuevo: El Deber
    r"\blea la noticia completa(?: acá| aca| aquí| aqui)?\b[^.\n]*|"  # nuevo: La Razón
    r"\blea la\s*$",                                                  # nuevo: "Lea la" final cortado
    re.I,
)
_RE_URGENCIA = re.compile(
    r"#?\b(?:[uú]ltimo\s?momento|[uú]ltima\s?hora|en\s?vivo|breaking|flash|urgente)\b\s*[:|\-–—]?\s*",
    re.I,
)
_RE_SIMBOLOS = re.compile(r"[\u2190-\u21FF\u2500-\u27BF\u2B00-\u2BFF\U0001F000-\U0001FAFF\uFE0F\u200d]+")
_RE_FIRMA = re.compile(r"\s+[|•·]\s+[^|•·]{2,40}$")

# Solo etiquetas de medio o sección. Los lugares (santacruz, lapaz, bolivia, potosí...) son contenido.
_ETIQUETAS_MEDIO = (
    r"grupofides|anf|visi[oó]n360|sports360(?:bolivia)?|radiofides\w*|radioloyolafides\w*|loyolafides\w*|"
    r"nacional|internacional|mundo|pol[ií]tica|sociedad|econom[ií]a|seguridad|judicial|polic[ií]al|"
    r"ciudades|innovaci[oó]nyeducaci[oó]n|unifranz|endirecto|envivo|[uú]ltimo|lo[uú]ltimo\w*|"
    r"br[uú]juladigital|frasedestacada|tendencias?|eldeber|larazon\w*|unitel|ed24\w*|justicia"
)
_RE_BLOQUE_ETIQUETAS = re.compile(
    r"^\s*(?:"
    rf"#(?i:{_ETIQUETAS_MEDIO})(?![\wáéíóúñ])"   # etiqueta conocida, completa
    r"(?!\s+(?!l(?:\s|[A-ZÁÉÍÓÚÑ]))[a-záéíóúñ])"  # si sigue una minúscula (salvo el separador "l"), es parte de la frase
    r"\s*(?:[|•·:/\-–—]+|l(?=\s|[A-ZÁÉÍÓÚÑ]))?"   # separador opcional, incluido el "l" de Visión360
    r"\s*)+"
)
_RE_CORCHETE_INICIAL = re.compile(r"^\s*\[[^\]]{1,40}\]\s*")


def get_db_connection():
    return mysql.connector.connect(**DB_CONFIG)


# v2 (2.2-3b): NFKC, etiquetas de medio al inicio, [Etiqueta] inicial y más muletillas.
# Probada en probar_limpieza.py (pruebas + barrido de 30 días).
def limpiar_tweet(texto):
    texto = html.unescape(str(texto or ""))                                  # &amp; -> & (y el resto)
    texto = texto.replace("´", "'")                                        # acento suelto -> apóstrofo (NFKC lo partiría)
    texto = unicodedata.normalize("NFKC", texto)                             # 𝐋𝐚𝐫𝐚 -> Lara
    texto = _RE_RT.sub("", texto)
    texto = _RE_URL.sub(" ", texto)
    texto = _RE_SIMBOLOS.sub(" ", texto)
    texto = _RE_BLOQUE_ETIQUETAS.sub("", texto)                              # etiquetas de medio al inicio
    texto = _RE_CORCHETE_INICIAL.sub("", texto)                              # [Etiqueta] inicial
    texto = _RE_MENCIONES_BORDE.sub(" ", texto.strip())
    texto = _RE_HASHTAGS_COLA.sub(" ", texto)
    texto = _RE_FIRMA.sub("", texto)
    texto = _MULETILLAS_V2.sub(" ", texto)
    texto = _RE_URGENCIA.sub(" ", texto)
    texto = re.sub(r"[@#](\w+)", lambda m: _RE_CAMEL.sub(" ", m.group(1)), texto)   # igual que v1
    texto = re.sub(r"\s[-–—|]+\s", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip(" -–—|:·•")
    return texto


def data_to_insert(embeddings,texts,tweet_ids):
    data = []

    for tweetid, texto, embedding in zip(tweet_ids, texts, embeddings):
        data.append((
            tweetid,
            MODEL_TAG,
            len(embedding),
            json.dumps(embedding.tolist()),
            texto
        ))

    return data
    


def get_tweets():
    sql = """
        SELECT t.tweetid, t.text
        FROM Tweets t
        WHERE t.created >= NOW() - INTERVAL 30 DAY
          AND NOT EXISTS (
              SELECT 1 FROM tweet_embeddings e
              WHERE e.tweetid = t.tweetid
                AND e.model_name = %s
          )
        ORDER BY t.created DESC
        LIMIT %s
    """

    conn = get_db_connection()
    cur = None

    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, (MODEL_TAG, LOTE))

        tweets = cur.fetchall()

        return tweets

    finally:
        if cur is not None:
            cur.close()
        if conn.is_connected():
            conn.close()
def generar_embeddings(textos):
    vectores = []
    for i in range(0, len(textos), 50):
        trozo = textos[i:i + 50]
        try:
            r = client.models.embed_content(model=model_name, contents=trozo, config=EMB_CONFIG)
            vectores.extend(emb.values for emb in r.embeddings)
        except Exception as err:
            # algunas regiones solo aceptan un texto por solicitud
            print("Lote rechazado, envío uno por uno:", err)
            for t in trozo:
                r = client.models.embed_content(model=model_name, contents=[t], config=EMB_CONFIG)
                vectores.extend(emb.values for emb in r.embeddings)
    m = np.asarray(vectores, dtype=np.float32)
    # con menos de 3072 dimensiones Gemini NO devuelve vectores normalizados
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


def insert_embeddings():
    tweets = get_tweets()
    tweet_ids = []
    texts_texts = []
    if not tweets:
        print("No hay tweets sin embeddings")
        return 0
    else:
        print(f"Hay {len(tweets)} tweets sin embeddings")
        for tweet in tweets:
            tweet_ids.append(tweet["tweetid"])
            texts_texts.append(limpiar_tweet(tweet["text"]) or str(tweet["text"])[:280] or "(sin texto)")
            
            #embedding = model.encode(texto).tolist()
        
        embeddings = generar_embeddings(texts_texts)
        data = data_to_insert(embeddings, texts_texts, tweet_ids)
        query = """
        INSERT INTO tweet_embeddings (
            tweetid,
            model_name,
            embedding_dim,
            embedding_vector,
            texto_preprocesado
        )
        VALUES (%s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            embedding_vector = VALUES(embedding_vector),
            texto_preprocesado = VALUES(texto_preprocesado),
            embedding_dim = VALUES(embedding_dim),
            model_name = VALUES(model_name),
            created_at = CURRENT_TIMESTAMP
        """

        conn = get_db_connection()
        cur = None

        try:
            cur = conn.cursor()

            cur.executemany(query, data)
            conn.commit()

            print(
                f"Embeddings guardados/actualizados: "
                f"{len(data)}"
            )

        except Exception as e:
            conn.rollback()
            print("Error guardando embeddings:", e)
            raise

        finally:
            if cur is not None:
                cur.close()

            if conn.is_connected():
                conn.close()

        print(f"Embeddings procesados: {len(tweets)}")

        return len(tweets)
    