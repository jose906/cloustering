"""Calcula el vector medio de los embeddings del modelo nuevo (últimos 30 días)
y lo guarda en media_embeddings.json. Se ejecuta una sola vez."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
import json
from datetime import datetime

import numpy as np

from main import get_db_connection, MODEL_NAME

conn = get_db_connection()
cur = conn.cursor()
cur.execute("""
    SELECT e.embedding_vector
    FROM tweet_embeddings e
    JOIN Tweets t ON t.tweetid = e.tweetid
    WHERE e.model_name = %s
      AND t.created >= NOW() - INTERVAL 30 DAY
""", (MODEL_NAME,))

suma, n = None, 0
for (vector,) in cur.fetchall():
    x = np.asarray(json.loads(vector), dtype=np.float64)
    norma = np.linalg.norm(x)
    if not np.isfinite(norma) or norma == 0:
        continue
    x /= norma
    suma = x if suma is None else suma + x
    n += 1
cur.close()
conn.close()

media = suma / n
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # la lee helper.py desde la raíz
with open(os.path.join(RAIZ, "media_embeddings.json"), "w") as f:
    json.dump({"model_name": MODEL_NAME, "n": n,
               "fecha": datetime.now().isoformat(timespec="seconds"),
               "media": media.round(7).tolist()}, f)
print(f"Vector medio de {n} tweets | norma = {np.linalg.norm(media):.3f}")
print(f"Guardado en {os.path.join(RAIZ, 'media_embeddings.json')}")