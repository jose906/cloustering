"""Paso 2.2 parte 3b: cuántos tweets de los últimos 30 días tienen ya embedding v2 y cuántos faltan.
Solo lectura (SELECT).

    python pendientes_v2.py
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
from main import get_db_connection

MODEL_TAG = "gemini-embedding-001-v2"
TWEETS_CADA_2_MIN = 500      # estimación de clade.md


def main():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT COUNT(*) AS total,
               SUM(EXISTS (SELECT 1 FROM tweet_embeddings e
                           WHERE e.tweetid = t.tweetid AND e.model_name = %s)) AS con_v2
        FROM Tweets t
        WHERE t.created >= NOW() - INTERVAL 30 DAY
    """, (MODEL_TAG,))
    total, con_v2 = cur.fetchone()
    cur.close()
    conn.close()
    total, con_v2 = int(total or 0), int(con_v2 or 0)
    pendientes = total - con_v2
    print(f"Tweets de los últimos 30 días: {total}")
    print(f"Con embedding v2 ({MODEL_TAG}): {con_v2}")
    print(f"Pendientes: {pendientes}")
    if pendientes:
        print(f"Estimación: ~{pendientes / TWEETS_CADA_2_MIN * 2:.0f} minutos (a ~{TWEETS_CADA_2_MIN} tweets cada 2 min)")


if __name__ == "__main__":
    main()
