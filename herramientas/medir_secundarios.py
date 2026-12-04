"""Solo lectura: asignaciones secundarias con los nombres actuales y con los títulos de un CSV de simulación.
Desde datos/: python ../herramientas/medir_secundarios.py nombres_simulacion_2.csv"""
import csv
import json
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mysql.connector
import helper
import main


def conectar():
    c = mysql.connector.connect(**{**main.DB_CONFIG, "database": os.getenv("DB_NAME")}, connection_timeout=10)
    c.cursor().execute("SET SESSION TRANSACTION READ ONLY")
    return c


main.get_db_connection = conectar
main.REFERENCIAS_TTL = 7200
titulos = {int(f[0]): f[2] for f in csv.reader(open(sys.argv[1], encoding="utf-8"))}
viejos = main.get_topic_embeddings()
nuevos = [{**t, "topic_name": titulos.get(int(t["topic_id"]), t["topic_name"])} for t in viejos]
print("tópicos activos:", len(viejos), "| con título nuevo:", sum(int(t["topic_id"]) in titulos for t in viejos))
ahora = main.leer_ahora()
conn = conectar()
cur = conn.cursor(dictionary=True)
cur.execute("""SELECT t.tweetid, t.text, e.embedding_vector FROM Tweets t
    JOIN tweet_embeddings e ON e.tweetid = t.tweetid AND e.model_name = %s
    WHERE t.created BETWEEN %s AND %s""", (main.MODEL_NAME, ahora - timedelta(hours=72), ahora))
tweets = [{"tweetid": f["tweetid"], "text": f["text"],
           "embedding": helper.centrar(json.loads(f["embedding_vector"])).tolist()} for f in cur.fetchall()]
cur.close()
conn.close()
especiales = main.get_especial_topics()
res = []
for topics in (viejos, nuevos):
    ev = helper.eventos_de_topics(topics)
    print("eventos:", len(ev), "| términos por evento:", round(sum(len(v[0]) for v in ev.values()) / max(len(ev), 1), 1))
    a, _ = main.clasificar_lote(tweets, topics, especiales)
    prin, sec = {}, set()
    for f in a.itertuples():
        if f.tweetid not in prin:
            prin[f.tweetid] = f.topic_id
        else:
            sec.add((f.tweetid, f.topic_id))
    res.append((prin, sec))
(p0, s0), (p1, s1) = res
print("tweets 72 h:", len(tweets), "| asignados:", len(p0), "->", len(p1))
print("secundarias:", len(s0), "->", len(s1), "| iguales", len(s0 & s1), "| se pierden", len(s0 - s1), "| nuevas", len(s1 - s0))
print("principal: cambia", sum(p0[k] != p1[k] for k in p0.keys() & p1.keys()),
      "| dejan de asignarse", len(p0.keys() - p1.keys()), "| pasan a asignarse", len(p1.keys() - p0.keys()))
texto = {t["tweetid"]: t["text"] for t in tweets}
for k in list(s0 ^ s1)[:15]:
    print("  ", "PIERDE" if k in s0 else "NUEVA", k, p0.get(k[0]), p1.get(k[0]), texto[k[0]][:120].replace("\n", " "))
