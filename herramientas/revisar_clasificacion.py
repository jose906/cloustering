"""Simula la clasificación de main.py sobre los tweets sin tópico. NO escribe en la base."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
import pandas as pd

import main

tweets = main.get_tweet_embedding(30)
topics = main.get_topic_embeddings()
especiales = main.get_especial_topics()
asignados, pendientes = main.clasificar_lote(tweets, topics, especiales)

nombres = {t["topic_id"]: t["topic_name"] for t in topics}
nombres.update({v: k for k, v in especiales.items()})
textos = {t["tweetid"]: t["text"] for t in tweets}

asignados["topic_name"] = asignados["topic_id"].map(nombres)
asignados["texto"] = asignados["tweetid"].map(textos).astype(str).str.replace(r"\s+", " ", regex=True).str[:160]
asignados.to_csv("revision_asignaciones.csv", index=False, encoding="utf-8-sig")

n = len(tweets)
a = asignados["tweetid"].nunique()
print(f"\nTweets sin tópico: {n}")
print(f"Asignados: {a} ({a / max(n, 1):.0%}) | pendientes para temas nuevos: {len(pendientes)}")
print(f"Tweets con más de un tópico: {(asignados.groupby('tweetid').size() > 1).sum()}")
print("\nTópicos que más reciben:")
print(asignados["topic_name"].value_counts().head(15).to_string())
print("\nMuestra al azar (revisa si el tópico tiene sentido):")
muestra = asignados.drop_duplicates("tweetid").sample(min(30, a), random_state=1)
for r in muestra.itertuples():
    print(f"  [{r.similarity:.2f}] {r.topic_name[:45]:45} | {r.texto}")
print("\nDetalle completo: revision_asignaciones.csv")
print("\nAsignaciones por rango de similitud con el centroide:")
rangos = pd.cut(asignados.drop_duplicates("tweetid")["similarity"],
                [0, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0])
print(rangos.value_counts().sort_index().to_string())
print("\nMuestra de las MÁS DUDOSAS (similitud más baja):")
for r in asignados.drop_duplicates("tweetid").nsmallest(15, "similarity").itertuples():
    print(f"  [{r.similarity:.2f}] {r.topic_name[:45]:45} | {r.texto}")
