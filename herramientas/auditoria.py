"""
Auditoría de tópicos (SOLO LECTURA: no modifica la base).

Detecta, con los embeddings nuevos centrados:
  - intrusos:      tweets que no se parecen al resto de su tópico
  - reasignar:     tweets que se parecen claramente más a OTRO tópico
  - mezclados:     tópicos con dos noticias distintas
  - duplicados:    pares de tópicos que son la misma noticia
  - formatos:      plantillas recurrentes de un medio (columnas, viñetas, programas)
  - sin contenido: tópicos de tweets con solo emojis / links
  - temas amplios: tópicos temáticos poco cohesionados (no son una noticia concreta)

Genera tres CSV para revisar en Excel:
  auditoria_topicos.csv     una fila por tópico con su diagnóstico y acción sugerida
  auditoria_tweets.csv      una fila por tweet problemático (intruso / reasignar)
  auditoria_duplicados.csv  pares de tópicos candidatos a fusionar
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

import helper
from main import get_db_connection, calcular_centroide_robusto, TOPICS_ESPECIALES, MODEL_NAME

# Umbrales (espacio centrado, salen del diagnóstico de reconstruir.py)
# Umbrales (espacio centrado, salen del diagnóstico de reconstruir.py)
UMBRAL_INTRUSO = 0.40          # top-5 con su propio tópico por debajo de esto = intruso (~p10)
MARGEN_REASIGNAR = 0.05        # otro tópico le queda mejor por al menos este margen
MIN_SCORE_REASIGNAR = 0.50     # ...y además ese otro tópico le queda bien de verdad
UMBRAL_SUBGRUPO = 0.55         # similitud media para considerar un subgrupo coherente
MIN_SUBGRUPO = 5
FRACCION_SUBGRUPO = 0.25       # el 2.º subgrupo debe tener al menos este % del tópico
SIM_MAX_SUBGRUPOS = 0.55       # solo es "mezclado" si sus subgrupos se parecen menos que esto
UMBRAL_DUP_CENTROIDE = 0.85    # ~p90 de centroide vs centroide más parecido
UMBRAL_DUP_CRUZADO = 0.60      # sus tweets se parecen entre sí de verdad
FUSION_MIN_REASIGNADOS = 0.40  # si >=40% del tópico se reasigna...
FUSION_MIN_DESTINO = 0.60      # ...y >=60% de esos van al MISMO tópico -> fusionar
MIN_PALABRAS = 5               # mediana de palabras útiles por tweet; menos = sin contenido
FORMATO_MAX_MEDIOS = 2         # formato recurrente: 1-2 medios,
FORMATO_MIN_DIAS = 4           # publicado en >= 4 días distintos,
FORMATO_MIN_PLANTILLA = 0.40   # y >= 40% de tweets empiezan igual (misma plantilla)
AMPLIO_MAX_COHESION = 0.60     # tema amplio: poca cohesión,
AMPLIO_MIN_TWEETS = 20         # muchos tweets,
AMPLIO_MIN_DIAS = 7            # varios días,
AMPLIO_MIN_PROBLEMAS = 0.15    # y >= 15% de tweets problemáticos...
AMPLIO_COHESION_MUY_BAJA = 0.52  # ...o una cohesión muy baja
MIN_TWEETS = 3
VECINOS = 3                    # tópicos alternativos a revisar por tweet                  # tópicos alternativos a revisar por tweet
DUP = helper.SIMILITUD_MAX_ENTRE_REFERENCIAS


def cargar():
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    marcas = ",".join(["%s"] * len(TOPICS_ESPECIALES))
    cur.execute(f"""
        SELECT tt.topic_id, tp.topic_name, tt.tweetid, t.text, t.created,
               t.TweetUser_idTweetUser AS medio, e.embedding_vector
        FROM topic_tweets tt
        JOIN topics tp ON tp.topic_id = tt.topic_id
        JOIN Tweets t ON t.tweetid = tt.tweetid
        JOIN tweet_embeddings e ON e.tweetid = tt.tweetid AND e.model_name = %s
        WHERE tp.topic_name NOT IN ({marcas})
          AND {helper.TOPIC_PRINCIPAL_SQL}
    """, (MODEL_NAME, *TOPICS_ESPECIALES))
    df = pd.DataFrame(cur.fetchall())
    cur.close()
    conn.close()
    if df.empty:
        return df
    df["topic_id"] = df["topic_id"].astype(int)
    df = df.drop_duplicates("tweetid").reset_index(drop=True)
    df["embedding"] = list(helper.centrar([json.loads(v) for v in df["embedding_vector"]]))
    return df.drop(columns="embedding_vector")


def top_k(valores, k=5):
    valores = valores[valores > -1]
    if len(valores) == 0:
        return np.nan
    return float(np.mean(np.sort(valores)[-k:]))


def corto(texto, n=140):
    return " ".join(str(texto or "").split())[:n]


def contar_unicos(textos):
    t = (textos.fillna("").astype(str).str.casefold()
         .str.replace(r"https?://\S+", "", regex=True)
         .str.replace(r"\s+", " ", regex=True).str.strip())
    return int(t[t != ""].nunique())


_RE_LIMPIA = [
    (r"https?://\S+|www\.\S+", " "),
    (r"^\s*RT\s+@\w+\s*:\s*", " "),
    (r"[@#]\w+", " "),
    (r"[^\w\sáéíóúñü]", " "),
    (r"\d+", " "),
]


def palabras_utiles(texto):
    t = unicodedata.normalize("NFKC", str(texto or "")).lower()
    for patron, rep in _RE_LIMPIA:
        t = re.sub(patron, rep, t, flags=re.IGNORECASE)
    return [p for p in t.split() if len(p) >= 2]


_RE_PROGRAMA = r"en ?vivo|streaming|podcast|noticiero|avance ?informativo|programa|sintoniza|no te pierdas"


def es_formato(grupo):
    """Plantilla repetida por pocos medios en varios días (columnas, viñetas, programas...)."""
    if grupo["medio"].nunique() > FORMATO_MAX_MEDIOS:
        return False, ""
    if pd.to_datetime(grupo["created"]).dt.date.nunique() < FORMATO_MIN_DIAS:
        return False, ""
    inicios = grupo["text"].map(lambda t: " ".join(palabras_utiles(t)[:5]))
    inicios = inicios[inicios.str.len() > 0]
    if inicios.empty or inicios.value_counts().iloc[0] / len(grupo) < FORMATO_MIN_PLANTILLA:
        return False, ""
    texto = unicodedata.normalize("NFKC", " ".join(grupo["text"].astype(str))).lower()
    if re.search(r"epaper|e-paper|edici[oó]n digital", texto):
        especial = "__EPAPER__"
    elif re.search(r"portada|edici[oó]n impresa", texto):
        especial = "__PORTADA__"
    elif re.search(_RE_PROGRAMA, texto):
        especial = "__PROGRAMACION__"
    else:
        especial = "__FORMATO__"
    return True, especial


def especial_sin_contenido(grupo):
    texto = unicodedata.normalize("NFKC", " ".join(grupo["text"].astype(str))).lower()
    if grupo["medio"].nunique() <= FORMATO_MAX_MEDIOS and re.search(_RE_PROGRAMA, texto):
        return "__PROGRAMACION__"
    return "__SOLO_LINK__"


def resolver_fusiones(filas):
    """Una fusión solo vale si el destino sobrevive (no es tema amplio, formato, etc.).
    En pares mutuos se queda el tópico más grande; las cadenas A->B->C se resuelven a C."""
    por_id = {f["topic_id"]: f for f in filas}
    destino = lambda f: int(f["accion_sugerida"].split("_")[-1]) if f["accion_sugerida"].startswith("fusionar_con_") else None
    terminales = ("tema_amplio", "formato", "sin_contenido", "desactivar")
    for _ in range(10):
        cambio = False
        for f in filas:
            d = destino(f)
            if d is None:
                continue
            g = por_id.get(d)
            if g is None or g["accion_sugerida"].startswith(terminales):
                f["accion_sugerida"], cambio = f["_base"], True
            elif destino(g) == f["topic_id"]:            # par mutuo: se queda el más grande
                chico, grande = sorted([f, g], key=lambda x: (x["tweets"], -x["topic_id"]))
                grande["accion_sugerida"], cambio = grande["_base"], True
            elif destino(g) is not None:                 # cadena: apuntar al destino final
                f["accion_sugerida"], cambio = g["accion_sugerida"], True
        if not cambio:
            break
    for f in filas:
        f.pop("_base")
    return filas


def analizar(df):
    # solo tópicos con tamaño mínimo
    tam = df["topic_id"].value_counts()
    df = df[df["topic_id"].isin(tam[tam >= MIN_TWEETS].index)].reset_index(drop=True)
    X = np.stack(df["embedding"].to_numpy()).astype(np.float32)
    etiq = df["topic_id"].to_numpy()
    ids = sorted(df["topic_id"].unique())
    miembros = {t: np.where(etiq == t)[0] for t in ids}

    # centroides robustos
    C = []
    for t in ids:
        c, _, _ = calcular_centroide_robusto(df.iloc[miembros[t]])
        if c is None:
            c = X[miembros[t]].mean(axis=0)
        c = np.asarray(c, dtype=np.float32)
        C.append(c / max(np.linalg.norm(c), 1e-12))
    C = np.stack(C)

    # similitudes tweet-tweet sin el propio tweet ni casi duplicados
    S = X @ X.T
    np.fill_diagonal(S, -1)
    S[S >= DUP] = -1

    # --- 1. tweets: intrusos y reasignaciones
    SC = X @ C.T
    propio, mejor_otro, otro_id = [], [], []
    for i in range(len(df)):
        t = etiq[i]
        propio.append(top_k(S[i, miembros[t]]))
        orden = [ids[j] for j in np.argsort(-SC[i]) if ids[j] != t][:VECINOS]
        puntos = [(top_k(S[i, miembros[o]]), o) for o in orden]
        puntos = [p for p in puntos if not np.isnan(p[0])]
        s, o = max(puntos) if puntos else (np.nan, None)
        mejor_otro.append(s)
        otro_id.append(o)
    df["score_propio"] = propio
    df["score_otro"] = mejor_otro
    df["otro_topic_id"] = otro_id

    reasignar = (df["score_otro"] >= df["score_propio"] + MARGEN_REASIGNAR) & \
                (df["score_otro"] >= MIN_SCORE_REASIGNAR)
    intruso = (df["score_propio"] < UMBRAL_INTRUSO) & ~reasignar
    df["estado"] = np.select([reasignar, intruso], ["reasignar", "intruso"], "ok")

    # --- 2. tópicos mezclados (sobre los miembros que no son intrusos)
    mezcla = {}
    for t in ids:
        m = [i for i in miembros[t] if df.at[i, "estado"] == "ok"]
        if len(m) < 2 * MIN_SUBGRUPO:
            continue
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                      distance_threshold=1 - UMBRAL_SUBGRUPO).fit_predict(X[m])
        cuenta = pd.Series(lab).value_counts()
        if len(cuenta) < 2:
            continue
        g1, g2 = cuenta.index[:2]
        if cuenta[g2] >= max(MIN_SUBGRUPO, FRACCION_SUBGRUPO * len(m)):
            a = np.array(m)[lab == g1]
            b = np.array(m)[lab == g2]
            ca, cb = X[a].mean(0), X[b].mean(0)
            sim = float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb)))
            if sim >= SIM_MAX_SUBGRUPOS:
                continue        # son facetas de la misma noticia, no dos noticias
            mezcla[t] = dict(subgrupos=int(len(cuenta)), tam_1=int(cuenta[g1]), tam_2=int(cuenta[g2]),
                             sim_subgrupos=round(sim, 3),
                             ejemplo_1=corto(df.at[int(a[0]), "text"]),
                             ejemplo_2=corto(df.at[int(b[0]), "text"]))

    # --- 3. duplicados
    CC = C @ C.T
    np.fill_diagonal(CC, -1)
    dups = []
    for i, j in zip(*np.where(np.triu(CC >= UMBRAL_DUP_CENTROIDE))):
        ta, tb = ids[i], ids[j]
        ab = np.nanmean([top_k(S[k, miembros[tb]]) for k in miembros[ta]])
        ba = np.nanmean([top_k(S[k, miembros[ta]]) for k in miembros[tb]])
        cruzado = float(min(ab, ba))
        if cruzado >= UMBRAL_DUP_CRUZADO:
            nombre = lambda t: df.loc[miembros[t][0], "topic_name"]
            dups.append(dict(topic_a=ta, nombre_a=nombre(ta), tweets_a=len(miembros[ta]),
                             topic_b=tb, nombre_b=nombre(tb), tweets_b=len(miembros[tb]),
                             sim_centroides=round(float(CC[i, j]), 3), sim_cruzada=round(cruzado, 3),
                             ejemplo_a=corto(df.at[int(miembros[ta][0]), "text"]),
                             ejemplo_b=corto(df.at[int(miembros[tb][0]), "text"])))
    dups = pd.DataFrame(dups)
    if not dups.empty:
        dups = dups.sort_values("sim_cruzada", ascending=False)
    gemelo = {}
    for r in dups.itertuples():
        gemelo.setdefault(r.topic_a, r.topic_b)
        gemelo.setdefault(r.topic_b, r.topic_a)

    # --- 4. resumen por tópico y acción sugerida
    filas = []
       # --- 4. resumen por tópico y acción sugerida
    filas = []
    for t in ids:
        g = df.iloc[miembros[t]]
        n = len(g)
        n_intr = int((g["estado"] == "intruso").sum())
        n_reas = int((g["estado"] == "reasignar").sum())
        malos = (n_intr + n_reas) / n
        medios = g["medio"].nunique()
        unicos = contar_unicos(g["text"])
        dias = pd.to_datetime(g["created"]).dt.date.nunique()
        mediana_palabras = float(np.median([len(palabras_utiles(x)) for x in g["text"]]))
        cohesion = float(g["score_propio"].median())
        formato, especial = es_formato(g)
        destinos = g.loc[g["estado"] == "reasignar", "otro_topic_id"].value_counts()
        destino_fusion = None
        if n_reas >= FUSION_MIN_REASIGNADOS * n and len(destinos) and destinos.iloc[0] >= FUSION_MIN_DESTINO * n_reas:
            destino_fusion = int(destinos.index[0])

        if mediana_palabras < MIN_PALABRAS:
            accion = "sin_contenido"
        elif formato:
            accion = "formato"
        elif (cohesion < AMPLIO_MAX_COHESION and n >= AMPLIO_MIN_TWEETS and dias >= AMPLIO_MIN_DIAS
              and (malos >= AMPLIO_MIN_PROBLEMAS or cohesion < AMPLIO_COHESION_MUY_BAJA)):
            accion = "tema_amplio"
        elif destino_fusion is not None:
            accion = f"fusionar_con_{destino_fusion}"
        elif malos > 0.5 or unicos < MIN_TWEETS:
            accion = "desactivar"
        elif t in gemelo:
            accion = f"fusionar_con_{gemelo[t]}"
        elif t in mezcla:
            accion = "dividir"
        elif malos > 0:
            accion = "quitar_intrusos"
        else:
            accion = "ok"

        # acción si no se puede fusionar (destino eliminado o par mutuo)
        if malos > 0.5 or unicos < MIN_TWEETS:
            base = "desactivar"
        elif t in mezcla:
            base = "dividir"
        elif malos > 0:
            base = "quitar_intrusos"
        else:
            base = "ok"

        if accion == "formato":
            sugerido = especial
        elif accion == "sin_contenido":
            sugerido = especial_sin_contenido(g)
        else:
            sugerido = ""
        orden = g.sort_values("score_propio", ascending=False)
        filas.append(dict(_base=base,
            topic_id=t, nombre=g["topic_name"].iloc[0], tweets=n, textos_unicos=unicos,
            medios=medios, dias=dias, desde=g["created"].min(), hasta=g["created"].max(),
            cohesion_mediana=round(cohesion, 3), palabras_mediana=mediana_palabras,
            intrusos=n_intr, reasignar=n_reas, pct_problemas=round(100 * malos, 1),
            mezclado="sí" if t in mezcla else "", duplicado_de=gemelo.get(t, ""),
            un_solo_medio="sí" if medios == 1 and n >= 5 else "",
            accion_sugerida=accion, especial_sugerido=sugerido,
            ejemplo_central=corto(orden["text"].iloc[0]),
            ejemplo_peor=corto(orden["text"].iloc[-1]),
            **{f"mezcla_{k}": v for k, v in mezcla.get(t, {}).items()},
        ))
    topicos = pd.DataFrame(resolver_fusiones(filas)).sort_values(["accion_sugerida", "tweets"], ascending=[True, False])
    malos = df[df["estado"] != "ok"].copy()
    malos["texto"] = malos["text"].map(corto)
    malos = malos[["tweetid", "topic_id", "topic_name", "estado", "score_propio",
                   "otro_topic_id", "score_otro", "texto"]].sort_values(["topic_id", "score_propio"])
    return topicos, malos, dups


def main():
    df = cargar()
    if df.empty:
        print("No hay tweets asignados con el modelo nuevo.")
        return
    topicos, malos, dups = analizar(df)
    topicos.to_csv("auditoria_topicos.csv", index=False, encoding="utf-8-sig")
    malos.to_csv("auditoria_tweets.csv", index=False, encoding="utf-8-sig")
    dups.to_csv("auditoria_duplicados.csv", index=False, encoding="utf-8-sig")

    print("=" * 70)
    print("AUDITORÍA DE TÓPICOS (no se modificó la base)")
    print("=" * 70)
    print(f"Tópicos auditados: {len(topicos)} | tweets: {int(topicos['tweets'].sum())}")
    print("\nAcciones sugeridas:")
    resumen = topicos["accion_sugerida"].str.replace(r"fusionar_con_\d+", "fusionar", regex=True)
    print(resumen.value_counts().to_string())
    print(f"\nTweets intrusos:  {(malos['estado'] == 'intruso').sum()}")
    print(f"Tweets a reasignar a otro tópico: {(malos['estado'] == 'reasignar').sum()}")
    print(f"Pares de tópicos duplicados: {len(dups)}")
    print(f"Tópicos con un solo medio (>=5 tweets): {(topicos['un_solo_medio'] == 'sí').sum()}")

    for accion in ["formato", "sin_contenido", "tema_amplio"]:
        sel = topicos[topicos["accion_sugerida"].str.startswith(accion)]
        if len(sel):
            print(f"\n{accion.upper()} ({len(sel)}):")
            for r in sel.head(12).itertuples():
                print(f"  {r.topic_id} '{r.nombre}' ({r.tweets} tweets, {r.medios} medios, {r.dias} días) {r.especial_sugerido}")
    fus = topicos[topicos["accion_sugerida"].str.startswith("fusionar")]
    if len(fus):
        print(f"\nFUSIONAR ({len(fus)}):")
        for r in fus.head(15).itertuples():
            print(f"  {r.topic_id} '{r.nombre}' ({r.tweets}) -> {r.accion_sugerida}")

    print("\nEjemplos de pares duplicados:")
    for r in dups.head(5).itertuples():
        print(f"  {r.topic_a} ({r.tweets_a}) ~ {r.topic_b} ({r.tweets_b}) | cruzada {r.sim_cruzada}")
        print(f"     A: {r.ejemplo_a}\n     B: {r.ejemplo_b}")
    print("\nEjemplos de tópicos mezclados:")
    for r in topicos[topicos["mezclado"] == "sí"].head(5).itertuples():
        print(f"  {r.topic_id} '{r.nombre}' ({r.tweets} tweets)")
        print(f"     1: {r.mezcla_ejemplo_1}\n     2: {r.mezcla_ejemplo_2}")
    print("\nArchivos: auditoria_topicos.csv, auditoria_tweets.csv, auditoria_duplicados.csv")


if __name__ == "__main__":
    main()