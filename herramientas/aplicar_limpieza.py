"""
Paso 2.1c: aplica la limpieza sugerida por auditoria.py.

    python aplicar_limpieza.py                      -> SIMULACIÓN: muestra el plan y genera plan_limpieza.csv
    python aplicar_limpieza.py --aplicar            -> respalda y aplica el plan en una sola transacción
    python aplicar_limpieza.py --restaurar ARCHIVO  -> deshace una aplicación usando su respaldo

Lee auditoria_topicos.csv y auditoria_tweets.csv (ejecuta auditoria.py justo antes).
Si existe decisiones_manuales.csv (columnas: topic_id,accion[,especial]) sus decisiones
tienen prioridad sobre las sugeridas.

Qué hace cada acción
  ok                 nada
  quitar_intrusos    libera los tweets intrusos / a reasignar (main.py los reclasifica)
  fusionar_con_X     mueve al tópico X los tweets que encajan; libera el resto; desactiva el tópico
  dividir            libera todos sus tweets (se reagrupan solos) y desactiva el tópico
  tema_amplio        libera todos sus tweets y desactiva el tópico
  desactivar         libera todos sus tweets y desactiva el tópico
  formato            mueve todos sus tweets al tópico especial sugerido y desactiva el tópico
  sin_contenido      mueve todos sus tweets al tópico especial sugerido y desactiva el tópico

"Liberar" = borrar todas las filas de topic_tweets de ese tweet, para que main.py
lo vuelva a clasificar desde cero. No se borra ningún tweet ni ningún tópico.
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del repo (helper, main)
import json
import os
import sys
import time
from datetime import datetime

import pandas as pd

from main import get_db_connection, MODEL_NAME

ARCHIVO_TOPICOS = "auditoria_topicos.csv"
ARCHIVO_TWEETS = "auditoria_tweets.csv"
ARCHIVO_MANUAL = "decisiones_manuales.csv"
MAX_HORAS_AUDITORIA = 12
LIBERAR_TODO = ("dividir", "tema_amplio", "desactivar")
A_ESPECIAL = ("formato", "sin_contenido")


# ---------------------------------------------------------------------------
# Plan (sin tocar la base)
# ---------------------------------------------------------------------------
def leer_decisiones():
    for archivo in (ARCHIVO_TOPICOS, ARCHIVO_TWEETS):
        if not os.path.exists(archivo):
            raise SystemExit(f"Falta {archivo}: ejecuta primero python auditoria.py")
        horas = (time.time() - os.path.getmtime(archivo)) / 3600
        if horas > MAX_HORAS_AUDITORIA:
            raise SystemExit(f"{archivo} tiene {horas:.0f} h: vuelve a ejecutar auditoria.py")

    topicos = pd.read_csv(ARCHIVO_TOPICOS)
    problemas = pd.read_csv(ARCHIVO_TWEETS)
    topicos["especial_sugerido"] = topicos["especial_sugerido"].fillna("")
    decisiones = {int(r.topic_id): (r.accion_sugerida, r.especial_sugerido)
                  for r in topicos.itertuples()}

    if os.path.exists(ARCHIVO_MANUAL):
        manual = pd.read_csv(ARCHIVO_MANUAL)
        for r in manual.itertuples():
            especial = getattr(r, "especial", "") if "especial" in manual.columns else ""
            especial = "" if pd.isna(especial) else str(especial)
            accion = str(r.accion).strip()
            if accion in A_ESPECIAL and not especial:
                especial = decisiones.get(int(r.topic_id), ("", "__FORMATO__"))[1] or "__FORMATO__"
            decisiones[int(r.topic_id)] = (accion, especial)
        print(f"Decisiones manuales aplicadas: {len(manual)}")
    total_auditado = int(topicos["tweets"].sum())
    return decisiones, problemas, total_auditado


def construir_plan(decisiones, problemas, miembros):
    """miembros: dict topic_id -> lista de tweetid (asignación principal).
    Devuelve DataFrame con: tweetid, topic_origen, operacion (mover|liberar), destino."""
    estado = {(int(r.topic_id), int(r.tweetid)): (r.estado, r.otro_topic_id)
              for r in problemas.itertuples()}
    destinos_validos = {t for t, (a, _) in decisiones.items() if not a.startswith(LIBERAR_TODO + A_ESPECIAL)
                        and not a.startswith("fusionar_con_")}
    filas = []
    for topic_id, (accion, especial) in decisiones.items():
        tweets = miembros.get(topic_id, [])
        if accion == "ok" or not tweets:
            continue
        if accion == "quitar_intrusos":
            for tw in tweets:
                if (topic_id, tw) in estado:
                    filas.append((tw, topic_id, "liberar", None))
        elif accion.startswith("fusionar_con_"):
            destino = int(accion.rsplit("_", 1)[1])
            if destino not in destinos_validos:
                print(f"  Aviso: {topic_id} -> {destino} no es un destino válido; se liberan sus tweets")
                destino = None
            for tw in tweets:
                est, otro = estado.get((topic_id, tw), ("ok", None))
                encaja = est == "ok" or (est == "reasignar" and pd.notna(otro) and int(otro) == destino)
                if destino is not None and encaja:
                    filas.append((tw, topic_id, "mover", destino))
                else:
                    filas.append((tw, topic_id, "liberar", None))
        elif accion.startswith(LIBERAR_TODO):
            filas.extend((tw, topic_id, "liberar", None) for tw in tweets)
        elif accion.startswith(A_ESPECIAL):
            filas.extend((tw, topic_id, "mover", especial or "__FORMATO__") for tw in tweets)
        else:
            print(f"  Aviso: acción desconocida '{accion}' en el tópico {topic_id}; se ignora")
    plan = pd.DataFrame(filas, columns=["tweetid", "topic_origen", "operacion", "destino"])
    return plan.drop_duplicates("tweetid")


def topicos_a_desactivar(decisiones):
    return sorted(t for t, (a, _) in decisiones.items()
                  if a.startswith(("fusionar_con_",) + LIBERAR_TODO + A_ESPECIAL))


# ---------------------------------------------------------------------------
# Base de datos
# ---------------------------------------------------------------------------
def leer_miembros(cur, topic_ids):
    import helper
    miembros = {}
    ids = list(topic_ids)
    for i in range(0, len(ids), 500):
        lote = ids[i:i + 500]
        marcas = ",".join(["%s"] * len(lote))
        # Solo tweets con embedding Gemini: el mismo universo que audita auditoria.py
        cur.execute(f"""SELECT tt.topic_id, tt.tweetid FROM topic_tweets tt
                        JOIN tweet_embeddings e ON e.tweetid = tt.tweetid AND e.model_name = %s
                        WHERE tt.topic_id IN ({marcas}) AND {helper.TOPIC_PRINCIPAL_SQL}""",
                    (MODEL_NAME, *lote))
        for r in cur.fetchall():
            miembros.setdefault(int(r["topic_id"]), []).append(int(r["tweetid"]))
    return miembros


def ids_especiales(cur, nombres, crear):
    marcas = ",".join(["%s"] * len(nombres))
    cur.execute(f"SELECT topic_id, topic_name FROM topics WHERE topic_name IN ({marcas})", list(nombres))
    ids = {r["topic_name"]: int(r["topic_id"]) for r in cur.fetchall()}
    for nombre in nombres:
        if nombre not in ids:
            if not crear:
                ids[nombre] = f"(nuevo {nombre})"
                continue
            cur.execute("""INSERT INTO topics (topic_name, topic_keywords, first_seen, last_seen,
                                               total_tweets, active, created_at)
                           VALUES (%s, NULL, NOW(), NOW(), 0, 1, NOW())""", (nombre,))
            ids[nombre] = cur.lastrowid
            print(f"Tópico especial creado: {nombre} (id {cur.lastrowid})")
    return ids


def respaldar(cur, tweetids, topic_ids):
    filas_tt = []
    tweetids = list(tweetids)
    for i in range(0, len(tweetids), 1000):
        lote = tweetids[i:i + 1000]
        marcas = ",".join(["%s"] * len(lote))
        cur.execute(f"SELECT * FROM topic_tweets WHERE tweetid IN ({marcas})", lote)
        filas_tt.extend(cur.fetchall())
    marcas = ",".join(["%s"] * len(topic_ids))
    cur.execute(f"SELECT topic_id, active, total_tweets FROM topics WHERE topic_id IN ({marcas})", list(topic_ids))
    filas_tp = cur.fetchall()
    archivo = f"respaldo_limpieza_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(archivo, "w") as f:
        json.dump({"tweetids": tweetids, "topic_tweets": filas_tt, "topics": filas_tp}, f, default=str)
    print(f"Respaldo: {archivo} ({len(filas_tt)} filas de topic_tweets, {len(filas_tp)} tópicos)")
    return archivo


def recalcular_totales(cur, topic_ids):
    cur.executemany("""
        UPDATE topics SET total_tweets = (
            SELECT COUNT(DISTINCT tt.tweetid) FROM topic_tweets tt WHERE tt.topic_id = topics.topic_id)
        WHERE topic_id = %s""", [(int(t),) for t in topic_ids])


def aplicar(cur, plan, desactivar):
    liberar = plan.loc[plan["operacion"] == "liberar", "tweetid"].astype(int).tolist()
    mover = plan[plan["operacion"] == "mover"]

    # 1. liberar: borrar TODAS sus asignaciones para que main.py los reclasifique
    for i in range(0, len(liberar), 1000):
        lote = liberar[i:i + 1000]
        marcas = ",".join(["%s"] * len(lote))
        cur.execute(f"DELETE FROM topic_tweets WHERE tweetid IN ({marcas})", lote)

    # 2. mover: la asignación principal pasa al destino (se conserva su id y su fecha)
    for r in mover.itertuples():
        destino = int(r.destino)
        cur.execute("DELETE FROM topic_tweets WHERE tweetid = %s AND topic_id = %s",
                    (int(r.tweetid), destino))
        cur.execute("UPDATE topic_tweets SET topic_id = %s WHERE tweetid = %s AND topic_id = %s",
                    (destino, int(r.tweetid), int(r.topic_origen)))

    # 3. desactivar tópicos
    cur.executemany("UPDATE topics SET active = 0 WHERE topic_id = %s", [(t,) for t in desactivar])

    afectados = set(plan["topic_origen"].astype(int)) | set(mover["destino"].astype(int))
    recalcular_totales(cur, afectados)
    print(f"Liberados: {len(liberar)} | movidos: {len(mover)} | tópicos desactivados: {len(desactivar)}")


def restaurar(archivo):
    with open(archivo) as f:
        datos = json.load(f)
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    try:
        tweetids = datos["tweetids"]
        for i in range(0, len(tweetids), 1000):
            lote = tweetids[i:i + 1000]
            marcas = ",".join(["%s"] * len(lote))
            cur.execute(f"DELETE FROM topic_tweets WHERE tweetid IN ({marcas})", lote)
        if datos["topic_tweets"]:
            columnas = list(datos["topic_tweets"][0].keys())
            cur.executemany(
                f"INSERT INTO topic_tweets ({', '.join(columnas)}) VALUES ({', '.join(['%s'] * len(columnas))})",
                [tuple(None if f[c] in (None, "None") else f[c] for c in columnas) for f in datos["topic_tweets"]],
            )
        cur.executemany("UPDATE topics SET active = %s WHERE topic_id = %s",
                        [(t["active"], t["topic_id"]) for t in datos["topics"]])
        afectados = {t["topic_id"] for t in datos["topics"]} | {f["topic_id"] for f in datos["topic_tweets"]}
        recalcular_totales(cur, afectados)
        conn.commit()
        print(f"Restaurado desde {archivo}: {len(datos['topic_tweets'])} filas, {len(datos['topics'])} tópicos")
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
def main():
    if "--restaurar" in sys.argv:
        restaurar(sys.argv[sys.argv.index("--restaurar") + 1])
        return
    aplicar_cambios = "--aplicar" in sys.argv

    decisiones, problemas, total_auditado = leer_decisiones()
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)
    try:
        miembros = leer_miembros(cur, decisiones.keys())
        plan = construir_plan(decisiones, problemas, miembros)
        desactivar = topicos_a_desactivar(decisiones)

        # Protección: el plan nunca puede tocar más tweets de los que se auditaron
        if len(plan) > total_auditado:
            raise SystemExit(f"ABORTADO: el plan afecta {len(plan)} tweets y solo se auditaron "
                             f"{total_auditado}. Revisa leer_miembros antes de continuar.")

        nombres = sorted({d for d in plan["destino"].dropna() if isinstance(d, str)})
        especiales = ids_especiales(cur, nombres, crear=aplicar_cambios) if nombres else {}
        plan["destino"] = plan["destino"].map(lambda d: especiales.get(d, d) if isinstance(d, str) else d)

        resumen = pd.Series([a for a, _ in decisiones.values()]).str.replace(r"_con_\d+", "", regex=True)
        print("\nACCIONES POR TÓPICO")
        print(resumen.value_counts().to_string())
        print("\nOPERACIONES SOBRE TWEETS")
        print(plan["operacion"].value_counts().to_string())
        print("\nTweets movidos por destino (top 15):")
        print(plan.loc[plan["operacion"] == "mover", "destino"].value_counts().head(15).to_string())
        plan.to_csv("plan_limpieza.csv", index=False)
        print("\nPlan detallado: plan_limpieza.csv")

        if not aplicar_cambios:
            print("\nSIMULACIÓN: no se modificó la base. Ejecuta con --aplicar para aplicar.")
            return

        respaldar(cur, plan["tweetid"].astype(int).tolist(), desactivar or [-1])
        aplicar(cur, plan, desactivar)
        conn.commit()
        print("\nLIMPIEZA APLICADA. Para deshacerla: python aplicar_limpieza.py --restaurar <respaldo>")
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    main()