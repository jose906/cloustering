"""Simulación de la 2.4 (solo lectura). Ejecutar desde datos/. Flags: --sin-gemini, --ids 979,980"""
import csv
import os
import sys
from collections import Counter
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mysql.connector
import main
import nombres

if getattr(main, "GEMINI_API_KEY", None):      # clave de pruebas puesta junto a DB_CONFIG
    os.environ.setdefault("GEMINI_API_KEY", main.GEMINI_API_KEY)


def conectar():
    c = mysql.connector.connect(**{**main.DB_CONFIG, "database": os.getenv("DB_NAME")}, connection_timeout=10)
    c.cursor().execute("SET SESSION TRANSACTION READ ONLY")
    return c


def llamadas_por_dia(conn):
    """Reproduce debe_nombrar cada 30 min sobre topic_tweets.assigned_at (UTC) de los últimos 4 días.
    Aproximado: solo asignación principal; lo asignado antes de la ventana cuenta como ya nombrado."""
    cur = conn.cursor()
    cur.execute("SELECT NOW()")
    fin = cur.fetchone()[0]
    ini = fin - timedelta(days=4)
    cur.execute(f"""SELECT tt.topic_id, tt.assigned_at, tp.first_seen FROM topic_tweets tt
        JOIN topics tp USING (topic_id)
        WHERE tp.topic_name NOT LIKE '\\_\\_%' AND {nombres.helper.TOPIC_PRINCIPAL_SQL}
          AND tt.topic_id IN (SELECT topic_id FROM topic_tweets WHERE assigned_at >= %s)
        ORDER BY tt.assigned_at""", (ini,))
    eventos = cur.fetchall()
    cuenta, estado, creaciones, renombres, i, t = Counter(), {}, Counter(), Counter(), 0, ini
    while i < len(eventos) and eventos[i][1] < ini:
        cuenta[eventos[i][0]] += 1
        i += 1
    for tid in cuenta:
        estado[tid] = (ini - timedelta(hours=6), cuenta[tid])
    while t < fin:
        t = min(t + timedelta(minutes=30), fin)
        while i < len(eventos) and eventos[i][1] <= t:
            cuenta[eventos[i][0]] += 1
            i += 1
        for tid, n in cuenta.items():
            at, al = estado.get(tid, (None, 0))
            if nombres.debe_nombrar(at, al, n, t):
                (creaciones if at is None else renombres)[(t - timedelta(hours=4)).date()] += 1   # día de Bolivia
                estado[tid] = (t, n)
    for d in sorted(set(creaciones) | set(renombres)):
        print(f"  {d}  creaciones {creaciones[d]:3d}  renombres {renombres[d]:3d}  total {creaciones[d] + renombres[d]}")


conn = conectar()
cur = conn.cursor()
cur.execute("""SELECT topic_id, topic_name, total_tweets FROM topics
               WHERE active = 1 AND topic_name NOT LIKE '\\_\\_%' ORDER BY topic_id""")
topics = cur.fetchall()
if "--ids" in sys.argv:
    ids = {int(x) for x in sys.argv[sys.argv.index("--ids") + 1].split(",")}
    topics = [t for t in topics if t[0] in ids]
print(f"Tópicos activos no especiales: {len(topics)}")
filas = []
for tid, nombre, total in topics:
    if "--sin-gemini" in sys.argv:
        todos, cen = nombres.leer_tweets_topic(conn, tid)
        ce, re_ = nombres.seleccionar(todos, cen)
        largo = len(nombres.prompt_titulo(ce)) + len(nombres.prompt_desarrollo("x" * 70, "x" * 250, re_))
        filas.append((tid, nombre, len(todos), total, len(ce), largo))
        continue
    try:
        r = nombres.nombrar_topic(tid, conn)
    except Exception as e:
        print(tid, "ERROR", type(e).__name__, e)
        if "Credentials" in type(e).__name__ or "Refresh" in type(e).__name__:
            break
        continue
    if r:
        filas.append((tid, nombre, r["titulo"], r["resumen"], r["ultimo_desarrollo"], total,
                      "; ".join(r["errores"] + r["avisos"]), r["tokens_entrada"], r["tokens_salida"],
                      r["segundos"], r["revisar"], int(bool(r["errores"]))))
        print(*filas[-1], sep=" | ")
if filas:
    with open("nombres_seleccion.csv" if "--sin-gemini" in sys.argv else "nombres_simulacion_2.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(filas)
if "--sin-gemini" in sys.argv and filas:
    largos = [f[5] for f in filas]
    print("tweets centrales:", sorted(Counter(f[4] for f in filas).items()))
    print(f"caracteres por prompt: media {sum(largos) / len(largos):.0f}, máx {max(largos)}")
    print("sin tweets:", [f[0] for f in filas if not f[4]])
    print("total_tweets distinto de los principales:", sum(f[2] != f[3] for f in filas))
print("Llamadas por día:")
llamadas_por_dia(conn)
