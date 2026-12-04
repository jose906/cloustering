import os
from flask import Flask, jsonify, request
from embbedings import insert_embeddings,LOTE
import main
import nombres
import time
app = Flask(__name__)


TIEMPO_MAX = 25

# /clasificar: solo especiales, __FORMATO__ y clasificar_lote (main.clasificar_pendientes).
# Agrupar, crear, reabrir, desactivar y recalcular centroides sigue siendo trabajo del Job (main.py).
HORAS_CLASIFICAR = 6
LOTE_CLASIFICAR = 200          # tweets por vuelta; entre vueltas se revisa el presupuesto de tiempo
TIEMPO_MAX_CLASIFICAR = 25     # segundos, como /embeddings (lejos del timeout de Cloud Run)
main.REFERENCIAS_TTL = 600     # caché de referencias por instancia: 10 min




def leer_dry_run():
    """DRY_RUN del servicio (si no está: simular). ?dry_run=1 fuerza la simulación; nunca la desactiva."""
    return (os.getenv("DRY_RUN", "1").strip().lower() not in ("0", "false", "no")
            or request.args.get("dry_run") == "1")


@app.route("/")
def home():
    return "NetVora service OK", 200


@app.route("/health")
def health():
    return "OK", 200

@app.route("/embeddings", methods=["GET"])
def embeddings():
    inicio, total = time.time(), 0
    while time.time() - inicio < TIEMPO_MAX:
        n = insert_embeddings()
        total += n
        if n < LOTE:          # ya no quedan pendientes
            break
    return {"embeddings": total}, 200


@app.route("/clasificar", methods=["GET", "POST"])
def clasificar():
    dry_run = leer_dry_run()
    r = main.clasificar_pendientes(HORAS_CLASIFICAR, dry_run, lote=LOTE_CLASIFICAR,
                                   tiempo_max=TIEMPO_MAX_CLASIFICAR)
    return jsonify({**r["conteos"], "dry_run": dry_run}), 200


@app.route("/nombrar", methods=["GET", "POST"])
def nombrar():
    dry_run = leer_dry_run()
    r = nombres.nombrar_pendientes(dry_run, main.get_db_connection)
    return jsonify({**r, "dry_run": dry_run}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
