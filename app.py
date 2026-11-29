import os
from flask import Flask
from embbedings import insert_embeddings,LOTE
import time
app = Flask(__name__)


TIEMPO_MAX = 25 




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

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)