FROM python:3.10-slim

# Sin dependencias del sistema: todos los paquetes de requirements.txt se instalan desde wheels
# binarios (verificado con pip download --only-binary=:all: para cp310 / linux x86_64).
# build-essential y python3-dev solo hacían falta para compilar hdbscan y umap-learn (eliminados en 2.2-4).

WORKDIR /app

# Instalar dependencias Python
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copiar código (el .dockerignore deja pasar solo los archivos de producción)
COPY . .

# Servicio de embeddings. El Job de main.py usa esta misma imagen con el comando: python main.py
CMD ["python", "app.py"]
