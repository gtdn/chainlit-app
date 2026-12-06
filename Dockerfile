# TODO 1 : image de base. Utilisez la MÊME version de Python que votre venv
# (python --version), en variante "slim"
FROM python:3.12-slim

# TODO 2 : bibliothèques système nécessaires à OpenCV / PaddleOCR
# Lancez d'abord le build SANS cette ligne : l'application plantera avec une erreur
# du type "libGL.so.1: cannot open shared object file".
# Cherchez sur internet quel paquet Debian fournit ce fichier, puis ajoutez-le.
# Il y en a 3 à trouver (indice : libgl, glib, gomp).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# TODO 3 : copier UNIQUEMENT requirements.txt, puis installer les dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=100 --retries 10 -r requirements.txt

RUN pip install --no-cache-dir \
    "opentelemetry-exporter-otlp-proto-grpc==1.38.0" \
    "opentelemetry-exporter-otlp-proto-http==1.38.0" \
    "opentelemetry-exporter-otlp-proto-common==1.38.0" \
    "opentelemetry-proto==1.38.0"

# TODO 4 : copier le reste du code
COPY . .

# TODO 5 : le port sur lequel Chainlit écoutera dans le conteneur
EXPOSE 3232

# TODO 6 : commande de démarrage (voir `chainlit run --help`)
# Il faut écouter sur toutes les interfaces, fixer le port,
# et ne pas ouvrir de navigateur. N'utilisez pas -w (rechargement auto).
CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "3232", "--headless"]
