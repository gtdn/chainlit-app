# Application pour déployer un RAG avec une interface graphique Chainlit

### Installation sans Docker

Installer les paquets Python
```bash
pip install -r requiremtents.txt
```

### Ingestion des documents - Base documentaire (RAG)
Initialiser une base de donnée Chroma

Lancer l'ingestion 
```bash
python3 -m rag.ingest data/documents
```

### Lancement de l'application 

Executer
```bash
chainlit run app.py -w --port 32321
```

### Installation avec Docker 
Mettez vos documents dans `data/documents`

Lancer Docker 
```bash
docker compose up -d --build
```

Ingestion des doucuments 
```bash
docker compose run --rm app python -m rag.ingest data/documents
```