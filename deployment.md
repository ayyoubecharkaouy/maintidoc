# Déploiement local de MaintiDoc

Sur Linux, Docker Compose lance le backend et le frontend. Les conteneurs utilisent le réseau de la machine pour retrouver Ollama et Qdrant sur `127.0.0.1`. Les ports de MaintiDoc sont eux aussi liés à `127.0.0.1`. [Réseau Docker Compose](https://docs.docker.com/compose/how-tos/networking/)

Laisse Ollama et Qdrant démarrés avec les deux modèles déjà utilisés par MaintiDoc, `qwen2.5:1.5b` et `qwen3-embedding:0.6b`. Depuis la racine du projet, lance le site puis vérifie les services.

```bash
./scripts/run-compose.sh
python3 scripts/check_compose.py
```

Ouvre **http://127.0.0.1:3001** et connecte-toi avec ton compte existant. Le backend est sur le port `8001`. Les dossiers locaux des comptes, des tickets, des imports et du cache OCR sont montés dans le conteneur. Le manuel est monté en lecture seule. Le script conserve son chemin absolu pour retrouver son cache existant.

`MAINTIDOC_WEB_PORT` et `MAINTIDOC_API_PORT` permettent de changer les ports. Les variables `OLLAMA_URL` et `QDRANT_URL` permettent de changer l’adresse de leurs services. En mode local, une valeur vide pour `QDRANT_URL` laisse le backend utiliser son index SQLite. Une installation Qdrant protégée peut recevoir sa clé via `QDRANT_API_KEY`. [Documentation Qdrant](https://qdrant.tech/documentation/operations/security/)

Pour arrêter les deux conteneurs, lance `docker compose down`.

## Reranker entraîné en option

Décompresse le ZIP exporté par Colab dans `models/maintidoc-reranker/`. Vérifie que `models/maintidoc-reranker/model/model.safetensors` existe. Le modèle est chargé depuis ce dossier lors de la première recherche hybride avec plusieurs pages. Son calcul se fait sur CPU. Si le chargement échoue, MaintiDoc reprend le classement habituel et le rapport indique `fallback`.

Lance l’application avec le dossier du modèle monté en lecture seule et les dépendances de calcul CPU. [Fichiers Compose multiples](https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/), [Distribution CPU de PyTorch](https://pytorch.org/get-started/previous-versions/)

```bash
COMPOSE_FILE=compose.yaml:compose.reranker.yaml ./scripts/run-compose.sh
```

Pour évaluer ce backend depuis la racine du projet, le script demande le mot de passe du compte indiqué. L’option `--reranker` vérifie que le modèle a effectivement reclassé les recherches hybrides avec plusieurs pages.

```bash
python3 backend/evaluate.py --backend-url http://127.0.0.1:8001 \
  --username VOTRE_COMPTE --questions questions-evaluation.md --store qdrant \
  --reranker --report /tmp/maintidoc-evaluation-reranker.json
```

Sans Docker, installe les dépendances facultatives dans l’environnement du backend.

```bash
backend/.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
backend/.venv/bin/python -m pip install -r backend/requirements-reranker.txt
OMP_NUM_THREADS=2 MAINTIDOC_RERANKER_MODEL_DIR="$PWD/models/maintidoc-reranker/model" \
  QDRANT_URL=http://127.0.0.1:6333 backend/.venv/bin/python backend/evaluate.py \
  --local --questions questions-evaluation.md --store qdrant --reranker \
  --report /tmp/maintidoc-evaluation-reranker.json
```
