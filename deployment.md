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

Le script ci-dessous vérifie les services et le refus d’accès anonyme au PDF. Il rejoue ensuite les 13 scénarios dans le conteneur avec l’évaluateur local. L’option `--reranker` exige le reclassement des recherches hybrides avec plusieurs pages. Le rapport JSON est enregistré sur la machine, y compris lorsqu’un scénario échoue.

```bash
python3 scripts/check_compose.py --evaluate --reranker
```

Le rapport est écrit dans `/tmp/maintidoc-evaluation-compose.json`. L’option `--report CHEMIN` permet de choisir un autre fichier. Pour un lancement Compose classique, utilise `--evaluate` seul.

Sans Docker, installe les dépendances facultatives dans l’environnement du backend.

```bash
backend/.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
backend/.venv/bin/python -m pip install -r backend/requirements-reranker.txt
OMP_NUM_THREADS=2 MAINTIDOC_RERANKER_MODEL_DIR="$PWD/models/maintidoc-reranker/model" \
  QDRANT_URL=http://127.0.0.1:6333 backend/.venv/bin/python backend/evaluate.py \
  --local --questions questions-evaluation.md --store qdrant --reranker \
  --report /tmp/maintidoc-evaluation-reranker.json
```

## Démonstration web

1. Ouvre **http://127.0.0.1:3001** et connecte-toi avec un compte MaintiDoc.
2. Demande « À quoi sert le zoning dans un SAN à commutation ? » et ouvre la citation de la page 140.
3. Demande « Quel est le numéro de série de la baie fictive SAN-ARRAY-987 ? » et montre que MaintiDoc indique l’absence d’information.
4. Dans **Maintenance**, saisis `SAN-SW-001` pour afficher l’historique et les tickets en cours. Avec un compte technicien, montre le brouillon d’un ticket et l’étape de validation humaine.
5. Présente le rapport JSON des 13 scénarios pour montrer les citations, les abstentions et l’application du reranker.
