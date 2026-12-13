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
