# Journal et secrets

Le journal local se trouve dans `backend/auth-data/accounts.audit.jsonl`. Il enregistre les connexions, les déconnexions, les imports, les refus d’accès aux PDF et les actions qui préparent ou valident un ticket. Chaque ligne contient la date UTC, l’action, le statut HTTP et, selon le cas, le compte et l’identifiant du PDF ou du ticket.

```bash
tail -n 20 backend/auth-data/accounts.audit.jsonl
```

Le fichier est créé avec des permissions réservées au compte du serveur. Si `MAINTIDOC_AUTH_DB` désigne une base personnalisée, le journal utilise son emplacement et le suffixe `.audit.jsonl`. Les mots de passe, les jetons, les questions et le contenu des PDF n’y sont pas enregistrés.

## Clé Qdrant

Pour un serveur Qdrant qui exige une clé, place-la sur une seule ligne dans un fichier privé et donne son **chemin absolu** à `QDRANT_API_KEY_FILE`. Le backend et le script de migration lisent la même configuration. `QDRANT_API_KEY` reste disponible pour les environnements qui injectent leurs secrets dans les variables d’environnement. Le fichier est prioritaire lorsqu’il est configuré.

```bash
QDRANT_URL=https://qdrant.example.org QDRANT_API_KEY_FILE=/run/secrets/qdrant_api_key ./frontend/run.sh
```

Utilise HTTPS pour envoyer la clé à un serveur Qdrant distant. [Documentation Qdrant](https://qdrant.tech/documentation/operations/security/)
