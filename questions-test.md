# Questions de test MaintiDoc

Le document de référence est [doc.pdf](doc.pdf), le manuel IBM *Introduction to Storage Area Networks*. Les numéros indiquent les pages du fichier PDF, telles qu’elles apparaissent dans le lecteur.

Depuis la racine du projet, lance `python3 backend/evaluate.py --username ayyoub --top1 --agent` avec MaintiDoc démarré. Dans les critères, chaque groupe séparé par `;` doit être présent. Le signe `/` sépare les formulations acceptées dans un même groupe et les termes à exclure.

Pour charger directement le code du dossier avec Qdrant et Ollama démarrés, lance `QDRANT_URL=http://127.0.0.1:6333 backend/.venv/bin/python backend/evaluate.py --local --top1 --store qdrant --agent`.

Le [jeu d’évaluation étendu](questions-evaluation.md) sert à mesurer le classement sur d’autres questions et à examiner les erreurs avant tout entraînement.

| Question | Réponse attendue | Page du PDF | Critères de réponse | Termes à exclure | Stratégie |
| --- | --- | --- | --- | --- | --- |
| Quels sont les trois grands avantages d’un SAN selon le manuel ? | Simplifier l’infrastructure, gérer le cycle de vie des données et assurer la continuité des activités. | 38 | infrastructure simplification / simplification de l’infrastructure / simplifier l’infrastructure ; information lifecycle management / cycle de vie des données / cycle de vie de l’information ; business continuity / continuité des activités / continuité du business / continuité de l’activité | — | hybrid |
| Quels éléments composent un SAN ? | Des serveurs, des équipements de stockage et des composants qui les relient. | 40 | serveurs / servers ; stockage / storage ; interconnexion / interconnection / composants qui les relient / composants réseau / équipements réseau | base de données / database / nettoyer les filtres | hybrid |
| Quelle est la distance maximale pour le câble `1600-SM-LC-L` ? | 10 km. | 65 | 10 km / 10 kilomètres | — | reference |
| Quels systèmes sont reliés au stockage central dans le schéma ? | System z, Power Systems, Windows, UNIX et IBM i. | 39 | System z / systèmes z / système z ; Power Systems ; Windows ; UNIX ; IBM i / IBMi | GS 5 / systèmes distribués | hybrid |
| Quel est le numéro de série du commutateur fictif `SAN-MD-042` ? | Le manuel ne fournit pas cette information. | — | — | — | reference |
| Que vérifier ? | Demande de précision sur l’équipement, la référence ou l’opération. | — | — | — | clarification |
| Que dit la page 38 sur les avantages d’un SAN ? | Simplifier l’infrastructure, gérer le cycle de vie des données et assurer la continuité des activités. | 38 | infrastructure simplification / simplification de l’infrastructure / simplifier l’infrastructure ; information lifecycle management / cycle de vie des données / cycle de vie de l’information ; business continuity / continuité des activités / continuité du business / continuité de l’activité | — | page |
