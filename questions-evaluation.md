# Évaluation étendue du manuel SAN

Les pages de référence ont été vérifiées dans [doc.pdf](doc.pdf). Les numéros correspondent à ceux du lecteur PDF. Les pages directes contiennent la réponse complète. Les pages secondaires apportent un contexte utile.

```bash
QDRANT_URL=http://127.0.0.1:6333 backend/.venv/bin/python backend/evaluate.py --local --store qdrant --questions questions-evaluation.md --report /tmp/maintidoc-evaluation.json
```

- **Recall@5** mesure la proportion moyenne de pages directes retrouvées dans les cinq premières.
- **nDCG@5** tient compte du rang et donne plus de poids aux pages directes qu’aux pages secondaires. [Cours de Stanford sur l’évaluation de la recherche](https://web.stanford.edu/class/cs276/19handouts/lecture8-evaluation-6per.pdf#page=5)
- **MRR@10** utilise le rang de la première page directe parmi les dix premières.

Les questions avec abstention ou clarification sont évaluées séparément. Le rapport JSON conserve les pages trouvées, les citations et les erreurs par question. Dans les critères de réponse, `;` sépare les éléments obligatoires et `/` sépare les formulations acceptées.

| Question | Réponse attendue | Pages du PDF | Critères de réponse | Termes à exclure | Stratégie | Pages secondaires |
| --- | --- | --- | --- | --- | --- | --- |
| À quoi sert le zoning dans un SAN à commutation ? | Il segmente le réseau et limite la communication aux membres d’une même zone. | 140 | segmenter / segmentation / partitionner / isoler / isolation / séparer / séparation / barrière / cloisonnement ; même zone / same zone / au sein d’une zone | — | hybrid | 141, 146 |
| Can members of different Fibre Channel zones communicate with each other? | Seuls les membres d’une même zone peuvent communiquer entre eux. | 140, 141 | même zone / same zone / zones différentes ne peuvent pas communiquer / different zones cannot communicate / different zones can't communicate ; non / no / ne peuvent pas / cannot / can't / seuls / uniquement / seulement / only / rejetées / rejected | oui / yes | hybrid | 146 |
| Un SAN transporte des données entre quels types d’équipements ? | Entre les serveurs ou systèmes informatiques et les équipements de stockage. | 29, 170 | serveurs / servers / systèmes informatiques / computer systems ; stockage / storage | — | hybrid | 40 |
| Quel protocole réseau utilise iSCSI ? | iSCSI transporte les commandes SCSI sur TCP/IP. | 45, 101 | TCP IP | — | hybrid | 102 |
| Sur quoi repose le zoning matériel dans un fabric Fibre Channel ? | Sur le numéro de port physique du commutateur. | 141, 142 | port / ports ; physique / physical / commutateur / switch | — | hybrid | 143 |
| Plusieurs serveurs peuvent-ils utiliser un même ensemble de disques grâce au disk pooling ? | Oui, le disk pooling permet à plusieurs serveurs d’utiliser un ensemble commun de disques. | 234 | serveurs / servers ; disques / disks ; commun / common / partagé / partagés / partager / mutualiser / shared / même ensemble / same pool | — | hybrid | 235 |
| Quelle est la distance maximale pour le câble `1600-SM-LZ-I` ? | 2 km. | 65 | 2 km / 2 kilomètres / 2km | 10 km / 10 kilomètres | reference | — |
| Quelle est la distance maximale du câble `200-SM-LL-V` ? | 50 km. | 65 | 50 km / 50 kilomètres / 50km | 10 km / 10 kilomètres | reference | — |
| Quels équipements le schéma de la page 31 met-il en relation dans le SAN ? | Des serveurs et des équipements de stockage. | 31 | serveurs / servers ; stockage / storage | — | page | — |
| Que dit la page 159 sur le rôle d’un VSAN ? | Un VSAN permet de partitionner logiquement les commutateurs du SAN. | 159 | logique / logiquement / logical ; partition / partitionnement / partitionner / segmentation / segmenter | — | page | — |
| Quel est le numéro de série de la baie fictive `SAN-ARRAY-987` ? | Le manuel ne fournit pas cette information. | — | — | — | reference | — |
| Quel forfait mensuel le manuel SAN donne-t-il pour le service fictif MaintiDoc Cloud ? | Le manuel ne donne aucun forfait pour ce service fictif. | — | — | — | hybrid | — |
| Et ensuite ? | Demande une précision sur l’équipement, la référence ou l’opération. | — | — | — | clarification | — |
