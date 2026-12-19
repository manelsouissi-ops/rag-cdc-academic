# Assistant documentaire RAG — Analyse de cahiers des charges

Projet universitaire de RAG local pour analyser des cahiers des charges et autres documents de référence. Le dépôt contient l'application et les tests, mais pas le corpus de travail ni les résultats d'exécution contenant des extraits de documents.

**Auteurs :** Manel Souissi et Mohamed Raed Trifi

## Périmètre et formats

L'application prend en charge les formats Markdown, PDF textuel et DOCX :

- Markdown et PDF sont chargés avec leurs métadonnées disponibles ;
- les pages PDF extraites sont conservées ;
- les documents Markdown et DOCX ne reçoivent pas de numéros de page inventés ;
- le chargement DOCX est pris en charge par `python-docx`.

Le corpus universitaire utilisé durant le développement comprend des documents autorisés uniquement dans ce cadre. Les documents CONCEPT, les bases ChromaDB, les sorties d'indexation, les évaluations et les captures d'écran ne sont pas distribués dans ce dépôt public.

## Architecture RAG en huit étapes

1. Chargement des documents : `src/document_loader.py`.
2. Extraction et prétraitement conservateur : `src/preprocessing.py`.
3. Découpage structuré et métadonnées : `src/chunker.py`.
4. Embeddings locaux via Ollama : `src/embeddings.py`.
5. Stockage vectoriel persistant ChromaDB : `src/vector_store.py`.
6. Recherche sémantique Top-k : `src/retriever.py`.
7. Construction du contexte augmenté : `src/prompt_builder.py`.
8. Génération ancrée et validation des citations : `src/rag_pipeline.py` et `src/llm_client.py`.

L'interface française Streamlit est fournie dans `app.py`.

## Installation locale

Prérequis : Python 3.13, [Ollama](https://ollama.com/) et un corpus dont l'utilisation est autorisée.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull nomic-embed-text:latest
ollama pull qwen3:1.7b
```

Dans un autre terminal, démarrer le service Ollama :

```powershell
ollama serve
```

Les dépendances Python sont répertoriées dans `requirements.txt`. ChromaDB est utilisé en mode local persistant ; aucun service vectoriel distant n'est requis.

## Préparer un corpus autorisé

Le dépôt public ne contient aucun document de production. Placez uniquement des documents dont vous détenez les droits nécessaires dans `data/documents/`, puis créez localement `data/corpus_manifest.json` à partir de l'exemple :

```powershell
Copy-Item data\corpus_manifest.example.json data\corpus_manifest.json
```

Modifiez ensuite les noms dans `active_documents` afin qu'ils correspondent exactement aux fichiers placés dans `data/documents/`. Cette clé est obligatoire et constitue le seul contrat lu par `src.corpus.load_active_document_paths()`. Les clés `validation_samples` et `public_source_references` sont descriptives et facultatives pour le chargement.

Exemple minimal :

```json
{
  "active_documents": ["authorized_public_document.pdf"],
  "validation_samples": [],
  "public_source_references": {
    "authorized_public_document.pdf": "https://publisher.example.org/authorized-public-document"
  }
}
```

Le PDF AfDB utilisé comme référence locale provenait de la [source officielle AfDB](https://www.afdb.org/sites/default/files/documents/project-related-procurement/addendum_no.1_ebc_dubluk_route_water_supply_borana_ii.pdf). Ce lien est fourni comme référence de téléchargement ; son accès public ne vaut pas autorisation de redistribution dans ce dépôt.

## Indexer et lancer l'application

Après avoir préparé un corpus autorisé et démarré Ollama :

```powershell
.\.venv\Scripts\python.exe scripts\run_phase3_indexing.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

L'index local est créé sous `data/chroma_db/` et reste ignoré par Git. L'interface utilise `nomic-embed-text:latest` pour les embeddings, `qwen3:1.7b` pour la génération, et une recherche Top-k configurée par l'application.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Les tests automatisés utilisent des contenus synthétiques ou temporaires lorsque cela est possible. Le fichier d'évaluation local dérivé du corpus ne fait pas partie du dépôt public.

## Résultats et limites connues

L'évaluation finale interne du corpus autorisé a donné 2 réussites, 1 résultat partiel et 2 échecs : la température explicite a été correctement étayée, l'absence d'un budget a produit un refus approprié, tandis que certaines questions de validité d'offre et de rapprochement multi-passages n'ont pas récupéré toutes les preuves dans le Top-k.

Ces résultats confirment le fonctionnement local de la chaîne, mais pas une qualité de récupération parfaite. Un clone public n'a pas été validé de bout en bout avec un corpus de démonstration prêt à l'emploi : il doit d'abord être configuré avec des documents autorisés, puis indexé localement. Les réponses générées restent dépendantes de la qualité des passages récupérés et doivent être vérifiées pour tout usage décisionnel.
