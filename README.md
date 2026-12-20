# Assistant documentaire RAG — Analyse de cahiers des charges

Projet universitaire de RAG local pour analyser des cahiers des charges et autres documents de référence.

**Auteurs :** Manel Souissi et Mohamed Raed Trifi

## Contexte et choix du projet

Manel Souissi et Mohamed Raed Trifi ont choisi ce sujet parce qu’il constitue une base technique pour le PFE de Manel Souissi chez CONCEPT, centré sur le traitement intelligent de cahiers des charges et de documents d’appel d’offres.

## Périmètre et formats

L'application prend en charge les formats Markdown, PDF textuel et DOCX :

- Markdown et PDF sont chargés avec leurs métadonnées disponibles ;
- les pages PDF extraites sont conservées ;
- les documents Markdown et DOCX ne reçoivent pas de numéros de page inventés ;
- le chargement DOCX est pris en charge par `python-docx`.

Les bases ChromaDB, sorties d’indexation, évaluations locales et captures d’écran restent exclues du dépôt public.

## Corpus documentaire

Le RAG a été développé et testé localement sur cinq documents : trois Markdown, un PDF et un DOCX. Les trois documents Markdown CONCEPT (`CCAP_Tataouine.md`, `CPTP_Tataouine.md` et `TdR_Ketchi.md`) sont inclus dans ce dépôt avec l’autorisation de CONCEPT.

Le PDF `AfDB_Borana_Water_Supply_Addendum.pdf` est disponible depuis sa [source officielle AfDB](https://www.afdb.org/sites/default/files/documents/project-related-procurement/addendum_no.1_ebc_dubluk_route_water_supply_borana_ii.pdf). Le DOCX `UNDP_Ghana_Terms_of_Reference.docx` a été utilisé et validé localement ; la [page UNDP associée](https://www.undp.org/ghana/press-releases/call-proposals-enhancing-socio-economic-livelihoods-northern-ghana) est fournie comme référence, sans affirmer qu’elle distribue exactement ce fichier DOCX.

L’index local complet des cinq documents contient 33 vecteurs. Un clone public peut reproduire directement l’exemple à trois documents inclus. Pour reconstruire l’environnement local exact à cinq documents, ajoutez les deux fichiers externes obtenus de manière appropriée avant l’indexation.

Téléchargez et utilisez les documents externes conformément à leurs conditions de diffusion et à vos autorisations ; ils ne sont pas inclus dans ce dépôt.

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

Le dépôt public contient les trois Markdown CONCEPT autorisés. Pour ajouter un document externe, placez uniquement une copie dont vous détenez les droits nécessaires dans `data/documents/`, puis créez localement `data/corpus_manifest.json` à partir de l'exemple :

```powershell
Copy-Item data\corpus_manifest.example.json data\corpus_manifest.json
```

Le manifeste d’exemple active les trois Markdown inclus. Ajoutez les noms exacts des fichiers tiers à `active_documents` uniquement après leur téléchargement autorisé. Cette clé est obligatoire et constitue le seul contrat lu par `src.corpus.load_active_document_paths()`. Les clés `validation_samples`, `public_source_references` et `optional_external_documents` sont descriptives et facultatives pour le chargement.

Exemple minimal :

```json
{
  "active_documents": [
    "CCAP_Tataouine.md",
    "CPTP_Tataouine.md",
    "TdR_Ketchi.md"
  ],
  "validation_samples": [],
  "public_source_references": {}
}
```

Pour reproduire le corpus local à cinq documents, ajoutez également le PDF AfDB depuis sa source officielle et une copie du DOCX UNDP dont la provenance et le droit de redistribution ont été confirmés. N’ajoutez jamais à Git une base ChromaDB, un manifest local, des documents tiers ou un document professionnel qui n’est pas explicitement autorisé.

## Indexer et lancer l'application

Après avoir préparé un corpus autorisé et démarré Ollama :

```powershell
.\.venv\Scripts\python.exe scripts\run_phase3_indexing.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

L'index local est créé sous `data/chroma_db/` et reste ignoré par Git. L'interface utilise `nomic-embed-text:latest` pour les embeddings, `qwen3:1.7b` pour la génération, et une recherche Top-k configurée par l'application. La configuration locale finale vérifiée comptait 33 vecteurs pour les cinq documents ; un clone utilisant uniquement les trois Markdown inclus produira un index différent.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Les tests automatisés utilisent des contenus synthétiques ou temporaires lorsque cela est possible. Le fichier d'évaluation local dérivé du corpus ne fait pas partie du dépôt public.

## Résultats et limites connues

L'évaluation finale interne du corpus autorisé a donné 2 réussites, 1 résultat partiel et 2 échecs : la température explicite a été correctement étayée, l'absence d'un budget a produit un refus approprié, tandis que certaines questions de validité d'offre et de rapprochement multi-passages n'ont pas récupéré toutes les preuves dans le Top-k.

Ces résultats confirment le fonctionnement local de la chaîne, mais pas une qualité de récupération parfaite. Un clone public n'a pas été validé de bout en bout avec un corpus de démonstration prêt à l'emploi : il doit d'abord être configuré avec des documents autorisés, puis indexé localement. Les réponses générées restent dépendantes de la qualité des passages récupérés et doivent être vérifiées pour tout usage décisionnel.
