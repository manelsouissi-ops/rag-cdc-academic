# Assistant documentaire RAG — Analyse de cahiers des charges

Projet universitaire de RAG local pour analyser des cahiers des charges et autres documents de référence. Le dépôt contient l'application, les tests et les trois documents Markdown CONCEPT explicitement autorisés pour cette publication. Les bases locales, les résultats d'exécution et les documents tiers non autorisés restent exclus.

**Auteurs :** Manel Souissi et Mohamed Raed Trifi

## Contexte et choix du projet

Manel Souissi et Mohamed Raed Trifi ont choisi ce projet RAG ensemble, car il constitue une base technique utile au PFE de Manel Souissi chez CONCEPT. Les trois documents Markdown provenant de CONCEPT sont publiés ici avec l’autorisation explicite de l’entreprise. Ils ne possèdent pas d’URL de téléchargement externe, car ils sont diffusés dans ce dépôt avec cette autorisation. Les documents professionnels originaux ne peuvent être montrés que si l’autorisation de CONCEPT le permet.

Cette précision concerne uniquement les trois documents CONCEPT. Le PDF AfDB et le DOCX UNDP conservent des provenances et conditions de diffusion distinctes, indiquées dans les sections dédiées ; ils ne doivent pas être assimilés aux documents confidentiels de CONCEPT.

## Périmètre et formats

L'application prend en charge les formats Markdown, PDF textuel et DOCX :

- Markdown et PDF sont chargés avec leurs métadonnées disponibles ;
- les pages PDF extraites sont conservées ;
- les documents Markdown et DOCX ne reçoivent pas de numéros de page inventés ;
- le chargement DOCX est pris en charge par `python-docx`.

Les bases ChromaDB, sorties d’indexation, évaluations locales et captures d’écran restent exclues du dépôt public.

## Corpus de publication et provenance

Le corpus local de production comporte cinq documents. Trois sont inclus dans le dépôt grâce à l’autorisation CONCEPT ; les deux autres ne sont **pas** redistribués.

| Document | Format | Statut dans ce dépôt | Provenance / action requise |
| --- | --- | --- | --- |
| `CCAP_Tataouine.md` | Markdown | Inclus | Document CONCEPT, publication autorisée par CONCEPT. |
| `CPTP_Tataouine.md` | Markdown | Inclus | Document CONCEPT, publication autorisée par CONCEPT. |
| `TdR_Ketchi.md` | Markdown | Inclus | Document CONCEPT, publication autorisée par CONCEPT. |
| `AfDB_Borana_Water_Supply_Addendum.pdf` | PDF | Non inclus | Télécharger depuis la [source officielle AfDB](https://www.afdb.org/sites/default/files/documents/project-related-procurement/addendum_no.1_ebc_dubluk_route_water_supply_borana_ii.pdf) après avoir vérifié les conditions applicables. |
| `UNDP_Ghana_Terms_of_Reference.docx` | DOCX | Non inclus | Le fichier local n’a pas de lien officiel exact vérifié dans le projet. Obtenir une copie autorisée et confirmer les droits avant utilisation. |

Les conditions AfDB autorisent le téléchargement/copie pour usage personnel et non commercial, mais ne donnent pas une autorisation claire de redistribution publique de ce fichier de marché : il reste donc hors du commit. Les conditions UNDP réservent également la redistribution des documents à une autorisation préalable, sauf indication contraire. Le clone public est reproductible avec les trois Markdown inclus ; la reproduction exacte du corpus à cinq documents reste conditionnée à l’obtention autorisée des deux documents tiers.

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
