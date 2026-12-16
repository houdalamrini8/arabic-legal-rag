# ⚖️ Arabic Legal RAG — BGE-M3 · Qwen · TF-IDF

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio%205-F97316)
![Model](https://img.shields.io/badge/LLM-Qwen2.5-6D28D9)
![Embeddings](https://img.shields.io/badge/Embeddings-BGE--M3-059669)
![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle%20GPU-20BEFF?logo=kaggle&logoColor=white)

Système de **Retrieval-Augmented Generation (RAG)** pour interroger des documents juridiques **en arabe**
(chambre immobilière et chambre du statut personnel / succession), avec une application web interactive.

Le projet combine **recherche sémantique (BGE-M3)** et **recherche lexicale (TF-IDF)** puis génère une réponse
**uniquement à partir des passages retrouvés**, avec citations et contrôle de fiabilité.

> 👤 **Auteur : [Votre Nom](https://www.linkedin.com/in/VOTRE-PROFIL)** — connectons-nous sur LinkedIn !

---

## ✨ Points clés

- **Recherche hybride** : dense (sens) + TF-IDF (termes exacts, numéros d'articles) avec fusion pondérée ou RRF.
- **Prétraitement de l'arabe** : normalisation (diacritiques, tatweel, alif, ya, ta marbuta, chiffres arabo-indiens), mots vides, racinisation légère.
- **Anti-hallucination** : filtre de confiance (« pas d'information » si rien de pertinent), prompt strict, citations `[n]`.
- **Score d'ancrage** : pourcentage de termes de la réponse présents dans les sources + phrases à vérifier.
- **Ingestion robuste** : PDF (pypdfium2 → pdfplumber → pypdf), DOCX, TXT, ZIP/RAR, correction de l'arabe inversé, suppression des en-têtes/pieds de page.
- **Interface Gradio en 5 onglets** (design sombre « Aurore »), chat en streaming, sources surlignées.
- **Évaluation intégrée** : Hit@k et MRR pour dense vs TF-IDF vs hybride.

## 🏗️ Architecture

```
PDF / DOCX / TXT / ZIP / RAR
        │  extraction + nettoyage de l'arabe
        ▼
Chunks (1200 car., découpage par phrases, recouvrement 200, n° de page conservé)
        ├──► BGE-M3 (dense, 1024-d, cosinus) ───────────────┐
        └──► TF-IDF (mots racinisés 1-2 grammes +            ├─► fusion hybride (α=0.6 ou RRF)
                      n-grammes de caractères 3-5) ──────────┘
                                   ▼
        Filtre de confiance (seuils dense / TF-IDF)
                                   ▼
        Qwen2.5 (contexte uniquement, citations [n], langue de la question)
                                   ▼
        Score d'ancrage TF-IDF + phrases peu appuyées par les sources
```

### Rôle de TF-IDF (3 usages)
1. **Recherche hybride** : complète le dense sur les termes exacts et expressions juridiques rares.
2. **Preuves** : surlignage des phrases les plus proches de la question dans chaque source.
3. **Contrôle de fiabilité** : score d'ancrage de la réponse.

## 🖥️ Interface

| Onglet | Contenu |
|---|---|
| **Assistant** | Chat en streaming, choix du corpus, du mode de recherche et du nombre de passages, sources numérotées |
| **Explorateur de recherche** | Comparaison côte à côte dense / TF-IDF / hybride |
| **Corpus** | Statistiques, documents, ajout de fichiers et ré-indexation incrémentale |
| **Évaluation** | Génération de questions, Hit@k, MRR, ancrage moyen, taux de refus |
| **Comment ça marche** | Parcours d'une question en 6 étapes |

<!-- 📸 Ajoutez une capture d'écran : docs/screenshot.png -->
<!-- ![Aperçu](docs/screenshot.png) -->

## 🚀 Démarrage rapide

### Option 1 — Kaggle (recommandée, GPU gratuit)

1. Créez un dataset Kaggle `rag-juridique` contenant `data/immobilier/` et `data/statut_personnel/`.
2. Importez `notebooks/kaggle_rag_juridique.ipynb`, puis *Add Input* → votre dataset.
3. Réglages : **GPU T4 x2** et **Internet On**.
4. Exécutez les cellules dans l'ordre : un lien public `*.gradio.live` s'affiche.

Le notebook est **autonome** : le code du projet y est embarqué.

### Option 2 — En local / ligne de commande

```bash
git clone https://github.com/VOTRE-UTILISATEUR/arabic-legal-rag.git
cd arabic-legal-rag
pip install -r requirements.txt

# Lancer l'application
python main.py app --corpus "الغرفة العقارية=/chemin/immo" \
                   --corpus "غرفة الأحوال الشخصية و الميراث=/chemin/famille" --share

# Poser une question
python main.py ask --root ./donnees -q "ما هي شروط الشفعة؟" --mode hybrid

# Évaluer
python main.py eval --root ./donnees --n 30

# Tester sans GPU (backends factices) avec les données d'exemple
python main.py app --root sample_data --mock

# Tests unitaires
python -m unittest discover -s tests -v
```

## ⚙️ Paramètres (`rag/config.py`)

| Paramètre | Effet |
|---|---|
| `llm_model`, `load_4bit` | Qwen2.5-3B (rapide) ou Qwen2.5-7B en 4-bit (meilleure qualité en arabe) |
| `alpha` | Poids du dense dans la fusion (0 = TF-IDF seul, 1 = dense seul) |
| `fusion` | `weighted` (min-max) ou `rrf` |
| `chunk_size`, `chunk_overlap` | Granularité des passages |
| `min_dense`, `min_tfidf` | Seuils du filtre « pas d'information » |

## 📁 Structure du projet

```
├── main.py                 # CLI : app | index | ask | eval
├── requirements.txt
├── eval_template.json      # modèle de jeu d'évaluation manuel
├── rag/
│   ├── config.py           # paramètres
│   ├── ingestion.py        # lecture des fichiers + chunking
│   ├── text_utils.py       # normalisation / racinisation arabe
│   ├── retriever.py        # BGE-M3, TF-IDF, fusion hybride
│   ├── generator.py        # Qwen (génération)
│   ├── prompts.py          # prompts système et génération de questions
│   ├── pipeline.py         # orchestration du RAG
│   ├── evaluation.py       # Hit@k, MRR, ancrage
│   └── app.py              # interface Gradio
├── notebooks/              # notebook Kaggle autonome
├── sample_data/            # 4 textes fictifs pour tester sans corpus
└── tests/                  # tests unitaires
```

## ⚠️ Limites connues

- **PDF scannés** (images) : aucun texte extrait, un OCR serait nécessaire.
- Le jeu d'évaluation généré par Qwen est **synthétique** : complétez-le avec des questions rédigées à la main.
- Le score d'ancrage est **lexical** : il détecte les ajouts non présents dans les sources, pas les contresens.
- **Outil pédagogique** : les réponses ne constituent pas un avis juridique.

## 🗺️ Pistes d'amélioration

- OCR pour les PDF scannés
- Reranker (cross-encoder) après la recherche hybride
- Jeu d'évaluation annoté manuellement
- Déploiement (Hugging Face Spaces / Docker)

## 👤 Auteur

**Votre Nom**
- 💼 LinkedIn : [linkedin.com/in/VOTRE-PROFIL](https://www.linkedin.com/in/VOTRE-PROFIL)
- 🐙 GitHub : [@VOTRE-UTILISATEUR](https://github.com/VOTRE-UTILISATEUR)
- ✉️ Email : votre.email@exemple.com

⭐ Si ce projet vous est utile, n'hésitez pas à lui laisser une étoile !

## 📄 Licence

Distribué sous licence MIT (à adapter selon votre choix).
