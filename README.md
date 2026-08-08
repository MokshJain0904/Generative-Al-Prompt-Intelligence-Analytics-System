# Generative AI Prompt Intelligence & Analytics System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![UI CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-purple.svg)](https://github.com/TomSchimansky/CustomTkinter)
[![License MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status Operational](https://img.shields.io/badge/status-Operational-brightgreen.svg)]()

An offline, high-performance Python desktop analytics application developed as a **B.Tech Data Mining & Business Intelligence (DMBI)** microproject. It parses, cleans, vectorizes, models, and visualizes LLM comparative prompts, model battle arena preferences, and user review sentiment across any arbitrary uploaded dataset.

---

## 📸 Key Capabilities & Highlights

- **Universal Multi-Format Ingestion**: Drag-and-drop or upload any **CSV, TSV, JSON, Parquet, or Excel** file. Includes smart column detection that automatically extracts text prompts, responses, model winners, and review comments while filtering out timestamps and numeric IDs.
- **100% Offline NLP & ML Engine**: Operates completely offline using **NLTK, Scikit-Learn, Pandas, Matplotlib, and MLxtend**.
- **17 Interactive GUI Analytics Pages**: Dark-mode interface powered by **CustomTkinter** featuring dynamic charts, tables, interactive sliders, loading overlays, and search routing.
- **Executive PDF & Asset Publishing**: Export high-resolution chart PNGs, wordlist CSVs, and multi-page executive PDF summaries powered by **ReportLab**.

---

## 🧬 Architectural Architecture & Module Breakdown

The project follows a clean decoupled architecture separating **pure algorithmic data mining engines (`core/`)**, **state management (`utils/`)**, and **UI design system (`gui/`)**.

```
Generative-Al-Prompt-Intelligence-Analytics-System/
├── main.py                     (App startup entry point & runtime initialization)
├── requirements.txt            (Third-party package dependencies)
├── README.md                  (Comprehensive documentation)
├── data/
│   ├── dataset.txt            (Default 395-record LMSYS benchmark dataset)
│   └── lmsys_raw.parquet      (Raw LMSYS Chatbot Arena parquet database)
├── assets/
│   ├── logo.png               (Main system brand mark)
│   └── icons/                 (Programmatic UI flat icons generated via Pillow)
├── core/                      (Pure Python Data Mining & Machine Learning Engines)
│   ├── data_parser.py         (Universal CSV/JSON/Parquet dataset parser & smart text column detection)
│   ├── preprocessing.py      (NLTK NLP pipeline: tokenization, stopword removal, WordNet lemmatization, language filtering)
│   ├── keyword_engine.py      (TF-IDF term vectorizer, mean/max TF-IDF rankings & frequency analysis)
│   ├── ngram_engine.py        (Unigram, Bigram, Trigram extraction & Prompts vs. Reviews phrasing comparison)
│   ├── topic_modeling.py      (Latent Dirichlet Allocation (LDA) unsupervised theme discovery)
│   ├── clustering_engine.py   (K-Means clustering & 2D PCA spatial dimensionality reduction)
│   ├── classification_engine.py (Supervised ML classifiers: Naive Bayes, Logistic Regression, Random Forest, SVM)
│   ├── similarity_engine.py   (Pairwise Cosine Similarity heatmap matrix & duplicate query search)
│   ├── association_engine.py  (Apriori / FP-Growth market basket word association rule mining)
│   ├── sentiment_engine.py    (NLTK VADER compound polarity scoring on user comments)
│   ├── insight_generator.py   (Natural Language Generation executive takeaway summaries)
│   └── tool_suitability.py    (LLM task fitness scoring for Coding, Reasoning, Content, & Summarization)
├── gui/                       (CustomTkinter Desktop Application Shell)
│   ├── app.py                 (Master controller, window router, sidebar navigation & background worker threads)
│   ├── sidebar.py             (Collapsible side menu with page route callbacks)
│   ├── theme.py               (Design tokens: HSL color schemes, typography FONTS, SHAPES, & chart palettes)
│   ├── pages/                 (17 Modular GUI Page Views)
│   │   ├── dashboard_page.py        (Executive KPIs, Record Distribution bar chart & Win Share pie chart)
│   │   ├── dataset_page.py          (Dataset inspector, search filters, CSV exporter & Restore Benchmark button)
│   │   ├── preprocessing_page.py    (Side-by-side prompt cleaning inspector, raw tokens, & frequency table)
│   │   ├── keyword_page.py          (Corpus Word Cloud, Top 10 TF-IDF bar chart & wordlist CSV exporter)
│   │   ├── ngram_page.py            (N-Gram frequency sliders & Prompts vs. Reviews phrasing comparison)
│   │   ├── topic_page.py            (LDA Topic discovery cards, topic distribution pie chart, & document assignment table)
│   │   ├── clustering_page.py       (K-Means cluster sliders, silhouette score & 2D PCA scatter plot)
│   │   ├── classification_page.py   (Classifier accuracy/F1 comparison bar charts & confusion matrix visualizer)
│   │   ├── similarity_page.py       (Cosine similarity heatmap & real-time near-duplicate query search)
│   │   ├── association_page.py      (Apriori support/confidence sliders & association rule network list)
│   │   ├── sentiment_page.py        (VADER sentiment polarity pie chart & review comment score inspector)
│   │   ├── model_battle_page.py     (Head-to-head win counts, stacked category charts & leaderboards)
│   │   ├── tool_suitability_page.py (Task fitness recommendation cards & model suitability ratings)
│   │   ├── visualization_center_page.py (High-resolution gallery of all exported analytical plots)
│   │   ├── reports_page.py          (Custom report builder & PDF publisher via ReportLab)
│   │   ├── settings_page.py         (Dark/Light theme toggle, stop-words editor & cache clearing)
│   │   └── about_page.py            (System architecture specifications & technology stack manifest)
│   └── widgets/               (Reusable CustomTkinter Components)
│       ├── stat_card.py       (Animated numeric KPI metric card)
│       ├── chart_frame.py     (Responsive dark-mode Matplotlib FigureCanvas wrapper)
│       ├── table_frame.py     (Paginated data grid table with Previous/Next controls)
│       ├── topbar.py          (Breadcrumb header bar, search input, & status indicators)
│       └── loading_overlay.py (Non-blocking asynchronous spinner overlay)
├── utils/                     (Shared Utilities & State Registry)
│   ├── state.py               (Singleton AppState registry storing DataFrames, caches, & preprocessed data)
│   ├── logger.py              (Dual-output logging to console & output/logs/app.log)
│   └── icon_generator.py      (Pillow script for generating flat PNG icons)
├── scripts/
│   └── convert_lmsys_dataset.py (Parser script converting raw parquet data into dataset.txt)
└── output/                    (Generated Exports & Runtime Logs)
    ├── exports/               (Exported PNG charts, CSV tables, and PDF report documents)
    └── logs/                  (Runtime execution log output)
```

---

## ⚡ Quick Start Guide

### Prerequisites
- **Python 3.10+** (Tested on Python 3.10, 3.11, 3.12, 3.14)
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/MokshJain0904/Generative-Al-Prompt-Intelligence-Analytics-System.git
cd Generative-Al-Prompt-Intelligence-Analytics-System
```

### 2. Create & Activate Virtual Environment
```bash
# On Windows (PowerShell):
python -m venv .venv
.venv\Scripts\activate

# On macOS/Linux:
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Package Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the GUI Application
```bash
python main.py
```

---

## 🔬 Mining & Analytics Workflow

```mermaid
flowchart TD
    A[Raw Dataset Upload\nCSV / JSON / Parquet / TXT] --> B[Data Parser & Smart Column Detection\ncore/data_parser.py]
    B --> C[Language Filter & ASCII Verification\ncore/preprocessing.py]
    C --> D[NLP Preprocessing Pipeline\nTokenize -> Lowercase -> Stopwords -> Lemmatize]
    D --> E[Singleton State Manager\nutils/state.py - get_clean_df]
    
    E --> F1[TF-IDF & Keywords\ncore/keyword_engine.py]
    E --> F2[N-Gram Frequency Mining\ncore/ngram_engine.py]
    E --> F3[LDA Topic Discovery\ncore/topic_modeling.py]
    E --> F4[K-Means & 2D PCA Scatter\ncore/clustering_engine.py]
    E --> F5[Supervised Classifiers\ncore/classification_engine.py]
    E --> F6[Cosine Similarity Matrix\ncore/similarity_engine.py]
    E --> F7[Apriori Association Rules\ncore/association_engine.py]
    E --> F8[VADER Sentiment Analysis\ncore/sentiment_engine.py]

    F1 & F2 & F3 & F4 & F5 & F6 & F7 & F8 --> G[CustomTkinter Interactive GUI\ngui/pages/]
    G --> H[PDF Reports & PNG Asset Exports\noutput/exports/]
```

---

## 📄 Licensing & Academic Credits

This software is open-source under the **MIT License**. Developed as a Data Mining & Business Intelligence (DMBI) academic project.
