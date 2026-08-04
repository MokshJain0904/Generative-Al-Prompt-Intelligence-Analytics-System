# Generative AI Prompt Intelligence & Analytics System

An offline, high-performance Python desktop application developed as a B.Tech Data Mining & Business Intelligence (DMBI) microproject. It parses, cleans, models, and visualizes LLM comparative prompts and user reviews.

---

## 1. Core Features & Analytics Pipeline
- **Dataset Parsing**: Regex data extraction on custom block text segments.
- **NLP Preprocessing**: Tokenization, lowercase conversion, punctuation removal, stopword filtering, and WordNet Lemmatizer.
- **Keyword Analytics**: Word frequency and TF-IDF metrics, rendered as a Matplotlib Word Cloud.
- **N-Gram Engine**: Unigrams, bigrams, and trigrams frequency tables and Prompts vs. Reviews distributions.
- **Topic Modeling (LDA)**: Unsupervised theme extraction grouping documents into categories.
- **PCA Clustering**: K-Means clustering projected down to 2D scatter coordinates via Principal Component Analysis.
- **Predictive Classification**: Naive Bayes and Random Forest classifiers predicting comparisons outcomes.
- **Cosine Similarity Matrix**: Heatmap overlays and search query tools finding near-duplicate prompts.
- **Apriori Rule Mining**: Mining logical word association rules on prompt token baskets.
- **Sentiment Analytics**: NLTK VADER polarity scoring on user comments.
- **Model Battle Aggregator**: Relational matrix displaying LLM head-to-head win counts and stacked category charts.
- **Visuals Gallery & PDF Reports**: Clickable chart thumbnails and multi-page ReportLab PDF publishing.

---

## 2. Directory Layout
```
GenAI-Prompt-Intelligence/
├── main.py                     (App startup entry point)
├── requirements.txt           (Third-party dependencies)
├── README.md                   (Documentation)
├── scripts/
│   └── convert_lmsys_dataset.py (Parser script creating dataset.txt)
├── data/
│   ├── raw/                    (Folder for dropping lmsys csv/json files)
│   └── dataset.txt             (Parsing output blocks consumed by core engines)
├── assets/
│   ├── logo.png                (Main logo image)
│   └── icons/                  (Programmatic flat PNG icons drawn with Pillow)
├── core/                       (Independent Pure Python data mining algorithms)
├── gui/                        (CustomTkinter interface and page containers)
├── utils/                      (Singleton state registry, cache, and logging)
└── output/                     
    ├── exports/                (Zipped CSVs, PNG captures, and PDF reports)
    └── logs/                   (Runtime execution app.log)
```

---

## 3. Quick Setup Instructions

This system is designed to run 100% offline. On the first run, the NLP engine will automatically attempt to fetch NLTK assets (`punkt`, `stopwords`, `wordnet`, `vader_lexicon`). If internet access is unavailable during setup, place these directories directly in standard paths.

### Prerequisites
- Python 3.10+
- Pip (Python Package Manager)

### Step 1: Clone or Open Workspace
Navigate to the directory in your shell:
```bash
cd "c:\Users\MOKSH\OneDrive\Desktop\DMBI project"
```

### Step 2: Establish Virtual Environment
Create and activate a local virtualenv using `uv` or standard Python:
```powershell
# Using the bundled uv environment tool:
uv venv --python 3.10
.venv\Scripts\activate
```

### Step 3: Install Package Dependencies
Installs necessary pandas, sklearn, customs-tkinter, and reporting tools:
```bash
uv pip install -r requirements.txt
```

### Step 4: Run Conversion Script
Generates sample block database records containing 150 prompt-response pairs:
```bash
python scripts/convert_lmsys_dataset.py
```

### Step 5: Execute GUI Application
Launch the desktop analytics interface:
```bash
python main.py
```

---

## 4. B.Tech Microproject Methodology Stepper
1. **PARSE**: Regex parsing extracts blocks delimited by `---------------------` from `data/dataset.txt`.
2. **CLEAN**: Normalizes raw inputs with tokenizers and filters out English stopwords.
3. **MINE**: Computes vector weights (TF-IDF), unigram frequencies, and transactional word sets.
4. **MODEL**: Runs unsupervised topic modeling (LDA), spatial K-Means clustering, and NB/RF classifiers.
5. **REPORT**: Generates PDF briefs, bundles dataset CSV tables, and stores PNG charts.
