# Generative AI Prompt Intelligence & Analytics System

An enterprise-grade, high-performance Python desktop analytics application built for **Data Mining & Business Intelligence (DMBI)** applications. It processes, mines, and visualizes LLM comparative prompts, model battle arena leaderboards, and user feedback reviews with plain-English executive summaries and non-technical workflow navigation.

---

## 🌟 Key Features & Analytics Modules

- **🎯 Executive Intelligence Dashboard**: Displays top-level KPIs, record distributions, model win rates, plain-English AI briefings, and an interactive **3-Step Navigation Guide** for non-technical users.
- **📁 Custom Dataset Upload Engine**: Upload custom datasets (`.csv`, `.txt`, `.json`) directly through the GUI with automatic schema detection and column normalization.
- **🔍 Dataset Explorer & Prompt Board**: Search, filter, and inspect raw prompt-response comparisons and user review comments in real time with CSV export capability.
- **🔤 NLP & Text Preprocessing**: Automated tokenization, lowercase conversion, punctuation removal, customizable stopword filtering, and WordNet lemmatization.
- **📊 Keyword & N-Gram Intelligence**: Calculates term frequency-inverse document frequency (TF-IDF), unigram/bigram/trigram distribution matrices, and renders Matplotlib WordClouds.
- **💡 Topic Modeling (LDA)**: Unsupervised theme discovery using Latent Dirichlet Allocation to categorize prompts into semantic topic clusters.
- **📍 Cluster Analysis (K-Means & PCA)**: Groups prompts by semantic similarity and projects spatial clusters onto a 2D scatter plot using Principal Component Analysis (PCA).
- **🏆 Model Battle Arena**: Aggregates head-to-head comparison wins between **ChatGPT**, **Claude**, **Gemini**, **Llama**, and **Ties**, rendering overall win distributions and stacked category charts.
- **🤖 Predictive Winner Classification**: Trains Naive Bayes and Random Forest classifiers on prompt text vectors to predict which LLM is likely to win a given prompt.
- **🔥 Cosine Similarity & Search**: Calculates semantic similarity matrices to identify duplicate prompts and find related user queries.
- **🛒 Association Rule Mining (Apriori)**: Discovers frequent word co-occurrence patterns and basket association rules in user prompts.
- **😊 User Sentiment Analysis**: Performs NLTK VADER polarity scoring on user feedback comments to compute positive, neutral, and negative sentiment distribution metrics.
- **🎨 Interactive Dark/Light UI**: Built with CustomTkinter and Matplotlib, supporting dynamic themes, responsive navigation, hover data tooltips, and PNG chart auto-captures.

---

## 📋 Custom Dataset Schema & Requirements

You can upload your own custom database file (`.csv`, `.json`, or `.txt`) by clicking **"📁 Upload Custom Dataset"** in the **Dataset Overview** tab or the top bar.

### Supported File Formats:
1. **CSV Files (`.csv`)**: Standard tabular data (comma or tab delimited).
2. **JSON Files (`.json`)**: Array of records/JSON objects.
3. **TXT Files (`.txt`)**: Text files with block delimiters (`---------------------`).

### Recognized Column / Field Names:
The system automatically detects and maps column names to standard fields:

| Standard Field | Recognized Variations | Purpose & Used In |
| :--- | :--- | :--- |
| **`Prompt`** | `prompt`, `text`, `query`, `input`, `question`, `user_prompt` | Core text for Keywords, N-Grams, LDA Topics, Clustering, & Similarity |
| **`Response`** | `response`, `answer`, `output`, `llm_response`, `model_response` | Model output text for prompt/response length analysis |
| **`Winner`** | `winner`, `winning_model`, `model_winner`, `winner_model`, `label` | Winning LLM (`ChatGPT`, `Claude`, `Gemini`, `Llama`, `Tie`) for Model Battle Arena |
| **`Review`** | `review`, `feedback`, `comment`, `user_feedback`, `sentiment_text` | User feedback text for Sentiment Analysis & Review N-Grams |
| **`Type`** | `type`, `record_type`, `category`, `kind` | Record classification (`comparison` or `review`) |

*Note: Missing optional columns are automatically populated with clean defaults.*

---

## 🛠️ Project Directory Architecture

```
Generative-AI-Prompt-Intelligence/
├── main.py                     # App startup entry point
├── requirements.txt            # Python package dependencies
├── README.md                   # System documentation & usage guide
├── data/
│   ├── raw/                    # Raw dataset files
│   └── dataset.txt             # Default benchmark dataset
├── core/                       # Pure Python data mining & analytics engines
│   ├── data_parser.py          # Custom dataset CSV/JSON/TXT parser
│   ├── preprocessing.py       # Tokenization, Lemmatization, TF-IDF
│   ├── model_battle.py        # Winner aggregation & head-to-head metrics
│   ├── topic_model.py         # LDA topic extraction
│   ├── clustering.py          # K-Means clustering & PCA projection
│   ├── classification.py      # Naive Bayes & Random Forest classifiers
│   ├── similarity.py          # Cosine similarity matrix
│   ├── association_rules.py   # Apriori frequent itemsets & rules
│   ├── sentiment_analyzer.py  # NLTK VADER sentiment scoring
│   └── insight_generator.py   # Natural Language Generation (NLG) summaries
├── gui/                        # CustomTkinter GUI interface & page controllers
│   ├── app.py                 # Main App window & router shell
│   ├── sidebar.py             # Collapsible left navigation menu
│   ├── theme.py               # Dark/Light color tokens & matplotlib styles
│   ├── pages/                 # Individual analytics view pages
│   │   ├── dashboard_page.py  # Executive Dashboard & Quick Nav Guide
│   │   ├── dataset_page.py    # Data Explorer & Custom Dataset Uploader
│   │   ├── prompt_board_page.py # Interactive Prompt Board
│   │   ├── preprocessing_page.py # Text Mining & Tokens
│   │   ├── keyword_page.py    # TF-IDF & WordCloud Visualizer
│   │   ├── ngram_page.py      # Phrase Frequency Analyzer
│   │   ├── topic_page.py      # LDA Topic Explorer
│   │   ├── sentiment_page.py  # Sentiment Polarity Scoring
│   │   ├── model_battle_page.py # Winner Analytics & Stacked Charts
│   │   └── visualization_center_page.py # Chart Gallery
│   └── widgets/               # Reusable CustomTkinter UI widgets
├── utils/                      # Singleton AppState registry & logger
└── output/                     # Export directory for PNG charts & app logs
```

---

## 🚀 Quick Setup & Installation Guide

### Prerequisites
- **Python 3.10+** installed on your system.
- **Pip** (Python Package Manager).

### Step 1: Clone the Repository
```bash
git clone https://github.com/YourUsername/Generative-Al-Prompt-Intelligence-Analytics-System.git
cd Generative-Al-Prompt-Intelligence-Analytics-System
```

### Step 2: Set Up Virtual Environment (Recommended)
```bash
# On Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# On macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Package Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Launch the Desktop Application
```bash
python main.py
```

---

## 💡 How to Use the Application

1. **Executive Dashboard**: Review top-level metrics and use the **3-Step Navigation Guide** to jump directly to any analysis module.
2. **Upload Custom Dataset**: Go to **Dataset Overview** and click **"📁 Upload Custom Dataset"** to load your own CSV/TXT/JSON dataset.
3. **Explore Text Mining**:
   - View TF-IDF keyword weights and generated WordClouds in **Keyword Intelligence**.
   - Analyze unigrams, bigrams, and trigrams in **N-Gram Analysis**.
   - Discover dominant semantic prompt categories in **Theme Classifier (LDA)**.
4. **Inspect LLM Performance**:
   - Compare model wins, win rates, and head-to-head matchups in **Model Battle Arena**.
   - Test ML winner prediction algorithms in **Classification**.
   - View user feedback ratings in **User Sentiment**.

---

## 💻 Technical Stack

- **GUI Framework**: `CustomTkinter` (Modern Tkinter extensions) & `Pillow`
- **Data Mining & Analytics**: `Pandas`, `NumPy`, `Scikit-Learn`, `MLxtend`
- **Natural Language Processing**: `NLTK` (VADER, WordNet, Stopwords)
- **Data Visualization**: `Matplotlib` (Embedded via `FigureCanvasTkAgg` with custom interactive hover tooltips)

---

## 📜 License & Acknowledgments

Developed as a Data Mining & Business Intelligence (DMBI) Analytics project for evaluating real-world Generative AI prompts and LLM benchmark performance.
