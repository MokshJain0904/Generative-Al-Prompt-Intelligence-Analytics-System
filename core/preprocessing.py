"""
Text Preprocessing Module for GenAI Prompt Intelligence & Analytics System.
Contains functions for text cleaning, NLTK downloads, tokenization, stopword removal, and lemmatization.
"""
import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd

# Initialize variables
_nltk_downloaded = False

def download_nltk_resources():
    """
    Downloads NLTK resources dynamically. Wrapped in try-except for offline operation.
    """
    global _nltk_downloaded
    if _nltk_downloaded:
        return
        
    resources = ["punkt", "stopwords", "wordnet", "vader_lexicon", "punkt_tab"]
    for res in resources:
        try:
            # Try to download or load
            nltk.download(res, quiet=True)
        except Exception as e:
            import sys
            sys.stderr.write(f"Warning: Failed to download NLTK resource '{res}'. Offline fallback may be used.\n")
            
    _nltk_downloaded = True

# Run downloads on import/load
download_nltk_resources()

def preprocess_text(text, custom_stopwords=None):
    """
    Applies the full preprocessing pipeline on a string:
    1. Lowercasing
    2. Punctuation & number removal
    3. Tokenization
    4. Stopwords removal
    5. WordNet Lemmatization
    
    Args:
        text (str): Raw input text.
        custom_stopwords (list, optional): Additional stopwords to remove.
        
    Returns:
        dict: Dict containing:
            'original': original text
            'cleaned': space-separated cleaned tokens string
            'tokens': raw tokens list
            'filtered_tokens': tokens after stopwords removal
            'lemmatized': lemmatized tokens list
    """
    if not isinstance(text, str):
        text = ""
        
    original = text
    # Lowercase
    text_lower = text.lower()
    
    # Remove numbers and punctuation
    # Remove punctuation using translation table
    translator = str.maketrans("", "", string.punctuation + string.digits)
    text_clean_chars = text_lower.translate(translator)
    
    # Replace newlines/tabs with space
    text_clean_chars = re.sub(r'\s+', ' ', text_clean_chars).strip()
    
    # Tokenize
    try:
        tokens = word_tokenize(text_clean_chars)
    except Exception:
        # Fallback split if NLTK tokenizer fails
        tokens = text_clean_chars.split()
        
    # Get standard English stopwords
    try:
        stop_words = set(stopwords.words("english"))
    except Exception:
        # Minimal fallback stopwords list
        stop_words = {"a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
                      "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
                      "can", "cannot", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for",
                      "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
                      "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "me", "more", "most",
                      "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our",
                      "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such", "than",
                      "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
                      "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
                      "where", "which", "while", "who", "whom", "why", "with", "would", "you", "your", "yours", "yourself",
                      "yourselves"}
                      
    if custom_stopwords:
        stop_words.update([w.lower() for w in custom_stopwords])
        
    filtered_tokens = [w for w in tokens if w not in stop_words]
    
    # Lemmatizer
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatized = [lemmatizer.lemmatize(w) for w in filtered_tokens]
    except Exception:
        lemmatized = filtered_tokens
        
    return {
        "original": original,
        "cleaned": " ".join(lemmatized),
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "lemmatized": lemmatized
    }

def preprocess_dataframe(df, text_column, custom_stopwords=None):
    """
    Preprocesses an entire pandas DataFrame column.
    
    Args:
        df (pd.DataFrame): Dataframe to clean.
        text_column (str): Name of column containing raw text.
        custom_stopwords (list, optional): Additional stopwords.
        
    Returns:
        pd.DataFrame: A new dataframe with cleaning stages added as columns.
    """
    df_out = df.copy()
    
    cleaned_texts = []
    token_lists = []
    filtered_lists = []
    lemmatized_lists = []
    
    for val in df_out[text_column]:
        res = preprocess_text(val, custom_stopwords)
        cleaned_texts.append(res["cleaned"])
        token_lists.append(res["tokens"])
        filtered_lists.append(res["filtered_tokens"])
        lemmatized_lists.append(res["lemmatized"])
        
    df_out["clean_text"] = cleaned_texts
    df_out["tokens"] = token_lists
    df_out["filtered_tokens"] = filtered_lists
    df_out["lemmatized"] = lemmatized_lists
    
    return df_out

try:
    import langdetect
    from langdetect import DetectorFactory
    DetectorFactory.seed = 42
    _use_langdetect = True
except ImportError:
    _use_langdetect = False

def detect_language(text: str) -> str:
    """
    Detects the language of a string.
    Uses langdetect if available with ASCII/code safeguards, otherwise falls back to a custom heuristic.
    """
    if not isinstance(text, str) or not text.strip():
        return "en"
        
    alpha_chars = [c for c in text if c.isalpha()]
    if alpha_chars:
        ascii_alpha = [c for c in alpha_chars if c in string.ascii_letters]
        non_ascii_ratio = (len(alpha_chars) - len(ascii_alpha)) / len(alpha_chars)
        # Standard English and programming code are predominantly ASCII
        if non_ascii_ratio < 0.1:
            return "en"
            
    if _use_langdetect:
        try:
            detected = langdetect.detect(text)
            return detected
        except Exception:
            return "en"
            
    # Heuristic fallback
    tokens = text.lower().split()
    target_set = {"de","la","el","que","en","los","las", "und","der","die","het","een"}
    occurrences = sum(1 for t in tokens if t in target_set)
    if occurrences >= 4:
        return "non-en"
        
    return "en"

def filter_english_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters out non-English records from the DataFrame.
    """
    if df.empty:
        return df
        
    from utils.logger import get_logger
    logger = get_logger()
    
    pre_filter_count = len(df)
    
    detected_langs = []
    for idx, row in df.iterrows():
        text_to_check = ""
        if row.get("Type") == "comparison":
            text_to_check = str(row.get("Prompt", ""))
        elif row.get("Type") == "review":
            text_to_check = str(row.get("Review", ""))
        else:
            text_to_check = str(row.get("Prompt", "")) or str(row.get("Review", ""))
            
        lang = detect_language(text_to_check)
        detected_langs.append(lang)
        
    mask = [lang in ["en", "unknown"] for lang in detected_langs]
    df_filtered = df[mask].copy().reset_index(drop=True)
    
    # Safeguard: if language filtering removed all records, retain original df
    if df_filtered.empty and not df.empty:
        logger.warning("Language filtering removed all records; falling back to retaining raw records.")
        df_filtered = df.copy().reset_index(drop=True)
        
    post_filter_count = len(df_filtered)
    
    dropped_count = pre_filter_count - post_filter_count
    dropped_pct = int((dropped_count / pre_filter_count) * 100) if pre_filter_count > 0 else 0
    
    logger.info(f"Filtered {dropped_count} non-English records out of {pre_filter_count} ({dropped_pct}%)")
    
    from utils.state import AppState
    state = AppState()
    state.pre_filter_count = pre_filter_count
    state.post_filter_count = post_filter_count
    
    return df_filtered
