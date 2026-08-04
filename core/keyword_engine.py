"""
Keyword Analysis Engine for GenAI Prompt Intelligence & Analytics System.
Computes token frequencies and TF-IDF scores using Scikit-Learn's TfidfVectorizer.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

def analyze_keywords(texts, max_features=200):
    """
    Fits a TfidfVectorizer on the given list of texts and extracts word statistics:
    1. Overall frequency (count)
    2. Mean TF-IDF score across all documents
    3. Max TF-IDF score for each word
    
    Args:
        texts (list of str): Cleaned documents (lemmatized tokens as strings).
        max_features (int): Maximum vocabulary size to analyze.
        
    Returns:
        tuple: (TfidfVectorizer, scipy.sparse.csr_matrix, pd.DataFrame)
            - Fit vectorizer object
            - TF-IDF matrix
            - DataFrame with columns ['word', 'frequency', 'mean_tfidf', 'max_tfidf']
    """
    if not texts or all(len(t.strip()) == 0 for t in texts):
        # Empty inputs fallback
        empty_df = pd.DataFrame(columns=["word", "frequency", "mean_tfidf", "max_tfidf"])
        vectorizer = TfidfVectorizer()
        # Mock fit on dummy text
        matrix = vectorizer.fit_transform(["empty"])
        return vectorizer, matrix, empty_df
        
    # Fit vectorizer
    vectorizer = TfidfVectorizer(max_features=max_features)
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    # Feature names
    feature_names = vectorizer.get_feature_names_out()
    
    # Calculate word frequency using a flat list of tokens
    all_tokens = []
    for text in texts:
        all_tokens.extend(text.split())
    freq_counter = Counter(all_tokens)
    
    # Calculate tfidf stats
    # Mean tfidf across documents where word appears (or all documents)
    tfidf_array = tfidf_matrix.toarray()
    mean_tfidf = np.mean(tfidf_array, axis=0)
    max_tfidf = np.max(tfidf_array, axis=0)
    
    records = []
    for idx, word in enumerate(feature_names):
        records.append({
            "word": word,
            "frequency": freq_counter.get(word, 0),
            "mean_tfidf": float(mean_tfidf[idx]),
            "max_tfidf": float(max_tfidf[idx])
        })
        
    df_words = pd.DataFrame(records)
    # Sort by frequency descending by default
    df_words = df_words.sort_values(by="mean_tfidf", ascending=False).reset_index(drop=True)
    
    return vectorizer, tfidf_matrix, df_words
