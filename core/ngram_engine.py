"""
N-Gram Analysis Engine for GenAI Prompt Intelligence & Analytics System.
Generates unigrams, bigrams, and trigrams using CountVectorizer.
Supports stopwords toggle and comparative analysis between prompts and reviews.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

def compute_ngrams(texts, n=1, top_k=15, remove_stopwords=True, custom_stopwords=None):
    """
    Computes top N-grams and their frequencies from the text corpus.
    
    Args:
        texts (list of str): Inputs texts.
        n (int): Size of n-gram (1=unigram, 2=bigram, 3=trigram).
        top_k (int): Number of top n-grams to return.
        remove_stopwords (bool): Whether to exclude standard stopwords.
        custom_stopwords (list, optional): Additional stopwords to remove.
        
    Returns:
        pd.DataFrame: DataFrame containing ['ngram', 'frequency'].
    """
    if not texts or all(len(t.strip()) == 0 for t in texts):
        return pd.DataFrame(columns=["ngram", "frequency"])
        
    # Build stopword list if requested
    stop_words_list = None
    if remove_stopwords:
        from nltk.corpus import stopwords
        try:
            stop_words_list = list(stopwords.words("english"))
        except Exception:
            stop_words_list = ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are"]
            
        if custom_stopwords:
            stop_words_list.extend(custom_stopwords)
            
    try:
        vectorizer = CountVectorizer(ngram_range=(n, n), stop_words=stop_words_list, max_features=1000)
        word_count_matrix = vectorizer.fit_transform(texts)
        
        feature_names = vectorizer.get_feature_names_out()
        frequencies = np.asarray(word_count_matrix.sum(axis=0)).flatten()
        
        df_ngrams = pd.DataFrame({
            "ngram": feature_names,
            "frequency": frequencies
        })
        
        # Sort and limit
        df_ngrams = df_ngrams.sort_values(by="frequency", ascending=False).head(top_k).reset_index(drop=True)
        return df_ngrams
    except Exception:
        # Fallback if vocabulary is empty or too small
        return pd.DataFrame(columns=["ngram", "frequency"])

def compare_prompt_vs_review_ngrams(prompts, reviews, top_k=10, remove_stopwords=True, custom_stopwords=None):
    """
    Extracts top bigrams for prompts and reviews separately, then merges them 
    into a single DataFrame for comparative grouped bar chart plotting.
    
    Args:
        prompts (list of str): Prompt texts.
        reviews (list of str): Review texts.
        top_k (int): Number of top bigrams to evaluate.
        
    Returns:
        pd.DataFrame: Merged frequency comparison dataframe.
    """
    df_p = compute_ngrams(prompts, n=2, top_k=top_k * 2, remove_stopwords=remove_stopwords, custom_stopwords=custom_stopwords)
    df_r = compute_ngrams(reviews, n=2, top_k=top_k * 2, remove_stopwords=remove_stopwords, custom_stopwords=custom_stopwords)
    
    # Create master list of top bigrams in either set
    all_ngrams = list(set(df_p["ngram"].tolist() + df_r["ngram"].tolist()))[:top_k]
    
    # Re-extract actual counts for this top list
    p_dict = dict(zip(df_p["ngram"], df_p["frequency"]))
    r_dict = dict(zip(df_r["ngram"], df_r["frequency"]))
    
    records = []
    for ngram in all_ngrams:
        records.append({
            "ngram": ngram,
            "Prompt Frequency": p_dict.get(ngram, 0),
            "Review Frequency": r_dict.get(ngram, 0)
        })
        
    df_compare = pd.DataFrame(records)
    if df_compare.empty:
        df_compare = pd.DataFrame(columns=["ngram", "Prompt Frequency", "Review Frequency"])
    else:
        df_compare = df_compare.sort_values(by="Prompt Frequency", ascending=False).reset_index(drop=True)
    return df_compare
