"""
Similarity Analysis Engine for GenAI Prompt Intelligence & Analytics System.
Computes cosine similarity on TF-IDF vectors, extracts top similar pairs,
and queries near-duplicate prompt structures.
"""
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def compute_similarity(tfidf_matrix):
    """
    Computes full cosine similarity matrix.
    
    Args:
        tfidf_matrix: Sparse TF-IDF matrix.
        
    Returns:
        np.ndarray: Matrix of shape (n_samples, n_samples)
    """
    return cosine_similarity(tfidf_matrix)

def get_top_similar_pairs(similarity_matrix, df_clean, top_k=10):
    """
    Extracts the top K most similar non-identical document pairs.
    
    Args:
        similarity_matrix (np.ndarray): N x N similarity matrix.
        df_clean (pd.DataFrame): Dataframe containing the original prompts.
        top_k (int): Number of pairs to return.
        
    Returns:
        pd.DataFrame: Top similar pairs with columns:
            ['Doc A ID', 'Doc B ID', 'Prompt A', 'Prompt B', 'Similarity']
    """
    n = similarity_matrix.shape[0]
    if n <= 1:
        return pd.DataFrame(columns=["Doc A ID", "Doc B ID", "Prompt A", "Prompt B", "Similarity"])
        
    # Get upper triangle indices (excluding diagonal)
    upper_tri_indices = np.triu_indices(n, k=1)
    similarities = similarity_matrix[upper_tri_indices]
    
    # Sort similarities descending
    sorted_idx = np.argsort(similarities)[::-1]
    
    records = []
    # Collect top non-duplicate elements
    count = 0
    for idx in sorted_idx:
        if count >= top_k:
            break
            
        i = int(upper_tri_indices[0][idx])
        j = int(upper_tri_indices[1][idx])
        sim_val = float(similarities[idx])
        
        prompt_a = df_clean.iloc[i]["Prompt"]
        prompt_b = df_clean.iloc[j]["Prompt"]
        
        # Trim prompts for tabular display
        prompt_a_short = prompt_a[:80] + ("..." if len(prompt_a) > 80 else "")
        prompt_b_short = prompt_b[:80] + ("..." if len(prompt_b) > 80 else "")
        
        records.append({
            "Doc A ID": i,
            "Doc B ID": j,
            "Prompt A": prompt_a_short,
            "Prompt B": prompt_b_short,
            "Similarity": round(sim_val, 4)
        })
        count += 1
        
    return pd.DataFrame(records)

def find_similar_prompts_to_id(doc_id, similarity_matrix, df_clean, top_n=5):
    """
    Finds top N prompts most similar to a target document index.
    
    Args:
        doc_id (int): Index of the reference document.
        similarity_matrix (np.ndarray): Similarity matrix.
        df_clean (pd.DataFrame): Preprocessed dataframe.
        top_n (int): Number of similar prompts to find.
        
    Returns:
        pd.DataFrame: Similar prompts with columns ['Doc ID', 'Prompt', 'Winner', 'Similarity']
    """
    n = similarity_matrix.shape[0]
    if doc_id < 0 or doc_id >= n:
        return pd.DataFrame(columns=["Doc ID", "Prompt", "Winner", "Similarity"])
        
    # Get similarities for target document
    sim_scores = similarity_matrix[doc_id]
    
    # Sort indices descending
    sorted_idx = np.argsort(sim_scores)[::-1]
    
    records = []
    count = 0
    for idx in sorted_idx:
        # Skip self comparison
        if idx == doc_id:
            continue
            
        if count >= top_n:
            break
            
        sim_val = float(sim_scores[idx])
        prompt = df_clean.iloc[idx]["Prompt"]
        prompt_short = prompt[:100] + ("..." if len(prompt) > 100 else "")
        winner = df_clean.iloc[idx]["Winner"]
        
        records.append({
            "Doc ID": int(idx),
            "Prompt": prompt_short,
            "Winner": winner,
            "Similarity": round(sim_val, 4)
        })
        count += 1
        
    return pd.DataFrame(records)

def count_near_duplicates(similarity_matrix, threshold=0.75):
    """
    Counts pairs of documents exceeding the similarity threshold.
    
    Args:
        similarity_matrix (np.ndarray): Similarity matrix.
        threshold (float): Similarity threshold (0.0 to 1.0).
        
    Returns:
        int: Number of duplicate pairs.
    """
    n = similarity_matrix.shape[0]
    if n <= 1:
        return 0
    # Get upper triangle values
    upper_tri_vals = similarity_matrix[np.triu_indices(n, k=1)]
    return int(np.sum(upper_tri_vals >= threshold))
