"""
Clustering Engine for GenAI Prompt Intelligence & Analytics System.
Performs K-Means clustering and PCA-based 2D projection on TF-IDF matrices.
Generates elbow method curves and identifies representative cluster terms.
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

def compute_clustering(tfidf_matrix, vectorizer, k=4):
    """
    Applies KMeans on TF-IDF vectors and projects to 2D with PCA.
    Extracts cluster centroids and finds top keywords per cluster.
    
    Args:
        tfidf_matrix: Sparse TF-IDF matrix from vectorizer.
        vectorizer: Fitted TfidfVectorizer.
        k (int): Number of clusters.
        
    Returns:
        dict: Containing:
            'kmeans_model': Fit KMeans object
            'labels': Array of cluster assignments
            'pca_coords': Array of shape (n_samples, 2)
            'cluster_keywords': Dict mapping cluster_id to list of top words
            'cluster_sizes': Dict mapping cluster_id to record count
            'elbow_data': List of dicts with 'k' and 'inertia' for plotting elbow curve
    """
    n_samples = tfidf_matrix.shape[0]
    if n_samples < k:
        k = max(1, n_samples)
        
    # Fit K-Means
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(tfidf_matrix)
    
    # Project to 2D via PCA
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(tfidf_matrix.toarray())
    
    # Extract cluster keywords using centroids (cluster_centers_)
    feature_names = vectorizer.get_feature_names_out()
    cluster_centers = kmeans.cluster_centers_
    
    cluster_keywords = {}
    cluster_sizes = {}
    
    for i in range(k):
        # Calculate cluster size
        cluster_sizes[i] = int(np.sum(labels == i))
        
        # Get indices of top features for this centroid
        centroid = cluster_centers[i]
        top_indices = centroid.argsort()[::-1][:8]
        top_words = [feature_names[idx] for idx in top_indices]
        cluster_keywords[i] = top_words
        
    # Compute elbow data (K=1 to min(10, n_samples))
    elbow_data = []
    max_elbow_k = min(10, n_samples)
    for j in range(1, max_elbow_k + 1):
        try:
            km_temp = KMeans(n_clusters=j, random_state=42, n_init=5)
            km_temp.fit(tfidf_matrix)
            elbow_data.append({"k": j, "inertia": float(km_temp.inertia_)})
        except Exception:
            pass
            
    return {
        "kmeans_model": kmeans,
        "labels": labels,
        "pca_coords": pca_coords,
        "cluster_keywords": cluster_keywords,
        "cluster_sizes": cluster_sizes,
        "elbow_data": elbow_data
    }
