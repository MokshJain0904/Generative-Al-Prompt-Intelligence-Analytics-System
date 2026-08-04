"""
Topic Modeling Engine for GenAI Prompt Intelligence & Analytics System.
Performs Latent Dirichlet Allocation (LDA) using Scikit-Learn.
Extracts topic weights, keywords, and maps documents to dominant topics.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

def run_lda_topic_model(texts, n_topics=5, top_words_count=8):
    """
    Fits LDA on the texts and extracts topics with key terms and document assignments.
    
    Args:
        texts (list of str): Clean preprocessed texts.
        n_topics (int): Number of topics to fit.
        top_words_count (int): Top terms to return per topic.
        
    Returns:
        dict: Containing:
            'lda_model': Fit LatentDirichletAllocation object
            'vectorizer': Fit CountVectorizer object
            'topics': List of dicts, each with 'topic_id', 'keywords' (list of tuples of (word, weight))
            'doc_topic_df': DataFrame of document assignments (dominant_topic, probability, original_text)
    """
    if not texts or all(len(t.strip()) == 0 for t in texts):
        return {
            "lda_model": None,
            "vectorizer": None,
            "topics": [],
            "doc_topic_df": pd.DataFrame(columns=["Document_ID", "Dominant_Topic", "Topic_Probability", "Clean_Text"])
        }
        
    # Fit count vectorizer
    vectorizer = CountVectorizer(max_features=1000, stop_words="english")
    dtm = vectorizer.fit_transform(texts) # Document-Term Matrix
    
    # Fit LDA
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
    lda.fit(dtm)
    
    # Get feature names
    feature_names = vectorizer.get_feature_names_out()
    
    # Extract topics & keywords
    topics = []
    for topic_idx, topic in enumerate(lda.components_):
        # Sort indices by weight descending
        top_words_idx = topic.argsort()[::-1][:top_words_count]
        keywords = []
        # Sum of weights for normalization
        total_weight = sum(topic[top_words_idx])
        if total_weight == 0:
            total_weight = 1.0
            
        for i in top_words_idx:
            word = feature_names[i]
            weight = float(topic[i]) / total_weight # Normalize weights for relative bar display
            keywords.append((word, weight))
            
        topics.append({
            "topic_id": topic_idx,
            "keywords": keywords
        })
        
    # Document topic distribution
    doc_topic_dist = lda.transform(dtm)
    dominant_topics = np.argmax(doc_topic_dist, axis=1)
    dominant_probs = np.max(doc_topic_dist, axis=1)
    
    doc_topic_records = []
    for idx, (dom_topic, prob) in enumerate(zip(dominant_topics, dominant_probs)):
        doc_topic_records.append({
            "Document_ID": idx,
            "Dominant_Topic": f"Topic #{dom_topic + 1}",
            "Topic_Probability": round(float(prob), 4),
            "Clean_Text": texts[idx]
        })
        
    doc_topic_df = pd.DataFrame(doc_topic_records)
    
    return {
        "lda_model": lda,
        "vectorizer": vectorizer,
        "topics": topics,
        "doc_topic_df": doc_topic_df,
        "doc_topic_distribution": doc_topic_dist
    }
