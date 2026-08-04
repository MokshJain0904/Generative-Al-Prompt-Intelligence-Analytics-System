"""
Sentiment Analysis Engine for GenAI Prompt Intelligence & Analytics System.
Uses NLTK's VADER sentiment analyzer to compute polarity scores and categories of reviews.
"""
import pandas as pd
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer

def analyze_sentiments(reviews_list):
    """
    Computes sentiment metrics for a list of review texts.
    
    Args:
        reviews_list (list of str): Review texts.
        
    Returns:
        dict: Sentiment analytics data:
            'df_results': DataFrame with reviews and scores
            'pos_pct', 'neu_pct', 'neg_pct': Percentages of sentiment classes
            'pos_count', 'neu_count', 'neg_count': Counts of sentiment classes
            'most_positive': Dict with text and score
            'most_negative': Dict with text and score
            'sentiment_by_model': Dict of model names and average compound scores
    """
    if not reviews_list or len(reviews_list) < 1:
        return {
            "df_results": pd.DataFrame(columns=["Review", "pos", "neu", "neg", "compound", "sentiment"]),
            "pos_pct": 0.0, "neu_pct": 0.0, "neg_pct": 0.0,
            "pos_count": 0, "neu_count": 0, "neg_count": 0,
            "most_positive": {"text": "No reviews found.", "score": 0.0},
            "most_negative": {"text": "No reviews found.", "score": 0.0},
            "sentiment_by_model": {}
        }
        
    try:
        analyzer = SentimentIntensityAnalyzer()
    except Exception:
        # Fallback if VADER lexicon download fails
        import nltk
        nltk.download("vader_lexicon", quiet=True)
        analyzer = SentimentIntensityAnalyzer()
        
    records = []
    
    for review in reviews_list:
        text = str(review).strip()
        if not text:
            continue
            
        scores = analyzer.polarity_scores(text)
        comp = scores["compound"]
        
        # Categorize
        if comp >= 0.05:
            sentiment = "Positive"
        elif comp <= -0.05:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
            
        records.append({
            "Review": text,
            "pos": round(scores["pos"], 3),
            "neu": round(scores["neu"], 3),
            "neg": round(scores["neg"], 3),
            "compound": round(comp, 3),
            "sentiment": sentiment
        })
        
    df_results = pd.DataFrame(records)
    
    if df_results.empty:
        return {
            "df_results": df_results,
            "pos_pct": 0.0, "neu_pct": 0.0, "neg_pct": 0.0,
            "pos_count": 0, "neu_count": 0, "neg_count": 0,
            "most_positive": {"text": "No reviews found.", "score": 0.0},
            "most_negative": {"text": "No reviews found.", "score": 0.0},
            "sentiment_by_model": {}
        }
        
    # Calculate stats
    total = len(df_results)
    pos_count = int(np.sum(df_results["sentiment"] == "Positive"))
    neu_count = int(np.sum(df_results["sentiment"] == "Neutral"))
    neg_count = int(np.sum(df_results["sentiment"] == "Negative"))
    
    pos_pct = round((pos_count / total) * 100, 2)
    neu_pct = round((neu_count / total) * 100, 2)
    neg_pct = round((neg_count / total) * 100, 2)
    
    # Locate extreme reviews
    sorted_by_compound = df_results.sort_values(by="compound")
    most_neg_row = sorted_by_compound.iloc[0]
    most_pos_row = sorted_by_compound.iloc[-1]
    
    most_positive = {
        "text": most_pos_row["Review"],
        "score": most_pos_row["compound"]
    }
    most_negative = {
        "text": most_neg_row["Review"],
        "score": most_neg_row["compound"]
    }
    
    # Model specific sentiment
    models = ["ChatGPT", "Claude", "Gemini", "Llama"]
    sentiment_by_model = {}
    for m in models:
        m_reviews = df_results[df_results["Review"].str.lower().str.contains(m.lower())]
        if not m_reviews.empty:
            sentiment_by_model[m] = {
                "average_compound": round(float(m_reviews["compound"].mean()), 3),
                "Positive": int(np.sum(m_reviews["sentiment"] == "Positive")),
                "Neutral": int(np.sum(m_reviews["sentiment"] == "Neutral")),
                "Negative": int(np.sum(m_reviews["sentiment"] == "Negative"))
            }
            
    return {
        "df_results": df_results,
        "pos_pct": pos_pct,
        "neu_pct": neu_pct,
        "neg_pct": neg_pct,
        "pos_count": pos_count,
        "neu_count": neu_count,
        "neg_count": neg_count,
        "most_positive": most_positive,
        "most_negative": most_negative,
        "sentiment_by_model": sentiment_by_model
    }
