"""
Classification Engine for GenAI Prompt Intelligence & Analytics System.
Trains MultinomialNB and RandomForestClassifier on TF-IDF vectors of prompts.
Classifies prompts by Winner or derived Category and evaluates metrics.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def derive_prompt_category(prompt_text):
    """
    Categorizes a prompt based on simple rule-based keyword matching.
    
    Args:
        prompt_text (str): Input prompt text.
        
    Returns:
        str: Derived category ('Coding', 'Explanation', 'Creative', 'General')
    """
    text = str(prompt_text).lower()
    
    coding_words = {"code", "python", "sql", "html", "css", "rust", "java", "function", "program", "regex", "api", "docker", "develop", "bug", "asyncio"}
    explanation_words = {"explain", "why", "how does", "theory", "concept", "what is", "understand", "difference between", "role of", "significance"}
    creative_words = {"poem", "story", "creative", "dialogue", "haiku", "novel", "speech", "screenplay", "compose", "write a intro", "draft a"}
    
    # Check overlaps
    for word in coding_words:
        if word in text:
            return "Coding"
    for word in explanation_words:
        if word in text:
            return "Explanation"
    for word in creative_words:
        if word in text:
            return "Creative"
            
    return "General"

def train_and_evaluate_classifiers(df, target_col="Winner", custom_stopwords=None):
    """
    Splits data into train/test, vectorize prompt text, train NB and RF models, 
    and evaluate performance metrics.
    
    Args:
        df (pd.DataFrame): Dataframe with clean comparison records.
        target_col (str): Target label column ('Winner' or 'Category').
        
    Returns:
        dict: Evaluation metrics, confusion matrices, feature importances, and sample predictions.
    """
    # Exclude empty rows and rows with empty/invalid targets
    # Clean the target column to make sure it doesn't contain whitespace or null values
    if target_col == "Category":
        df["Category"] = df["Prompt"].apply(derive_prompt_category)
        
    valid_df = df[
        (df["clean_text"].str.strip() != "") & 
        (df[target_col].notna()) & 
        (df[target_col].astype(str).str.strip() != "")
    ].copy()
    
    # Strip target values to avoid leading/trailing space mismatches
    valid_df[target_col] = valid_df[target_col].astype(str).str.strip()
        
    if len(valid_df) < 15:
        # Too little data to train
        return {"error": "Insufficient data to train machine learning models. Need at least 15 records."}
        
    X = valid_df["clean_text"]
    y = valid_df[target_col]
    
    # Split train/test
    stratify_y = None
    if len(y.unique()) > 1 and y.value_counts().min() >= 2:
        stratify_y = y
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=stratify_y)
    
    # Fit vectorizer
    stop_words_list = "english"
    if custom_stopwords:
        from nltk.corpus import stopwords
        try:
            stop_words_list = list(stopwords.words("english")) + custom_stopwords
        except Exception:
            stop_words_list = custom_stopwords
            
    vectorizer = TfidfVectorizer(max_features=500, stop_words=stop_words_list)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Class labels
    unique_labels = sorted(list(y.unique()))
    
    # --- 1. Train Multinomial Naive Bayes ---
    from sklearn.utils.class_weight import compute_sample_weight
    from sklearn.metrics import classification_report
    sample_weights = compute_sample_weight("balanced", y_train)
    
    nb_clf = MultinomialNB()
    nb_clf.fit(X_train_vec, y_train, sample_weight=sample_weights)
    y_pred_nb = nb_clf.predict(X_test_vec)
    
    # Metrics MNB
    acc_nb = accuracy_score(y_test, y_pred_nb)
    p_nb, r_nb, f_nb, _ = precision_recall_fscore_support(y_test, y_pred_nb, average="weighted", zero_division=0)
    cm_nb = confusion_matrix(y_test, y_pred_nb, labels=unique_labels)
    report_nb = classification_report(y_test, y_pred_nb, output_dict=True, zero_division=0)
    
    # --- 2. Train Random Forest Classifier ---
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf_clf.fit(X_train_vec, y_train)
    y_pred_rf = rf_clf.predict(X_test_vec)
    
    # Metrics RF
    acc_rf = accuracy_score(y_test, y_pred_rf)
    p_rf, r_rf, f_rf, _ = precision_recall_fscore_support(y_test, y_pred_rf, average="weighted", zero_division=0)
    cm_rf = confusion_matrix(y_test, y_pred_rf, labels=unique_labels)
    report_rf = classification_report(y_test, y_pred_rf, output_dict=True, zero_division=0)
    
    # Feature Importances (RF only)
    feature_names = vectorizer.get_feature_names_out()
    importances = rf_clf.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    
    rf_features = []
    for idx in indices:
        rf_features.append({
            "feature": feature_names[idx],
            "importance": float(importances[idx])
        })
        
    # Build sample predictions dataframe
    sample_size = min(10, len(X_test))
    indices_sample = np.random.choice(len(X_test), sample_size, replace=False)
    
    sample_predictions = []
    # Convert series to list
    X_test_list = X_test.tolist()
    y_test_list = y_test.tolist()
    
    # Get original prompt texts (not cleaned)
    orig_prompts = valid_df.loc[X_test.index, "Prompt"].tolist()
    
    for idx in indices_sample:
        sample_predictions.append({
            "Prompt": orig_prompts[idx][:100] + ("..." if len(orig_prompts[idx]) > 100 else ""),
            "Actual": y_test_list[idx],
            "NB_Predicted": y_pred_nb[idx],
            "RF_Predicted": y_pred_rf[idx]
        })
        
    return {
        "labels": unique_labels,
        "nb": {
            "model": nb_clf,
            "accuracy": float(acc_nb),
            "precision": float(p_nb),
            "recall": float(r_nb),
            "f1": float(f_nb),
            "confusion_matrix": cm_nb.tolist(),
            "classification_report": report_nb
        },
        "rf": {
            "model": rf_clf,
            "accuracy": float(acc_rf),
            "precision": float(p_rf),
            "recall": float(r_rf),
            "f1": float(f_rf),
            "confusion_matrix": cm_rf.tolist(),
            "feature_importances": rf_features,
            "classification_report": report_rf
        },
        "samples": sample_predictions,
        "target": target_col
    }
