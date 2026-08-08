"""
Natural Language Generation (NLG) Insight Generator for GenAI Prompt Intelligence.
Creates plain-English, non-technical executive summaries and insights
across all data mining and machine learning modules.
"""

def generate_executive_briefing(state):
    """
    Generates a top-level Executive Briefing summarizing key insights across all modules
    in plain, non-technical language.
    """
    if state is None or state.df_records is None or state.df_records.empty:
        return "No data records loaded. Click '📁 Upload Custom Dataset' to load your custom database file!"
        
    total_records = len(state.df_records)
    comp_df = state.df_records[state.df_records["Type"] == "comparison"]
    rev_df = state.df_records[state.df_records["Type"] == "review"]
    
    briefing = (
        f"📊 **Executive AI Briefing**: System analyzed **{total_records} total dataset items** "
        f"({len(comp_df)} head-to-head prompt comparisons and {len(rev_df)} user feedback reviews).\n\n"
    )
    
    # 1. Battle Leader
    model_battle_results = getattr(state, "model_battle_results", None) or (state.cache.get("battle") if hasattr(state, "cache") else None)
    if model_battle_results and "summary_stats" in model_battle_results:
        stats = model_battle_results["summary_stats"]
        leader = stats.get("most_winning_model", "ChatGPT")
        win_rate = stats.get("highest_win_rate", 0.0)
        briefing += f"🏆 **Top Performing Model**: **{leader}** leads the arena with a **{win_rate}% win rate** in direct user comparisons.\n\n"
    
    # 2. Topic / Theme Overview
    topic_results = getattr(state, "topic_results", None) or (state.cache.get("lda") if hasattr(state, "cache") else None)
    if topic_results and "topics" in topic_results:
        doc_topic = topic_results.get("doc_topic_df")
        if doc_topic is not None and not doc_topic.empty:
            dominant = doc_topic["Dominant_Topic"].value_counts().idxmax()
            briefing += f"💡 **Primary Prompt Category**: The dataset is heavily focused on **{dominant}** (coding, reasoning, & creative tasks).\n\n"
            
    # 3. User Sentiment
    sentiment_results = getattr(state, "sentiment_results", None) or (state.cache.get("sentiment") if hasattr(state, "cache") else None)
    if sentiment_results and "pos_pct" in sentiment_results:
        pos = sentiment_results.get("pos_pct", 0.0)
        briefing += f"😊 **Community Sentiment**: Overall user feedback is **{pos}% Positive**, indicating high satisfaction with top LLM outputs."
        
    return briefing

def generate_battle_insights(battle_results):
    """Generates battle analytics insights in plain English."""
    stats = battle_results.get("summary_stats", {})
    win_counts = battle_results.get("win_counts")
    
    if not stats or stats.get("total_battles", 0) == 0:
        return "No model comparison records are currently loaded for evaluation."
        
    most_winning = stats.get("most_winning_model", "N/A")
    win_rate = stats.get("highest_win_rate", 0.0)
    closest_cat = stats.get("closest_category", "N/A")
    
    non_tie_wins = win_counts.drop(["Tie", most_winning], errors="ignore") if win_counts is not None else None
    runner_up = non_tie_wins.idxmax() if non_tie_wins is not None and not non_tie_wins.empty and non_tie_wins.max() > 0 else "None"
    
    insight = (
        f"**Plain-English Summary**: **{most_winning}** emerges as the overall winner with a **{win_rate}% win rate**. "
    )
    if runner_up != "None":
        insight += f"The closest competing model is **{runner_up}**."
    else:
        insight += "There is a strong performance gap between the top model and competitors."
        
    insight += (
        f"\n• **Key Finding**: In **{closest_cat}** prompts, performance is highly competitive with frequent ties, "
        f"meaning both top models perform equally well in this category."
    )
    return insight

def generate_sentiment_insights(sentiment_results):
    """Generates sentiment insights from review analysis."""
    df_res = sentiment_results.get("df_results")
    if df_res is None or df_res.empty:
        return "No user reviews have been analyzed yet."
        
    pos_pct = sentiment_results.get("pos_pct", 0.0)
    neu_pct = sentiment_results.get("neu_pct", 0.0)
    neg_pct = sentiment_results.get("neg_pct", 0.0)
    
    sentiment_by_model = sentiment_results.get("sentiment_by_model", {})
    
    insight = (
        f"**Plain-English Summary**: Out of all analyzed user feedback, **{pos_pct}% is Positive**, "
        f"**{neu_pct}% is Neutral**, and **{neg_pct}% is Negative**."
    )
    
    if sentiment_by_model:
        best_model = max(sentiment_by_model.keys(), key=lambda m: sentiment_by_model[m].get("average_compound", -1.0))
        best_score = round(sentiment_by_model[best_model].get("average_compound", 0.0), 2)
        insight += (
            f"\n• **Model Highlight**: **{best_model}** received the highest user satisfaction rating "
            f"with a sentiment compound score of **+{best_score}**."
        )
    return insight

def generate_topic_insights(topic_results):
    """Generates topic modeling insights in plain English."""
    doc_topic_df = topic_results.get("doc_topic_df")
    topics = topic_results.get("topics")
    
    if doc_topic_df is None or doc_topic_df.empty or not topics:
        return "Topic classification has not been computed yet."
        
    topic_sizes = doc_topic_df["Dominant_Topic"].value_counts()
    dominant_topic_name = topic_sizes.idxmax()
    dominant_topic_pct = round((topic_sizes.max() / len(doc_topic_df)) * 100, 1)
    
    topic_num = int(dominant_topic_name.split("#")[1]) - 1
    top_words = ", ".join([w[0] for w in topics[topic_num]["keywords"][:4]])
    
    insight = (
        f"**Plain-English Summary**: Automatic topic discovery reveals that **{dominant_topic_name}** "
        f"is the largest category, accounting for **{dominant_topic_pct}%** of all user requests. "
        f"\n• **Key Keywords in this Category**: *{top_words}*."
    )
    return insight

def generate_association_insights(assoc_results):
    """Generates association rules insights in plain English."""
    rules = assoc_results.get("rules")
    if rules is None or rules.empty:
        return "No frequent word association patterns were found at current thresholds."
        
    highest_lift_rule = rules.sort_values(by="lift", ascending=False).iloc[0]
    ant = highest_lift_rule["antecedents"]
    cons = highest_lift_rule["consequents"]
    conf = round(highest_lift_rule["confidence"] * 100, 1)
    
    insight = (
        f"**Plain-English Summary**: When users type **[{ant}]** in a prompt, there is a **{conf}% probability** "
        f"that they will also include **[{cons}]**. "
        f"\n• **Business Application**: This pattern helps auto-complete prompts and optimize LLM system instructions."
    )
    return insight

def generate_clustering_insights(cluster_results):
    """Generates clustering insights in plain English."""
    if cluster_results is None or "k_selected" not in cluster_results:
        return "Clustering map has not been computed yet."
        
    k = cluster_results.get("k_selected", 3)
    insight = (
        f"**Plain-English Summary**: The AI visualizer grouped all prompts into **{k} distinct natural clusters** "
        f"based on word similarity. Prompts close together on the map share similar themes and difficulty."
    )
    return insight

def generate_classification_insights(class_results):
    """Generates classification model insights in plain English."""
    if class_results is None or "metrics" not in class_results:
        return "Model prediction engine has not been evaluated yet."
        
    rf_acc = round(class_results["metrics"].get("rf_accuracy", 0.0) * 100, 1)
    nb_acc = round(class_results["metrics"].get("nb_accuracy", 0.0) * 100, 1)
    best_acc = max(rf_acc, nb_acc)
    best_model = "Random Forest" if rf_acc >= nb_acc else "Naive Bayes"
    
    insight = (
        f"**Plain-English Summary**: The Predictive Engine can predict which LLM will win a prompt comparison "
        f"with **{best_acc}% accuracy** using the **{best_model}** model. "
        f"\n• **Usage**: Enter any new prompt below to see which LLM is predicted to win!"
    )
    return insight

def generate_similarity_insights(sim_results):
    """Generates semantic similarity insights in plain English."""
    if sim_results is None or "matrix" not in sim_results:
        return "Similarity matrix has not been computed yet."
        
    insight = (
        "**Plain-English Summary**: Cosine Similarity measures how closely related two prompts are in meaning (0% to 100%). "
        "\n• **Use Case**: Used to identify duplicate prompts, find similar user questions, and cache LLM responses."
    )
    return insight

def generate_keyword_insights(df_words):
    """Generates keyword/TF-IDF insights in plain English."""
    if df_words is None or df_words.empty:
        return "No keywords have been analyzed yet."
        
    top_3 = df_words.head(3)
    words_list = top_3["word"].tolist()
    
    insight = (
        f"**Plain-English Summary**: The most significant words defining this dataset are **{', '.join(words_list)}**. "
        f"These terms carry the highest weight in classifying user intents."
    )
    return insight

def generate_ngram_insights(ngram_compare_df):
    """Generates n-gram comparison insights in plain English."""
    if ngram_compare_df is None or ngram_compare_df.empty:
        return "No n-gram comparisons have been generated yet."
        
    try:
        top_p = ngram_compare_df.sort_values(by="Prompt Frequency", ascending=False).iloc[0]
        top_r = ngram_compare_df.sort_values(by="Review Frequency", ascending=False).iloc[0]
        
        insight = (
            f"**Plain-English Summary**: User prompts most frequently use the phrase **'{top_p['ngram']}'**, "
            f"whereas user feedback comments focus on **'{top_r['ngram']}'**."
        )
    except Exception:
        insight = "N-Gram analysis highlights differences in frequent phrasing distributions between user prompts and system reviews."
    return insight
