"""
Natural Language Generation (NLG) Insight Generator for GenAI Prompt Intelligence.
Creates templated insights from computed metrics across all analytics modules.
"""

def generate_battle_insights(battle_results):
    """Generates battle analytics insights."""
    stats = battle_results.get("summary_stats", {})
    win_counts = battle_results.get("win_counts")
    
    if not stats or stats.get("total_battles", 0) == 0:
        return "No battle comparison records are currently loaded for analysis."
        
    most_winning = stats.get("most_winning_model", "N/A")
    win_rate = stats.get("highest_win_rate", 0.0)
    closest_cat = stats.get("closest_category", "N/A")
    
    # Second place model
    non_tie_wins = win_counts.drop(["Tie", most_winning], errors="ignore")
    runner_up = non_tie_wins.idxmax() if not non_tie_wins.empty and non_tie_wins.max() > 0 else "None"
    
    insight = (
        f"Model Battle Analytics shows that **{most_winning}** is the leading model, "
        f"securing a win rate of **{win_rate}%** in head-to-head battles. "
    )
    if runner_up != "None":
        insight += f"The primary competitor in the arena is **{runner_up}**."
    else:
        insight += "There is a significant gap between the leader and other models."
        
    insight += (
        f"\nThe closest contest category is **{closest_cat}**, where models frequently tie, "
        f"showing overlapping capabilities."
    )
    return insight

def generate_sentiment_insights(sentiment_results):
    """Generates sentiment insights from review analysis."""
    df_res = sentiment_results.get("df_results")
    if df_res is None or df_res.empty:
        return "No reviews have been analyzed yet; please load review records to view sentiment insights."
        
    pos_pct = sentiment_results.get("pos_pct", 0.0)
    neu_pct = sentiment_results.get("neu_pct", 0.0)
    neg_pct = sentiment_results.get("neg_pct", 0.0)
    
    sentiment_by_model = sentiment_results.get("sentiment_by_model", {})
    
    insight = (
        f"Overall user review sentiment is primarily **{pos_pct}% Positive**, "
        f"**{neu_pct}% Neutral**, and **{neg_pct}% Negative**."
    )
    
    if sentiment_by_model:
        # Find highest compound model
        best_model = max(sentiment_by_model.keys(), key=lambda m: sentiment_by_model[m].get("average_compound", -1.0))
        best_score = sentiment_by_model[best_model].get("average_compound", 0.0)
        insight += (
            f"\nAmong models, reviews mentioning **{best_model}** received the highest "
            f"average sentiment rating (Compound score: **{best_score}**)."
        )
    return insight

def generate_topic_insights(topic_results):
    """Generates topic modeling insights."""
    doc_topic_df = topic_results.get("doc_topic_df")
    topics = topic_results.get("topics")
    
    if doc_topic_df is None or doc_topic_df.empty or not topics:
        return "Topic modeling has not been run or did not return results."
        
    # Get topic distribution sizes
    topic_sizes = doc_topic_df["Dominant_Topic"].value_counts()
    dominant_topic_name = topic_sizes.idxmax()
    dominant_topic_pct = round((topic_sizes.max() / len(doc_topic_df)) * 100, 1)
    
    # Map name "Topic #X" to index X-1
    topic_num = int(dominant_topic_name.split("#")[1]) - 1
    top_words = ", ".join([w[0] for w in topics[topic_num]["keywords"][:4]])
    
    insight = (
        f"The most dominant topic is **{dominant_topic_name}**, representing **{dominant_topic_pct}%** of all prompts. "
        f"The primary keywords for this topic are: *{top_words}*."
    )
    return insight

def generate_association_insights(assoc_results):
    """Generates association rules insights."""
    rules = assoc_results.get("rules")
    if rules is None or rules.empty:
        return "No significant word association rules were discovered at the current support and confidence thresholds."
        
    # Find rule with highest lift
    highest_lift_rule = rules.sort_values(by="lift", ascending=False).iloc[0]
    ant = highest_lift_rule["antecedents"]
    cons = highest_lift_rule["consequents"]
    lift = highest_lift_rule["lift"]
    conf = round(highest_lift_rule["confidence"] * 100, 1)
    
    insight = (
        f"Association analysis revealed that prompts containing **[{ant}]** are highly likely to also contain "
        f"**[{cons}]** (Confidence: **{conf}%**, Lift: **{lift}**)."
    )
    return insight

def generate_keyword_insights(df_words):
    """Generates keyword/TF-IDF insights."""
    if df_words is None or df_words.empty:
        return "No keywords have been analyzed yet."
        
    # Get top 3 words
    top_3 = df_words.head(3)
    words_list = top_3["word"].tolist()
    
    # Analyze coding terms
    coding_words = {"python", "code", "function", "sql", "write", "programming", "javascript", "rust", "c", "java", "css", "html", "array"}
    creative_words = {"poem", "story", "novel", "write", "creative", "fiction", "recipe", "song", "metaphor", "dialogue"}
    
    has_creative = any(w in creative_words for w in words_list)
    
    # Count how many of top 50 are coding words
    top_50 = df_words.head(50)["word"].tolist()
    coding_count = sum(1 for w in top_50 if w in coding_words)
    coding_pct = int((coding_count / len(top_50)) * 100) if len(top_50) > 0 else 0
    
    if coding_count >= 3:
        insight = (
            f"Keyword Analysis (TF-IDF) shows that coding and developer-assistance terms (like *{', '.join(words_list[:3])}*) "
            f"represent approximately **{coding_pct}%** of the key terms, suggesting this is primarily "
            f"a developer-assistance dataset."
        )
    elif has_creative:
        insight = (
            f"Keyword Analysis (TF-IDF) shows that creative writing and language tasks (like *{', '.join(words_list[:3])}*) "
            f"are prominent key terms, indicating a significant amount of user interest in content generation."
        )
    else:
        insight = (
            f"Keyword Analysis (TF-IDF) highlights *{', '.join(words_list[:3])}* as the most distinctive terms "
            f"across prompts, serving as the most informative anchors for classifying prompt tasks."
        )
    return insight

def generate_ngram_insights(ngram_compare_df):
    """Generates n-gram comparison insights."""
    if ngram_compare_df is None or ngram_compare_df.empty:
        return "No n-gram comparisons have been generated yet."
        
    try:
        # Find the top bigram in prompts vs reviews
        top_p = ngram_compare_df.sort_values(by="Prompt Frequency", ascending=False).iloc[0]
        top_r = ngram_compare_df.sort_values(by="Review Frequency", ascending=False).iloc[0]
        
        p_word = top_p["ngram"]
        r_word = top_r["ngram"]
        
        insight = (
            f"N-Gram analysis shows that the most frequent phrase sequence in user prompts is "
            f"**'{p_word}'**, while user review comments focus heavily on **'{r_word}'**, "
            f"demonstrating how user prompts differ from evaluative comments."
        )
    except Exception:
        insight = "N-Gram analysis highlights differences in frequent phrasing distributions between user prompts and system reviews."
    return insight

def generate_dataset_overview_insights(df_records, df_clean=None):
    """
    Extracts comprehensive overview statistics, topic domain classification,
    and executive insights from an uploaded or loaded dataset.
    
    Args:
        df_records (pd.DataFrame): Raw records DataFrame.
        df_clean (pd.DataFrame, optional): Preprocessed DataFrame.
        
    Returns:
        dict: Detailed statistics dictionary including natural language executive summary.
    """
    if df_records is None or df_records.empty:
        return {
            "total_records": 0,
            "prompts_count": 0,
            "reviews_count": 0,
            "avg_prompt_len": 0.0,
            "vocab_size": 0,
            "topic_domain": "No Dataset Loaded",
            "top_keywords": [],
            "top_winner": "N/A",
            "executive_summary": "No dataset is currently loaded. Please upload a dataset file to generate insights."
        }
        
    total_records = len(df_records)
    df_comp = df_records[df_records["Type"] == "comparison"]
    df_rev = df_records[df_records["Type"] == "review"]
    
    prompts_count = len(df_comp)
    reviews_count = len(df_rev)
    
    # Calculate average prompt word length
    avg_prompt_len = 0.0
    if prompts_count > 0:
        lens = df_comp["Prompt"].astype(str).apply(lambda x: len(x.split()))
        avg_prompt_len = round(float(lens.mean()), 1)
        
    # Vocab size & top keywords
    all_tokens = []
    if df_clean is not None and "clean_text" in df_clean.columns and not df_clean.empty:
        for text in df_clean["clean_text"].dropna():
            all_tokens.extend(str(text).split())
    else:
        for p in df_comp["Prompt"].dropna():
            all_tokens.extend([w.lower().strip(".,!?()[]\"'") for w in str(p).split() if len(w) > 2])
            
    vocab_size = len(set(all_tokens))
    
    # Keyword frequencies
    from collections import Counter
    counts = Counter(all_tokens)
    # Exclude basic common stop words
    basic_stops = {"the", "and", "that", "this", "for", "with", "you", "are", "have", "not", "what", "how", "can", "your", "from", "will", "would", "about", "there", "their"}
    filtered_counts = Counter({w: c for w, c in counts.items() if w not in basic_stops and len(w) > 2})
    top_keywords = [w for w, _ in filtered_counts.most_common(8)]
    
    # Topic domain detection based on keywords vocabulary
    top_20_words = set([w for w, _ in filtered_counts.most_common(30)])
    coding_terms = {"code", "python", "function", "sql", "write", "bug", "error", "script", "api", "array", "javascript", "class", "def", "return"}
    creative_terms = {"story", "poem", "essay", "novel", "write", "fiction", "recipe", "dialogue", "creative", "character", "song"}
    math_terms = {"calculate", "equation", "solve", "math", "proof", "logic", "number", "matrix", "derivative", "integral"}
    
    coding_overlap = len(top_20_words.intersection(coding_terms))
    creative_overlap = len(top_20_words.intersection(creative_terms))
    math_overlap = len(top_20_words.intersection(math_terms))
    
    if coding_overlap >= 2:
        topic_domain = "Software Engineering & Coding"
    elif creative_overlap >= 2:
        topic_domain = "Creative Content & Narrative Writing"
    elif math_overlap >= 2:
        topic_domain = "Mathematics & Analytical Reasoning"
    else:
        topic_domain = "General Conversational & Multi-domain QA"
        
    # Winner model distribution
    top_winner = "N/A"
    winner_share_str = ""
    if prompts_count > 0 and "Winner" in df_comp.columns:
        valid_winners = df_comp["Winner"].astype(str).str.strip()
        valid_winners = valid_winners[valid_winners != ""]
        if not valid_winners.empty:
            w_counts = valid_winners.value_counts()
            top_winner = w_counts.idxmax()
            top_share = round((w_counts.max() / len(valid_winners)) * 100, 1)
            winner_share_str = f"**{top_winner}** leads model comparisons with **{top_share}%** win share."
            
    kw_str = ", ".join([f"*{w}*" for w in top_keywords[:4]]) if top_keywords else "N/A"
    
    # Build Executive Summary text
    summary_parts = [
        f"The uploaded dataset contains **{total_records:,} total records** ({prompts_count:,} model prompts, {reviews_count:,} user reviews).",
        f"**Topic Domain Classification**: Classified as **{topic_domain}** based on prominent terms ({kw_str}).",
        f"Prompts average **{avg_prompt_len} words** with a unique vocabulary of **{vocab_size:,} distinct tokens**."
    ]
    if winner_share_str:
        summary_parts.append(winner_share_str)
        
    executive_summary = "\n\n".join(summary_parts)
    
    return {
        "total_records": total_records,
        "prompts_count": prompts_count,
        "reviews_count": reviews_count,
        "avg_prompt_len": avg_prompt_len,
        "vocab_size": vocab_size,
        "topic_domain": topic_domain,
        "top_keywords": top_keywords,
        "top_winner": top_winner,
        "executive_summary": executive_summary
    }

