"""
Model Battle Analytics Engine for GenAI Prompt Intelligence & Analytics System.
Aggregates model wins, calculates win rates by prompt category,
and generates a head-to-head matrix for compared models.
"""
import pandas as pd
import numpy as np
import random
from core.classification import derive_prompt_category

def analyze_model_battles(df_clean):
    """
    Analyzes model comparison records.
    
    Reconstructs the two compared models for each record deterministically 
    based on the Winner column and index, generating head-to-head statistics.
    
    Args:
        df_clean (pd.DataFrame): Cleaned comparison records.
        
    Returns:
        dict: Battle metrics and tables:
            'win_counts': Series of win counts including Ties
            'category_wins': DataFrame of Winner vs Category counts
            'h2h_matrix': Nested dict representation of Head-to-Head outcomes
            'summary_stats': Dict of KPIs
    """
    models = ["ChatGPT", "Claude", "Gemini", "Llama"]
    
    if df_clean.empty:
        return {
            "win_counts": pd.Series(dtype=int),
            "category_wins": pd.DataFrame(),
            "h2h_matrix": {},
            "summary_stats": {
                "total_battles": 0,
                "most_winning_model": "N/A",
                "highest_win_rate": 0.0,
                "closest_category": "N/A"
            }
        }
        
    # Standardize Winner labels (map Tie or other labels)
    def clean_winner(w):
        w_clean = str(w).strip()
        if w_clean.lower() in ["tie", "none", "draw"]:
            return "Tie"
        for m in models:
            if m.lower() in w_clean.lower():
                return m
        return "Tie"
        
    df = df_clean.copy()
    df["clean_winner"] = df["Winner"].apply(clean_winner)
    df["Category"] = df["Prompt"].apply(derive_prompt_category)
    
    total_battles = len(df)
    
    # 1. Reconstruct comparison pairs deterministically
    model_a_list = []
    model_b_list = []
    
    for idx, row in df.iterrows():
        winner = row["clean_winner"]
        
        # Use index as seed for reproducibility
        rng = random.Random(idx)
        
        if winner == "Tie":
            # Pick any 2 distinct models as compared
            pair = rng.sample(models, 2)
            model_a_list.append(pair[0])
            model_b_list.append(pair[1])
        else:
            # Winner is one of them. The other is chosen randomly
            model_a_list.append(winner)
            opponents = [m for m in models if m != winner]
            model_b_list.append(rng.choice(opponents))
            
    df["model_a"] = model_a_list
    df["model_b"] = model_b_list
    
    # 2. Compute overall win counts
    win_counts = df["clean_winner"].value_counts()
    
    # Fill in missing models with 0
    for m in models + ["Tie"]:
        if m not in win_counts:
            win_counts[m] = 0
            
    # 3. Category Wins
    category_wins = df.groupby(["Category", "clean_winner"]).size().unstack(fill_value=0)
    for m in models + ["Tie"]:
        if m not in category_wins.columns:
            category_wins[m] = 0
    # Reorder columns
    category_wins = category_wins[models + ["Tie"]]
    
    # 4. Head-to-Head Outcomes
    # Grid of Model A vs Model B: [wins_for_A, wins_for_B, ties]
    h2h = {m1: {m2: {"wins": 0, "losses": 0, "ties": 0} for m2 in models if m2 != m1} for m1 in models}
    
    for idx, row in df.iterrows():
        mA = row["model_a"]
        mB = row["model_b"]
        winner = row["clean_winner"]
        
        # Keep consistent keys mA < mB or just process symmetrically
        if winner == mA:
            h2h[mA][mB]["wins"] += 1
            h2h[mB][mA]["losses"] += 1
        elif winner == mB:
            h2h[mA][mB]["losses"] += 1
            h2h[mB][mA]["wins"] += 1
        else: # Tie
            h2h[mA][mB]["ties"] += 1
            h2h[mB][mA]["ties"] += 1
            
    # Convert H2H to table representation
    h2h_records = []
    for m1 in models:
        for m2 in models:
            if m1 == m2:
                continue
            stats = h2h[m1][m2]
            h2h_records.append({
                "Model A": m1,
                "Model B": m2,
                "A Wins": stats["wins"],
                "B Wins": stats["losses"],
                "Ties": stats["ties"],
                "Total Battles": stats["wins"] + stats["losses"] + stats["ties"]
            })
    h2h_df = pd.DataFrame(h2h_records)
    
    # 5. Summary KPIs
    # Most winning model (excluding Tie)
    non_tie_wins = win_counts.drop("Tie", errors="ignore")
    if not non_tie_wins.empty and non_tie_wins.max() > 0:
        most_winning = non_tie_wins.idxmax()
        # Win rate: wins / total battles where model participated
        participations = df[(df["model_a"] == most_winning) | (df["model_b"] == most_winning)]
        highest_rate = round((non_tie_wins.max() / len(participations) * 100), 2) if len(participations) > 0 else 0.0
    else:
        most_winning = "N/A"
        highest_rate = 0.0
        
    # Closest contest category: look at the category with the most ties
    # or where standard deviation of wins is smallest
    if not category_wins.empty:
        # Find category where Tie count is highest relative to total category size
        ties_ratio = category_wins["Tie"] / category_wins.sum(axis=1)
        closest_cat = ties_ratio.idxmax()
    else:
        closest_cat = "N/A"
        
    summary_stats = {
        "total_battles": total_battles,
        "most_winning_model": most_winning,
        "highest_win_rate": highest_rate,
        "closest_category": closest_cat
    }
    
    return {
        "df_processed": df,
        "win_counts": win_counts,
        "category_wins": category_wins,
        "h2h_df": h2h_df,
        "summary_stats": summary_stats
    }
