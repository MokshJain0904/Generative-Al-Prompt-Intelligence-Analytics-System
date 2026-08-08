"""
Prompt Navigation Board Engine for GenAI Prompt Intelligence & Analytics System.
Categorizes prompt records, identifies top-performing AI models for each domain,
and collects top winning prompts per model (ChatGPT, Claude, Gemini, Llama).
"""
import pandas as pd
import numpy as np

def categorize_prompt(prompt_text):
    """
    Categorizes a prompt into granular domain categories.
    
    Args:
        prompt_text (str): Prompt string.
        
    Returns:
        str: Category name
    """
    text = str(prompt_text).lower()
    
    web_kw = {"html", "css", "javascript", "react", "vue", "frontend", "web", "firefox", "extension", "browser", "ui", "dom", "tailwind", "component"}
    python_kw = {"python", "pandas", "numpy", "dataframe", "sql", "asyncio", "scraper", "regex", "fastapi", "django", "flask", "csv", "pip", "jupyter"}
    sys_kw = {"linux", "bash", "shell", "docker", "terminal", "git", "ubuntu", "server", "ssh", "command", "deploy", "nginx", "cron"}
    math_kw = {"math", "calculate", "equation", "solve", "probability", "matrix", "proof", "logic", "formula", "statistic", "integral", "derivative", "geometry", "algebra", "number", "elo rating"}
    creative_kw = {"poem", "story", "creative", "dialogue", "haiku", "novel", "speech", "screenplay", "compose", "write an intro", "draft", "essay", "lyrics", "fiction", "character", "rhyme", "plot"}
    business_kw = {"email", "resume", "cover letter", "business", "proposal", "marketing", "interview", "strategy", "job", "article", "seo", "manufacturer", "supplier"}
    explanation_kw = {"explain", "why", "how does", "theory", "concept", "what is", "understand", "difference between", "role of", "significance", "overview", "definition", "compare", "contrast", "summary", "analyze", "mechanism"}
    
    if any(kw in text for kw in web_kw):
        return "Frontend & Web Dev"
    if any(kw in text for kw in python_kw):
        return "Python & Data Science"
    if any(kw in text for kw in sys_kw):
        return "Systems & Linux"
    if any(kw in text for kw in math_kw):
        return "Math & Logic"
    if any(kw in text for kw in creative_kw):
        return "Creative & Writing"
    if any(kw in text for kw in business_kw):
        return "Business & Communication"
    if any(kw in text for kw in explanation_kw):
        return "Reasoning & Science"
        
    return "General Queries"

def get_category_navigation_board(df_records):
    """
    Aggregates prompts by category, determines win counts for ALL models,
    and extracts top 3 winning prompts for EACH AI model (ChatGPT, Claude, Gemini, Llama).
    
    Args:
        df_records (pd.DataFrame): Dataset records dataframe.
        
    Returns:
        dict: Categorized navigation board structure
    """
    if df_records is None or df_records.empty:
        return {"categories": [], "summary": {}}
        
    comp_df = df_records[df_records["Type"] == "comparison"].copy().reset_index(drop=True)
    if comp_df.empty:
        return {"categories": [], "summary": {}}
        
    models = ["ChatGPT", "Claude", "Gemini", "Llama"]
    
    def clean_winner(w):
        w_clean = str(w).strip()
        if w_clean.lower() in ["tie", "none", "draw", ""]:
            return "Tie"
        for m in models:
            if m.lower() in w_clean.lower():
                return m
        return "Tie"
        
    comp_df["clean_winner"] = comp_df["Winner"].apply(clean_winner)
    comp_df["Category"] = comp_df["Prompt"].apply(categorize_prompt)
    
    category_names = [
        "Frontend & Web Dev",
        "Python & Data Science",
        "Systems & Linux",
        "Reasoning & Science",
        "Creative & Writing",
        "Math & Logic",
        "Business & Communication",
        "General Queries"
    ]
    
    board_categories = []
    
    for cat_name in category_names:
        cat_df = comp_df[comp_df["Category"] == cat_name]
        if cat_df.empty:
            continue
            
        total_prompts = len(cat_df)
        win_counts = cat_df["clean_winner"].value_counts()
        
        # Best overall model for this category
        non_tie_wins = win_counts.drop("Tie", errors="ignore")
        if not non_tie_wins.empty and non_tie_wins.max() > 0:
            best_model = non_tie_wins.idxmax()
            best_wins = int(non_tie_wins.max())
            win_rate = round((best_wins / total_prompts) * 100, 1)
        else:
            best_model = "ChatGPT"
            best_wins = 0
            win_rate = 0.0
            
        # Model breakdown dict for ALL models including Tie
        model_stats = {}
        for m in models + ["Tie"]:
            count = int(win_counts.get(m, 0))
            pct = round((count / total_prompts) * 100, 1)
            model_stats[m] = {"wins": count, "win_rate": pct}
            
        # Helper to extract top 3 prompts for a given filter
        def extract_top_prompts(sub_df, target_winner="All"):
            if sub_df.empty:
                return []
            sub_df = sub_df.copy()
            sub_df["prompt_len"] = sub_df["Prompt"].str.len()
            top_df = sub_df.sort_values(by="prompt_len", ascending=False).head(3)
            
            prompts_list = []
            for idx, row in top_df.iterrows():
                p_txt = str(row["Prompt"]).strip()
                r_txt = str(row["Response"]).strip() if "Response" in row and pd.notna(row["Response"]) else ""
                if len(r_txt) > 200:
                    r_txt = r_txt[:200] + "..."
                prompts_list.append({
                    "prompt": p_txt,
                    "response_snippet": r_txt,
                    "winner": row["clean_winner"],
                    "word_count": len(p_txt.split())
                })
            return prompts_list
            
        # Extract model-specific top prompts for each model
        model_prompts = {
            "Top Overall": extract_top_prompts(cat_df)
        }
        
        for m in models:
            m_df = cat_df[cat_df["clean_winner"] == m]
            if not m_df.empty:
                model_prompts[m] = extract_top_prompts(m_df, m)
            else:
                # If no specific wins for that model in this category, show fallback category prompts
                model_prompts[m] = extract_top_prompts(cat_df, m)
                
        board_categories.append({
            "category": cat_name,
            "total_prompts": total_prompts,
            "best_model": best_model,
            "best_win_rate": win_rate,
            "best_wins": best_wins,
            "model_breakdown": model_stats,
            "model_prompts": model_prompts
        })
        
    return {
        "categories": board_categories,
        "total_categories": len(board_categories),
        "total_comparison_prompts": len(comp_df)
    }
