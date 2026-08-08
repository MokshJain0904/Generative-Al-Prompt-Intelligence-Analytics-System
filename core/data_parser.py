"""
Data Parser Module for GenAI Prompt Intelligence & Analytics System.
Extracts structured prompts, responses, winner labels, and user reviews from the raw text blocks.
"""
import re
import os
import pandas as pd
import numpy as np

def parse_custom_dataset(file_path):
    """
    Parses a user-uploaded custom dataset file (CSV, JSON, or TXT format)
    and standardizes column names to ['Prompt', 'Response', 'Winner', 'Review', 'Type'].
    
    Args:
        file_path (str): Absolute path to the uploaded dataset file.
        
    Returns:
        pd.DataFrame: Parsed and schema-normalized dataframe.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Uploaded file not found at {file_path}")
        
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".csv":
        try:
            df = pd.read_csv(file_path)
        except Exception:
            df = pd.read_csv(file_path, encoding="latin1")
    elif ext == ".json":
        df = pd.read_json(file_path)
    else:
        # Default text block parsing
        df = parse_dataset(file_path)
        
    if df.empty:
        return pd.DataFrame(columns=["Prompt", "Response", "Winner", "Review", "Type"])
        
    # Column mapping dictionary
    col_map = {}
    for col in df.columns:
        c_lower = str(col).strip().lower()
        if c_lower in ["prompt", "text", "input", "user_prompt", "question", "content", "query"]:
            col_map[col] = "Prompt"
        elif c_lower in ["response", "answer", "output", "llm_response", "model_response"]:
            col_map[col] = "Response"
        elif c_lower in ["winner", "winning_model", "model_winner", "winner_model", "best_model", "label"]:
            col_map[col] = "Winner"
        elif c_lower in ["review", "feedback", "user_review", "comment", "user_feedback", "sentiment_text"]:
            col_map[col] = "Review"
        elif c_lower in ["type", "record_type", "kind", "category"]:
            col_map[col] = "Type"
            
    df = df.rename(columns=col_map)
    
    # Ensure mandatory columns exist
    for target_col in ["Prompt", "Response", "Winner", "Review", "Type"]:
        if target_col not in df.columns:
            df[target_col] = ""
            
    df["Prompt"] = df["Prompt"].fillna("").astype(str)
    df["Response"] = df["Response"].fillna("").astype(str)
    df["Winner"] = df["Winner"].fillna("").astype(str)
    df["Review"] = df["Review"].fillna("").astype(str)
    
    # Infers type if missing or empty
    def infer_type(row):
        t = str(row.get("Type", "")).strip().lower()
        if t in ["comparison", "review"]:
            return t
        if row["Review"] and not row["Prompt"]:
            return "review"
        return "comparison"
        
    df["Type"] = df.apply(infer_type, axis=1)
    
    return df[["Prompt", "Response", "Winner", "Review", "Type"]]

def parse_dataset(file_path):
    """
    Parses a text file with block delimiters into a pandas DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at {file_path}")
        
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
        
    blocks = re.split(r'-{10,}', content)
    records = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
            
        if "User Review:" in block:
            parts = re.split(r'User Review:\s*', block, maxsplit=1)
            if len(parts) > 1:
                review_text = parts[1].strip()
                records.append({
                    "Prompt": "", "Response": "", "Winner": "", "Review": review_text, "Type": "review"
                })
        elif "Prompt:" in block:
            prompt_match = re.search(r'Prompt:\s*(.*?)\s*(?=Response:)', block, re.DOTALL)
            response_match = re.search(r'Response:\s*(.*?)\s*(?=Winner:)', block, re.DOTALL)
            winner_match = re.search(r'Winner:\s*(.*)', block, re.DOTALL)
            
            prompt = prompt_match.group(1).strip() if prompt_match else ""
            response = response_match.group(1).strip() if response_match else ""
            winner = winner_match.group(1).strip() if winner_match else ""
            
            records.append({
                "Prompt": prompt, "Response": response, "Winner": winner, "Review": "", "Type": "comparison"
            })
            
    df = pd.DataFrame(records)
    if not df.empty:
        df["Prompt"] = df["Prompt"].fillna("")
        df["Response"] = df["Response"].fillna("")
        df["Winner"] = df["Winner"].fillna("")
        df["Review"] = df["Review"].fillna("")
        df["Type"] = df["Type"].fillna("comparison")
    else:
        df = pd.DataFrame(columns=["Prompt", "Response", "Winner", "Review", "Type"])
        
    return df
