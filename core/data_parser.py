"""
Data Parser Module for GenAI Prompt Intelligence & Analytics System.
Extracts structured prompts, responses, winner labels, and user reviews from the raw text blocks.
"""
import re
import os
import pandas as pd
import numpy as np

def parse_dataset(file_path):
    """
    Parses a text file with block delimiters into a pandas DataFrame.
    
    Supports two block types:
    1. Prompt/Response/Winner comparisons.
    2. User Review comments.
    
    Args:
        file_path (str): Absolute path to the dataset file.
        
    Returns:
        pd.DataFrame: Parsed dataframe with columns ['Prompt', 'Response', 'Winner', 'Review', 'Type']
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found at {file_path}")
        
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
        
    # Split by dashes delimiter (e.g. ---------------------)
    blocks = re.split(r'-{10,}', content)
    
    records = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
            
        if "User Review:" in block:
            # Review Block parsing
            parts = re.split(r'User Review:\s*', block, maxsplit=1)
            if len(parts) > 1:
                review_text = parts[1].strip()
                records.append({
                    "Prompt": "",
                    "Response": "",
                    "Winner": "",
                    "Review": review_text,
                    "Type": "review"
                })
        elif "Prompt:" in block:
            # Comparison Block parsing
            prompt_match = re.search(r'Prompt:\s*(.*?)\s*(?=Response:|$)', block, re.DOTALL)
            response_match = re.search(r'Response:\s*(.*?)\s*(?=Winner:|$)', block, re.DOTALL)
            winner_match = re.search(r'Winner:\s*(.*)', block, re.DOTALL)
            
            prompt = prompt_match.group(1).strip() if prompt_match else ""
            response = response_match.group(1).strip() if response_match else ""
            winner = winner_match.group(1).strip() if winner_match else ""
            
            records.append({
                "Prompt": prompt,
                "Response": response,
                "Winner": winner,
                "Review": "",
                "Type": "comparison"
            })
            
    # Fallback for simple line-by-line or paragraph text files without block headers
    if not records and content.strip():
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [line.strip() for line in content.splitlines() if line.strip()]
        for p in paragraphs:
            records.append({
                "Prompt": p,
                "Response": "",
                "Winner": "",
                "Review": "",
                "Type": "comparison"
            })
            
    df = pd.DataFrame(records)
    # Fill empty values with sensible defaults
    if not df.empty:
        df["Prompt"] = df["Prompt"].fillna("")
        df["Response"] = df["Response"].fillna("")
        df["Winner"] = df["Winner"].fillna("")
        df["Review"] = df["Review"].fillna("")
        df["Type"] = df["Type"].fillna("comparison")
    else:
        # Return empty dataframe with correct schema
        df = pd.DataFrame(columns=["Prompt", "Response", "Winner", "Review", "Type"])
        
    return df

def save_dataframe_to_dataset_txt(df, output_path):
    """
    Serializes a standardized records DataFrame into the dataset.txt block format.
    
    Args:
        df (pd.DataFrame): DataFrame with columns ['Prompt', 'Response', 'Winner', 'Review', 'Type']
        output_path (str): File destination path for saving dataset.txt.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    blocks = []
    
    for _, row in df.iterrows():
        rec_type = str(row.get("Type", "comparison")).lower()
        if rec_type == "review" or (row.get("Review") and not row.get("Prompt")):
            review_text = str(row.get("Review", "")).strip()
            if review_text:
                blocks.append(f"User Review:\n{review_text}")
        else:
            prompt = str(row.get("Prompt", "")).strip()
            response = str(row.get("Response", "")).strip()
            winner = str(row.get("Winner", "")).strip()
            if prompt or response or winner:
                blocks.append(f"Prompt:\n{prompt}\n\nResponse:\n{response}\n\nWinner:\n{winner}")
                
    separator = "\n\n" + "-" * 40 + "\n\n"
    content = separator.join(blocks)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
        
    return output_path

def parse_uploaded_dataset(file_path):
    """
    Reads an uploaded dataset file (.txt, .csv, .tsv, .json, .parquet, .xlsx),
    normalizes columns to standard schema ['Prompt', 'Response', 'Winner', 'Review', 'Type'],
    and returns the structured DataFrame.
    
    Args:
        file_path (str): Path to the uploaded file.
        
    Returns:
        pd.DataFrame: Structured records dataframe.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".txt":
        return parse_dataset(file_path)
        
    # Tabular file formats parsing
    if ext == ".csv":
        df_raw = pd.read_csv(file_path)
    elif ext == ".tsv":
        df_raw = pd.read_csv(file_path, sep="\t")
    elif ext in [".json", ".jsonl"]:
        lines = ext == ".jsonl"
        try:
            df_raw = pd.read_json(file_path, lines=lines)
        except Exception:
            df_raw = pd.read_json(file_path)
    elif ext == ".parquet":
        df_raw = pd.read_parquet(file_path)
    elif ext in [".xlsx", ".xls"]:
        df_raw = pd.read_excel(file_path)
    else:
        # Attempt standard CSV fallback
        df_raw = pd.read_csv(file_path)
        
    if df_raw.empty:
        return pd.DataFrame(columns=["Prompt", "Response", "Winner", "Review", "Type"])
        
    # Normalize column names for flexible matching
    cols = {str(c).strip(): c for c in df_raw.columns}
    cols_lower = {str(c).strip().lower(): c for c in df_raw.columns}
    
    # Helper to find first matching column
    def find_col(candidates):
        for c in candidates:
            if c in cols_lower:
                return cols_lower[c]
        return None
        
    col_prompt = find_col(["prompt", "prompts", "instruction", "instructions", "question", "questions", "user_prompt", "input", "text", "query", "queries", "content", "body", "message", "utterance", "user_input", "context", "description", "statement"])
    col_response = find_col(["response", "responses", "answer", "answers", "output", "outputs", "assistant_response", "model_response", "completion", "completions", "result", "results", "reply", "model_output", "generated_text"])
    col_winner = find_col(["winner", "winner_model", "choice", "label", "model_a_win", "selected_model", "best_model", "winning_model", "preference", "score"])
    col_review = find_col(["review", "reviews", "feedback", "comment", "comments", "user_review", "rating", "notes", "evaluation", "opinion"])
    col_type = find_col(["type", "record_type", "category", "kind"])
    
    # Smart Fallback: If no prompt or review column matched by header name, select the true text column (ignoring timestamps & IDs)
    if col_prompt is None and col_review is None:
        ignored_keywords = ["tstamp", "timestamp", "date", "time", "id", "uuid", "created", "updated", "index", "count", "year", "month", "day", "hour"]
        candidate_cols = [c for c in df_raw.columns if not any(k in str(c).lower() for k in ignored_keywords)]
        
        best_col = None
        max_avg_word_count = -1
        for col in (candidate_cols if candidate_cols else df_raw.columns):
            # Calculate average word count instead of character length
            word_counts = df_raw[col].astype(str).apply(lambda x: len(x.split()))
            avg_words = word_counts.mean()
            if avg_words > max_avg_word_count:
                max_avg_word_count = avg_words
                best_col = col
                
        if best_col is not None and max_avg_word_count > 0:
            col_prompt = best_col
    
    records = []
    for _, row in df_raw.iterrows():
        prompt = str(row[col_prompt]).strip() if col_prompt and pd.notna(row[col_prompt]) else ""
        response = str(row[col_response]).strip() if col_response and pd.notna(row[col_response]) else ""
        winner = str(row[col_winner]).strip() if col_winner and pd.notna(row[col_winner]) else ""
        review = str(row[col_review]).strip() if col_review and pd.notna(row[col_review]) else ""
        
        # Determine record type
        if col_type and pd.notna(row[col_type]):
            rec_type = str(row[col_type]).strip().lower()
        else:
            rec_type = "review" if review and not prompt else "comparison"
            
        # Ignore completely empty rows
        if not prompt and not response and not review:
            continue
            
        records.append({
            "Prompt": prompt,
            "Response": response,
            "Winner": winner,
            "Review": review,
            "Type": rec_type
        })
        
    df_result = pd.DataFrame(records)
    if df_result.empty:
        df_result = pd.DataFrame(columns=["Prompt", "Response", "Winner", "Review", "Type"])
    return df_result

