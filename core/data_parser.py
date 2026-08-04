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
        
    with open(file_path, "r", encoding="utf-8") as f:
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
            prompt_match = re.search(r'Prompt:\s*(.*?)\s*(?=Response:)', block, re.DOTALL)
            response_match = re.search(r'Response:\s*(.*?)\s*(?=Winner:)', block, re.DOTALL)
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
