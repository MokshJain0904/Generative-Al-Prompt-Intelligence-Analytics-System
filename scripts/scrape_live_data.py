#!/usr/bin/env python
"""
Standalone command-line script to run the Live Data Scraper & Collector.
Scrapes live LLM prompts, model comparison discussions, and user reviews from
Reddit & GitHub, and appends them to data/dataset.txt.
"""

import sys
import os

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.live_scraper import run_live_scraping_pipeline

def main():
    print("==================================================================")
    print("      LIVE WEB DATA SCRAPER & COLLECTOR FOR DMBI PROJECT         ")
    print("==================================================================")
    print("Connecting to live endpoints:")
    print("  1. Reddit Public JSON API (r/LocalLLaMA, r/ChatGPT, r/PromptEngineering, r/ClaudeAI)")
    print("  2. GitHub Open-Source Awesome ChatGPT Prompts Repository")
    print("------------------------------------------------------------------")
    
    result = run_live_scraping_pipeline()
    
    print("\n------------------------------------------------------------------")
    print(f"Status:  {result['status'].upper()}")
    print(f"Details: {result['message']}")
    print("==================================================================")

if __name__ == "__main__":
    main()
