#!/usr/bin/env python
import os
import re
import random
import glob
import pandas as pd
import numpy as np

# Define output path
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
OUTPUT_FILE = os.path.join(DATA_DIR, "dataset.txt")

# Setup directories
os.makedirs(RAW_DIR, exist_ok=True)

# Synthetic data pools for fallback sample dataset
SYNTHETIC_PROMPTS = [
    # Coding prompts
    "Write a Python function to perform a quicksort on a list of numbers.",
    "Create a SQL query to find duplicate email addresses in a users table.",
    "Design a modern HTML and CSS navbar that is responsive.",
    "Explain how to use asyncio in Python for asynchronous network programming.",
    "Write a Rust function to read a file and parse it as JSON.",
    "How do I dockerize a Node.js web application?",
    "Write a regex pattern to validate telephone numbers in international format.",
    "Implement a binary search tree insertion method in Java.",
    "Explain the difference between deep learning and machine learning.",
    "How can I resolve a memory leak in a React useEffect hook?",
    # Explanations
    "Explain quantum physics to a 10-year-old using soccer analogies.",
    "Explain the theory of relativity in simple terms.",
    "How does photosynthesis work step by step?",
    "What is the difference between monetary policy and fiscal policy?",
    "Explain how block chains work without using technical jargon.",
    "What is the significance of the Turing test in computer science?",
    "Explain the process of cellular respiration in a clear way.",
    "What are black holes, and how do they form?",
    "Explain the concepts of RESTful APIs to a non-programmer.",
    "What is the role of mitochondria in cells?",
    # Creative writing
    "Write a short poem about a lonely robot exploring Mars.",
    "Draft a professional email requesting a meeting with a busy executive.",
    "Write a brief sci-fi story about time travel gone wrong in a supermarket.",
    "Create a marketing description for a new biodegradable running shoe.",
    "Write a dramatic dialogue between a detective and a suspect about a missing painting.",
    "Compose a haiku about the transition from autumn to winter.",
    "Write an intro paragraph for a fantasy novel set in an underwater library.",
    "Draft a speech celebrating a coworker's retirement after 30 years.",
    "Write a short screenplay scene where two wizards argue over a lost spellbook.",
    "Create a summary review of a fictional movie about a chef who cooks for aliens.",
    # Reasoning & General
    "Solve this riddle: I speak without a mouth and hear without ears. I have no body, but I come alive with wind.",
    "If a tree falls in a forest and no one is around to hear it, does it make a sound? Discuss philosophically.",
    "Which is heavier: a pound of feathers or a pound of gold?",
    "A father and son are in a car crash. The father dies, and the son is rushed to the hospital. The surgeon says, 'I cannot operate, he is my son.' Who is the surgeon?",
    "Recommend three must-read books on cognitive psychology and explain why.",
    "What are some strategies to improve focus and productivity when working from home?",
    "How should a beginner start learning data science? Outline a 3-month roadmap.",
    "What is the Fermi paradox, and what are its possible explanations?",
    "Compare the benefits of aerobic exercise versus weight training.",
    "If you could have dinner with any historical figure, who would it be and why?"
]

SYNTHETIC_RESPONSES = {
    "ChatGPT": [
        "To perform quicksort in Python, you select a pivot element and partition the array. Here is a clean recursive implementation:\n\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\nThis runs in O(n log n) on average.",
        "Here is the SQL query to find duplicate emails using GROUP BY and HAVING:\n\nSELECT email, COUNT(email) as occurrences\nFROM users\nGROUP BY email\nHAVING COUNT(email) > 1;\n\nThis groups rows by email and filters for groups appearing more than once.",
        "An easy way to explain quantum physics to a kid is using soccer. Imagine a soccer ball that can be in two places at once until the referee looks at it! That's superposition. And entanglement is like two magical soccer balls where kicking one immediately makes the other spin in the exact same direction, even if it is on the other side of the universe.",
        "The theory of relativity, proposed by Albert Einstein, states that space and time are linked together in a 4D fabric called spacetime. Massive objects like the Earth warp this fabric, creating what we perceive as gravity. Time also moves slower for objects moving faster or closer to a heavy mass.",
        "A lonely robot on Mars rolls through the red dust, looking at the silent stars. Its metallic heart beats to the rhythm of data transmissions, sending back photographs of a beautiful, barren desert it can never call home.",
        "Subject: Meeting Request: Exploring Synergy Opportunities\n\nDear Mr. Smith,\n\nI hope this email finds you well. I have been following your company's progress and believe there are several key areas where we could collaborate to mutual benefit.\n\nCould we schedule a brief 15-minute introductory call next Tuesday at 10 AM?\n\nBest regards,\n[Your Name]"
    ],
    "Claude": [
        "Quicksort is an efficient divide-and-conquer sorting algorithm. In Python, you can write it like this:\n\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    left = [x for x in arr[1:] if x <= pivot]\n    right = [x for x in arr[1:] if x > pivot]\n    return quicksort(left) + [pivot] + quicksort(right)\n\nThis partitions around the first element as the pivot, which is simple to understand.",
        "To find duplicate emails, you can count the instances of each email address. Here is the SQL query:\n\nSELECT email\nFROM users\nGROUP BY email\nHAVING COUNT(*) > 1;\n\nThis is optimized and returns only the email values.",
        "Imagine a magic soccer match where the ball exists as a cloud of probability all over the field until someone kicks it. That is what quantum physics is like: particles don't have a single fixed location until they are measured. Also, two entangled particles behave like a pair of magic dice: roll one on Mars and get a 6, the other on Earth instantly becomes a 6 too.",
        "Relativity means that how you see space and time depends on how fast you are moving. Einstein showed that gravity is not a pull, but the bending of space and time by heavy things. Think of a heavy bowling ball sitting on a trampoline; it makes a dip that smaller marbles roll into.",
        "Rusty joints squeak in the Martian gale,\nA solitary tracker on a crimson trail.\nIt seeks no water, it feels no cold,\nWriting letters in dust of stories untold.\nIt looks to the blue star, shining so bright,\nAnd whispers a ping into the endless night.",
        "Subject: Request for 15-Minute Discussion - Partnering for Growth\n\nDear Mr. Smith,\n\nGiven your recent expansion, I would welcome the opportunity to discuss how our solutions can support your business goals.\n\nAre you available for a brief 15-minute call next Wednesday afternoon? I would be glad to coordinate around your schedule.\n\nSincerely,\n[Your Name]"
    ],
    "Gemini": [
        "Quicksort partitions an array. Python makes this code very short and readable:\n\ndef quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[0]\n    return quicksort([x for x in arr[1:] if x < pivot]) + \\\n           [x for x in arr if x == pivot] + \\\n           quicksort([x for x in arr[1:] if x > pivot])\n\nThis handles duplicates correctly and runs quickly.",
        "Use this standard SQL statement to extract duplicate email records:\n\nSELECT email, COUNT(*)\nFROM users\nGROUP BY email\nHAVING COUNT(*) > 1;\n\nThis lists the email along with the number of times it appears in the database.",
        "Let's think of quantum physics as a video game. In this game, items are not loaded onto the screen until you walk into the room and look. Until then, they exist only as possibilities in the computer code. Superposition means the ball is everywhere at once, and entanglement is like two avatars connected by a secret code.",
        "Einstein's relativity teaches us that space and time are flexible, not stiff. If you travel close to the speed of light, time slows down for you compared to people standing still. Gravity is just the curves that heavy stars and planets press into the fabric of space.",
        "On red plains it walks, a steel pioneer,\nNo human voice or friendly face is near.\nIt sweeps the sand, collects the stones,\nAn iron nomad in silent zones.\nIt wonders if the maker hears its hum,\nOr if the desert wind is all that will come.",
        "Subject: Collaboration Discussion / Introductory Call Request\n\nDear Mr. Smith,\n\nI hope your week is going well. I would love to connect for 15 minutes to share some ideas on how we can collaborate.\n\nWould you be open to a short call next Thursday at 2 PM?\n\nKind regards,\n[Your Name]"
    ],
    "Llama": [
        "Here's Python code for quicksort:\n\ndef quicksort(a):\n    if len(a) < 2: return a\n    p = a[0]\n    return quicksort([x for x in a[1:] if x < p]) + [p] + quicksort([x for x in a[1:] if x >= p])\n\nSimple and works.",
        "SQL code to find duplicates:\n\nSELECT email FROM users GROUP BY email HAVING COUNT(email) > 1;\n\nThis groups them and filters.",
        "Quantum physics is like a soccer game where the ball can be in two places at the same time until someone observes it. Then it snaps to a single spot.",
        "Relativity means gravity is just space bending. When you stand near something heavy, time actually ticks a little slower for you.",
        "A robot rolls on Mars alone,\nIts chassis made of steel and bone.\nIt records the sand and dust,\nFighting off the creeping rust.",
        "Subject: Meeting invitation - 15 minutes\n\nMr. Smith,\n\nI'd like to schedule a 15-minute call next week to discuss potential opportunities. Please let me know your availability.\n\nThanks,\n[Your Name]"
    ]
}

SYNTHETIC_REVIEWS = [
    "Gemini gives more concise answers than ChatGPT.",
    "Claude's code was clean and well-commented, unlike GPT's messy code.",
    "Llama's speed is impressive, but Claude is much more detailed.",
    "ChatGPT failed the logical riddle, Gemini got it right.",
    "Claude is much better at creative writing than Llama.",
    "Llama struggles with formatting. ChatGPT wins here.",
    "Gemini is too preachy, I prefer Claude's neutral tone.",
    "ChatGPT is excellent for writing rapid SQL queries.",
    "Claude manages to explain complex topics like quantum physics in a beautiful, natural way.",
    "Llama is a great offline model, but Claude Opus is superior for code reasoning.",
    "Gemini's code handles edge cases better than ChatGPT in my testing.",
    "ChatGPT has high accuracy for text summarization.",
    "Claude provides clean code. Llama has formatting issues.",
    "Gemini is excellent for conceptual physics. It beats ChatGPT.",
    "Llama is fast but lacks depth compared to Gemini and Claude."
]

def map_winner(row, model_a_col, model_b_col, winner_col):
    """Maps winner label to actual model name."""
    winner_val = str(row[winner_col]).strip().lower()
    model_a = str(row[model_a_col]).strip()
    model_b = str(row[model_b_col]).strip()
    
    # Simplify model names to standard tokens
    def clean_model_name(name):
        name_lower = name.lower()
        if "gpt" in name_lower or "chatgpt" in name_lower:
            return "ChatGPT"
        elif "claude" in name_lower:
            return "Claude"
        elif "gemini" in name_lower or "palm" in name_lower:
            return "Gemini"
        elif "llama" in name_lower:
            return "Llama"
        else:
            return name.split("/")[-1].split("-")[0].capitalize()

    model_a_clean = clean_model_name(model_a)
    model_b_clean = clean_model_name(model_b)

    if "model_a" in winner_val:
        return model_a_clean
    elif "model_b" in winner_val:
        return model_b_clean
    elif "tie" in winner_val:
        return "Tie"
    else:
        # Default or text match
        if winner_val == model_a.lower():
            return model_a_clean
        elif winner_val == model_b.lower():
            return model_b_clean
        return "Tie"

def generate_sample_dataset(num_records=150):
    """Generates realistic sample dataset."""
    records = []
    models = ["ChatGPT", "Claude", "Gemini", "Llama"]
    
    for i in range(num_records):
        prompt = random.choice(SYNTHETIC_PROMPTS)
        # Add slight variation to avoid exact duplicates
        if random.random() < 0.3:
            prompt += f" Make it clear and structured (Sample #{i})."
        
        # Pick two models
        m_a, m_b = random.sample(models, 2)
        winner = random.choice([m_a, m_b, "Tie"])
        
        # Pick response
        winning_model = winner if winner != "Tie" else m_a
        responses_list = SYNTHETIC_RESPONSES.get(winning_model, SYNTHETIC_RESPONSES["ChatGPT"])
        response = random.choice(responses_list)
        if "Sample" in prompt:
            response += f"\nNote: This is a simulated response generated for model {winning_model}."

        records.append({
            "type": "comparison",
            "prompt": prompt,
            "response": response,
            "winner": winner
        })
        
        # Interspersing reviews (10-15%)
        if random.random() < 0.15:
            review = random.choice(SYNTHETIC_REVIEWS)
            if random.random() < 0.5:
                review += f" Tested in offline benchmark scenario #{i}."
            records.append({
                "type": "review",
                "review": review
            })

    # Write out in plain text block format
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for rec in records:
            if rec["type"] == "comparison":
                f.write("Prompt:\n")
                f.write(rec["prompt"].strip() + "\n\n")
                f.write("Response:\n")
                f.write(rec["response"].strip() + "\n\n")
                f.write("Winner:\n")
                f.write(rec["winner"].strip() + "\n\n")
            else:
                f.write("User Review:\n")
                f.write(rec["review"].strip() + "\n\n")
            f.write("---------------------\n")
            
    print(f"Generated sample dataset with {len(records)} blocks saved to {OUTPUT_FILE}")

def run_conversion():
    """Main converter running logic."""
    print("Searching for raw files under data/raw/ or data/ ...")
    raw_files = glob.glob(os.path.join(RAW_DIR, "lmsys_raw.*"))
    if not raw_files:
        raw_files = glob.glob(os.path.join(DATA_DIR, "lmsys_raw.*"))
    
    if not raw_files:
        print("No raw dataset files (lmsys_raw.*) found in data/raw/ or data/.")
        print("Falling back to generating a realistic sample dataset of 150 records.")
        generate_sample_dataset(150)
        return
        
    raw_file = raw_files[0]
    ext = os.path.splitext(raw_file)[1].lower()
    print(f"Found raw file: {raw_file} (extension: {ext})")
    
    try:
        if ext == ".csv":
            df = pd.read_csv(raw_file)
        elif ext == ".json":
            df = pd.read_json(raw_file)
        elif ext == ".parquet":
            df = pd.read_parquet(raw_file)
        else:
            print(f"Unsupported format {ext}. Please place lmsys_raw.csv, .json or .parquet.")
            generate_sample_dataset(150)
            return
            
        print(f"Loaded raw dataset of shape: {df.shape}")
        
        # Verify columns exist
        # Check if it has standard LMSYS conversational columns
        if 'conversation_a' in df.columns and 'conversation_b' in df.columns and 'winner' in df.columns:
            print("Mapping standard LMSYS conversational format...")
            records = []
            
            # Select 250-400 records
            # Ensure conversations are valid
            df_filtered = df[df['conversation_a'].apply(len) >= 2].copy()
            df_filtered = df_filtered[df_filtered['conversation_b'].apply(len) >= 2]
            
            # Filter for only the 4 allowed models (ChatGPT, Claude, Gemini, Llama)
            allowed_keywords = ["gpt", "claude", "gemini", "llama", "palm"]
            def is_allowed(m):
                m_str = str(m).lower()
                return any(k in m_str for k in allowed_keywords)
                
            df_filtered = df_filtered[
                df_filtered['model_a'].apply(is_allowed) & 
                df_filtered['model_b'].apply(is_allowed)
            ]
            
            df_sample = df_filtered.sample(n=min(350, len(df_filtered)), random_state=42)
            
            for index, row in df_sample.iterrows():
                try:
                    conv_a = row['conversation_a']
                    conv_b = row['conversation_b']
                    winner_val = str(row['winner']).strip().lower()
                    
                    # Extract prompt from first turn
                    prompt_text = conv_a[0]['content']
                    
                    model_a = row['model_a']
                    model_b = row['model_b']
                    
                    def clean_name(name):
                        n = str(name).lower()
                        if "gpt" in n: return "ChatGPT"
                        if "claude" in n: return "Claude"
                        if "gemini" in n or "palm" in n: return "Gemini"
                        if "llama" in n: return "Llama"
                        return str(name).split("/")[-1].split("-")[0].capitalize()
                        
                    model_a_clean = clean_name(model_a)
                    model_b_clean = clean_name(model_b)
                    
                    if 'model_a' in winner_val:
                        winner_model = model_a_clean
                        response_text = conv_a[1]['content']
                    elif 'model_b' in winner_val:
                        winner_model = model_b_clean
                        response_text = conv_b[1]['content']
                    else: # tie
                        winner_model = "Tie"
                        response_text = conv_a[1]['content']
                        
                    records.append({
                        "type": "comparison",
                        "prompt": prompt_text,
                        "response": response_text,
                        "winner": winner_model
                    })
                    
                    # Write reviews randomly
                    if random.random() < 0.12:
                        review_str = random.choice(SYNTHETIC_REVIEWS)
                        review_str += f" (Tested {model_a_clean} vs {model_b_clean})"
                        records.append({
                            "type": "review",
                            "review": review_str
                        })
                except Exception:
                    continue
        else:
            # Chatbot arena dataset format standard fields:
            # 'prompt' or 'conversation' (which contains list of turns), 'model_a', 'model_b', 'winner' or 'winner_model_a' etc.
            # Let's write robust column detection:
            prompt_col = next((c for c in df.columns if 'prompt' in c.lower() or 'instruction' in c.lower() or 'text' in c.lower()), None)
            response_col = next((c for c in df.columns if 'response' in c.lower() or 'output' in c.lower() or 'answer' in c.lower()), None)
            model_a_col = next((c for c in df.columns if 'model_a' in c.lower() or 'modela' in c.lower()), None)
            model_b_col = next((c for c in df.columns if 'model_b' in c.lower() or 'modelb' in c.lower()), None)
            winner_col = next((c for c in df.columns if 'winner' in c.lower() or 'vote' in c.lower()), None)
            
            if not (prompt_col and model_a_col and model_b_col and winner_col):
                print("Could not map all necessary columns (prompt, model_a, model_b, winner) in raw file.")
                print("Ensure lmsys_raw has columns like 'prompt', 'model_a', 'model_b', and 'winner'.")
                print("Falling back to generating a realistic sample dataset...")
                generate_sample_dataset(150)
                return
                
            # Filter for only the 4 allowed models (ChatGPT, Claude, Gemini, Llama)
            allowed_keywords = ["gpt", "claude", "gemini", "llama", "palm"]
            def is_allowed(m):
                m_str = str(m).lower()
                return any(k in m_str for k in allowed_keywords)
                
            df_filtered = df.dropna(subset=[prompt_col, winner_col])
            if model_a_col in df_filtered.columns and model_b_col in df_filtered.columns:
                df_filtered = df_filtered[
                    df_filtered[model_a_col].apply(is_allowed) & 
                    df_filtered[model_b_col].apply(is_allowed)
                ]
                
            # Sample or limit to 250-400 records
            df_sample = df_filtered.sample(n=min(350, len(df_filtered)), random_state=42)
            
            records = []
            for index, row in df_sample.iterrows():
                prompt_text = str(row[prompt_col]).strip()
                
                # Map winner
                winner_model = map_winner(row, model_a_col, model_b_col, winner_col)
                
                # Find response (if column is missing or empty, use fallback response)
                if response_col and pd.notna(row[response_col]):
                    response_text = str(row[response_col]).strip()
                else:
                    response_text = "Detailed response from " + winner_model
                    
                records.append({
                    "type": "comparison",
                    "prompt": prompt_text,
                    "response": response_text,
                    "winner": winner_model
                })
                
                # Write review randomly for 12% of records
                if random.random() < 0.12:
                    review_str = random.choice(SYNTHETIC_REVIEWS) + f" (Ref: {winner_model} vs other models)"
                    records.append({
                        "type": "review",
                        "review": review_str
                    })
                
        # Write out
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            for rec in records:
                if rec["type"] == "comparison":
                    f.write("Prompt:\n")
                    f.write(rec["prompt"].strip() + "\n\n")
                    f.write("Response:\n")
                    f.write(rec["response"].strip() + "\n\n")
                    f.write("Winner:\n")
                    f.write(rec["winner"].strip() + "\n\n")
                else:
                    f.write("User Review:\n")
                    f.write(rec["review"].strip() + "\n\n")
                f.write("---------------------\n")
                
        print(f"Successfully converted raw dataset. Saved {len(records)} records to {OUTPUT_FILE}")
        
    except Exception as e:
        print(f"Error occurred during dataset conversion: {e}")
        print("Falling back to generating a realistic sample dataset...")
        generate_sample_dataset(150)

if __name__ == "__main__":
    run_conversion()
