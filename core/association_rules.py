"""
Association Rules Analysis Engine for GenAI Prompt Intelligence & Analytics System.
Processes preprocessed text tokens as transactions and mines association rules 
using Mlxtend's Apriori and association_rules modules.
"""
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

def mine_association_rules(transactions_list, min_support=0.03, min_confidence=0.1):
    """
    Transforms token lists into a transactional database and applies the Apriori
    association rule mining algorithm.
    
    Args:
        transactions_list (list of list of str): Baskets of lemmatized tokens.
        min_support (float): Minimum support threshold.
        min_confidence (float): Minimum confidence threshold.
        
    Returns:
        dict: Dict containing:
            'frequent_itemsets': DataFrame of frequent itemsets
            'rules': DataFrame of association rules with antecedents, consequents, support, confidence, lift
    """
    # Clean transactions - ignore empty baskets
    valid_transactions = [t for t in transactions_list if len(t) > 0]
    
    if not valid_transactions:
        return {
            "frequent_itemsets": pd.DataFrame(columns=["support", "itemsets"]),
            "rules": pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
        }
        
    try:
        # Encode transactions
        te = TransactionEncoder()
        te_ary = te.fit(valid_transactions).transform(valid_transactions)
        df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
        
        # Apriori
        freq_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
        
        if freq_itemsets.empty:
            return {
                "frequent_itemsets": pd.DataFrame(columns=["support", "itemsets"]),
                "rules": pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
            }
            
        # Extract rules
        # mlxtend requires confidence or lift threshold
        rules_df = association_rules(freq_itemsets, metric="confidence", min_threshold=min_confidence)
        
        # Format frozenset columns to user-friendly strings
        # Convert frozensets to readable CSV strings
        formatted_rules = rules_df.copy()
        if not formatted_rules.empty:
            formatted_rules["antecedents"] = formatted_rules["antecedents"].apply(lambda x: ", ".join(list(x)))
            formatted_rules["consequents"] = formatted_rules["consequents"].apply(lambda x: ", ".join(list(x)))
            
            # Format floats
            formatted_rules["support"] = formatted_rules["support"].round(4)
            formatted_rules["confidence"] = formatted_rules["confidence"].round(4)
            formatted_rules["lift"] = formatted_rules["lift"].round(4)
            
            # Keep key output columns
            formatted_rules = formatted_rules[["antecedents", "consequents", "support", "confidence", "lift"]]
        else:
            formatted_rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
            
        # Format frequent itemsets for GUI display
        formatted_itemsets = freq_itemsets.copy()
        formatted_itemsets["itemsets"] = formatted_itemsets["itemsets"].apply(lambda x: ", ".join(list(x)))
        formatted_itemsets["support"] = formatted_itemsets["support"].round(4)
        formatted_itemsets = formatted_itemsets.sort_values(by="support", ascending=False).reset_index(drop=True)
        
        return {
            "frequent_itemsets": formatted_itemsets,
            "rules": formatted_rules
        }
    except Exception as e:
        import sys
        sys.stderr.write(f"Association rules error: {e}\n")
        return {
            "frequent_itemsets": pd.DataFrame(columns=["support", "itemsets"]),
            "rules": pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
        }
        
