"""
Global State Management Module for GenAI Prompt Intelligence & Analytics System.
Implements the AppState class containing shared data and parameters.
"""

class AppState:
    """
    Singleton class containing the application-wide state.
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(AppState, cls).__new__(cls, *args, **kwargs)
            cls._instance._init_state()
        return cls._instance
        
    def _init_state(self):
        # Dataframes
        self.df_records = None  # Raw parsed records
        self.df_clean = None    # Preprocessed comparison records
        
        # Keyword / Vectorizer
        self.tfidf_matrix = None
        self.vectorizer = None
        
        # N-Gram Analysis
        self.ngram_results = {}
        
        # Topic Modeling (LDA)
        self.lda_model = None
        self.topic_assignments = None
        
        # Clustering
        self.kmeans_model = None
        self.cluster_labels = None
        
        # Classification
        self.classifier_models = {}
        self.classifier_metrics = {}
        
        # Similarity
        self.similarity_matrix = None
        
        # Association Rules
        self.association_rules_df = None
        
        # Sentiment Analysis
        self.sentiment_results = None
        
        # General Computation Cache
        self.cache = {}
        
        # GUI settings (Theme & Colors)
        self.theme = "dark" # 'dark' or 'light'
        self.accent_color = "#6C5CE7" # Primary accent color
        
        # Customizable stopwords list
        self.custom_stopwords = []
        
        # Language filtering counts
        self.pre_filter_count = 0
        self.post_filter_count = 0
        
    def clear_cache(self):
        """Clears all cached model evaluations and computations."""
        self.cache.clear()

    def get_clean_df(self):
        """
        Returns preprocessed DataFrame. If df_clean is missing or empty,
        dynamically builds it from df_records so all analytics pages work.
        """
        if self.df_clean is not None and not self.df_clean.empty and "clean_text" in self.df_clean.columns:
            return self.df_clean
            
        if self.df_records is not None and not self.df_records.empty:
            import pandas as pd
            from core.preprocessing import preprocess_dataframe
            
            df_rec = self.df_records.copy().reset_index(drop=True)
            df_comp = df_rec[df_rec["Type"] == "comparison"].reset_index(drop=True)
            
            if not df_comp.empty and df_comp["Prompt"].astype(str).str.strip().str.len().sum() > 0:
                self.df_clean = preprocess_dataframe(df_comp, "Prompt")
            else:
                df_all = df_rec.copy()
                df_all["combined_text"] = df_all["Prompt"].astype(str).fillna("") + " " + df_all["Review"].astype(str).fillna("")
                df_all["combined_text"] = df_all["combined_text"].str.strip()
                df_all = df_all[df_all["combined_text"].str.len() > 0].reset_index(drop=True)
                if not df_all.empty:
                    self.df_clean = preprocess_dataframe(df_all, "combined_text")
                else:
                    self.df_clean = pd.DataFrame()
            return self.df_clean
            
        import pandas as pd
        return pd.DataFrame()
        
    def reset(self):
        """Resets the state back to defaults."""
        self._init_state()
