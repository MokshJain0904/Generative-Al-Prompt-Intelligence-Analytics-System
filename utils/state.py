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
        self.topic_results = None
        
        # Clustering
        self.kmeans_model = None
        self.cluster_labels = None
        
        # Classification
        self.classifier_models = {}
        self.classifier_metrics = {}
        
        # Model Battle
        self.model_battle_results = None
        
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
        
    def reset(self):
        """Resets the state back to defaults."""
        self._init_state()
