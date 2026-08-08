"""
Dashboard Page for GenAI Prompt Intelligence & Analytics System.
Displays high-level KPIs, record distributions, model win-share charts,
and triggers the global analysis execution pipeline.
"""
import threading
import customtkinter as ctk
import pandas as pd
import numpy as np
from gui.theme import COLORS, FONTS, SHAPES, CHART_COLOR_SEQUENCE
from gui.widgets.stat_card import StatCard
from gui.widgets.chart_frame import ChartFrame
from gui.widgets.loading_overlay import LoadingOverlay
from utils.state import AppState
from utils.logger import get_logger

logger = get_logger()

class DashboardPage(ctk.CTkScrollableFrame):
    """
    Dashboard landing page containing global stats and visualizations.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1) # Charts row expandable
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Analytics Dashboard",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # 1. KPI cards container
        self.kpi_container = ctk.CTkFrame(self, fg_color="transparent")
        self.kpi_container.grid(row=1, column=0, sticky="ew", pady=(0, 15))
        for col in range(4):
            self.kpi_container.grid_columnconfigure(col, weight=1)
            
        self.card_total = StatCard(self.kpi_container, "Total Records", "0")
        self.card_total.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.card_prompts = StatCard(self.kpi_container, "Total Prompts", "0")
        self.card_prompts.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        self.card_vocab = StatCard(self.kpi_container, "Vocabulary Size", "0")
        self.card_vocab.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")
        
        self.card_avg_len = StatCard(self.kpi_container, "Avg Prompt Word Length", "0")
        self.card_avg_len.grid(row=0, column=3, padx=5, pady=5, sticky="nsew")
        
        self.card_reviews = StatCard(self.kpi_container, "Total Reviews", "0")
        self.card_reviews.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        
        self.card_models = StatCard(self.kpi_container, "Models Compared", "0")
        self.card_models.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")
        
        self.card_dataset = StatCard(self.kpi_container, "Dataset Status", "Unknown")
        self.card_dataset.grid(row=1, column=2, padx=5, pady=5, sticky="nsew")
        
        self.card_prep = StatCard(self.kpi_container, "Preprocessing Status", "Pending")
        self.card_prep.grid(row=1, column=3, padx=5, pady=5, sticky="nsew")
        
        # 2. Charts Container
        self.charts_container = ctk.CTkFrame(self, fg_color="transparent")
        self.charts_container.grid(row=2, column=0, sticky="nsew", pady=(0, 15))
        self.charts_container.grid_columnconfigure(0, weight=1)
        self.charts_container.grid_columnconfigure(1, weight=1)
        
        self.chart_dist = ChartFrame(self.charts_container, title="Record Type Distribution")
        self.chart_dist.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.chart_wins = ChartFrame(self.charts_container, title="Winning Model Share")
        self.chart_wins.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        # 3. Actions Row
        self.actions_container = ctk.CTkFrame(self, fg_color="transparent")
        self.actions_container.grid(row=3, column=0, sticky="ew")
        
        self.btn_refresh = ctk.CTkButton(
            master=self.actions_container,
            text="Refresh Dataset",
            font=FONTS["caption_bold"],
            fg_color=COLORS["card"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.refresh_dataset
        )
        self.btn_refresh.pack(side="left", padx=5)
        
        self.btn_pipeline = ctk.CTkButton(
            master=self.actions_container,
            text="Run Full Analysis Pipeline",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.run_analysis_pipeline
        )
        self.btn_pipeline.pack(side="left", padx=5)
        
        # Loading Overlay (covers whole screen)
        self.loading = LoadingOverlay(self, message="Running comprehensive ML analysis pipeline...")
        self.loading.pack_forget()
        
    def on_visible(self):
        """Called by app.py when this tab displays."""
        self.update_kpis()
        self.draw_charts()
        
    def update_kpis(self):
        """Extracts stats from AppState and populates metric fields."""
        df_rec = self.state.df_records
        df_cl = self.state.get_clean_df()
        
        if df_rec is None or df_rec.empty:
            return
            
        total = len(df_rec)
        prompts_df = df_rec[df_rec["Type"] == "comparison"]
        prompts = len(prompts_df) if not prompts_df.empty else total
        reviews = len(df_rec[df_rec["Type"] == "review"])
        
        # Average prompt / text length
        avg_len = 0.0
        if not prompts_df.empty and "Prompt" in prompts_df.columns:
            lens = prompts_df["Prompt"].astype(str).str.split().str.len()
            avg_len = float(lens.mean()) if not lens.empty else 0.0
        elif "Prompt" in df_rec.columns:
            lens = df_rec["Prompt"].astype(str).str.split().str.len()
            avg_len = float(lens.mean()) if not lens.empty else 0.0
            
        # Vocab count
        vocab_size = 0
        if df_cl is not None and not df_cl.empty and "clean_text" in df_cl.columns:
            all_words = " ".join(df_cl["clean_text"].dropna().astype(str).tolist()).split()
            vocab_size = len(set(all_words))
            
        # Active models compared
        winners_series = df_rec["Winner"].astype(str).str.strip() if "Winner" in df_rec.columns else pd.Series()
        valid_winners = winners_series[~winners_series.isin(["", "nan", "none", "n/a", "tie", "Tie"])]
        models_count = len(valid_winners.unique()) if not valid_winners.empty else "N/A"
        
        total_val = str(total)
        if getattr(self.state, "pre_filter_count", 0) > 0 and self.state.pre_filter_count != total:
            total_val = f"{self.state.pre_filter_count} → {total} (English)"
        self.card_total.update_value(total_val)
        self.card_prompts.update_value(prompts)
        self.card_vocab.update_value(f"{vocab_size:,}")
        self.card_avg_len.update_value(f"{avg_len:.1f} words")
        self.card_reviews.update_value(reviews)
        self.card_models.update_value(models_count)
        self.card_dataset.update_value("✔ Loaded")
        
        prep_status = "✔ Completed" if df_cl is not None and not df_cl.empty else "Pending"
        self.card_prep.update_value(prep_status)
        
    def draw_charts(self):
        """Assembles Matplotlib visual matrices."""
        df_rec = self.state.df_records
        if df_rec is None or df_rec.empty:
            return
            
        # Draw Record Type bar chart
        def plot_dist(fig, ax):
            types = df_rec["Type"].value_counts()
            bars = ax.bar(
                types.index.str.capitalize(), 
                types.values, 
                color=CHART_COLOR_SEQUENCE[:len(types)],
                width=0.4
            )
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom')
            ax.set_ylabel("Records Count")
            
        # Draw Winner Pie chart
        def plot_wins(fig, ax):
            df_comp = df_rec[df_rec["Type"] == "comparison"]
            if df_comp.empty:
                df_comp = df_rec
                
            winners = df_comp["Winner"].value_counts() if "Winner" in df_comp.columns else pd.Series()
            
            # Standardize names
            mapped = {}
            for w, val in winners.items():
                w_str = str(w).strip()
                if not w_str or w_str.lower() in ["nan", "none", "n/a"]:
                    continue
                if w_str.lower() == "tie":
                    w_str = "Tie"
                mapped[w_str] = mapped.get(w_str, 0) + val
                
            if not mapped:
                # Fallback: Draw Top Term Distribution if no Winner model column exists
                df_cl = self.state.get_clean_df()
                if df_cl is not None and not df_cl.empty and "clean_text" in df_cl.columns:
                    from collections import Counter
                    all_tokens = " ".join(df_cl["clean_text"].dropna().astype(str).tolist()).split()
                    counts = Counter([w for w in all_tokens if len(w) > 2]).most_common(5)
                    if counts:
                        labels = [w for w, _ in counts]
                        sizes = [c for _, c in counts]
                        colors = [CHART_COLOR_SEQUENCE[i % len(CHART_COLOR_SEQUENCE)] for i in range(len(labels))]
                        ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors, textprops={'fontsize': 8})
                        return
                        
                ax.text(0.5, 0.5, "No winner data available.", ha="center", va="center")
                return
                
            # Group items with less than 3% vote share into "Other"
            total = sum(mapped.values())
            cleaned_mapped = {}
            other_total = 0
            for k, v in mapped.items():
                if v / total < 0.03:
                    other_total += v
                else:
                    cleaned_mapped[k] = v
            if other_total > 0:
                cleaned_mapped["Other"] = cleaned_mapped.get("Other", 0) + other_total
                
            # Sort categories descending
            sorted_items = sorted(cleaned_mapped.items(), key=lambda x: x[1], reverse=True)
            labels = [item[0] for item in sorted_items]
            sizes = [item[1] for item in sorted_items]
            
            colors = [CHART_COLOR_SEQUENCE[i % len(CHART_COLOR_SEQUENCE)] for i in range(len(labels))]
            
            # Draw Pie
            ax.pie(
                sizes, 
                labels=labels, 
                autopct='%1.1f%%', 
                startangle=140, 
                colors=colors,
                textprops={'fontsize': 8}
            )
            
        self.chart_dist.draw_chart(plot_dist)
        self.chart_wins.draw_chart(plot_wins)
        
    def refresh_dataset(self):
        """Re-reads dataset file from disk."""
        logger.info("User requested dataset reload.")
        self.state.clear_cache()
        
        # Remove output dataset.txt so that initialize_data_pipeline re-runs the converter script
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "dataset.txt")
        if os.path.exists(dataset_path):
            try:
                os.remove(dataset_path)
                logger.info("Removed old dataset.txt to force re-conversion.")
            except Exception as e:
                logger.error(f"Could not remove old dataset.txt: {e}")
                
        self.app.statusbar.pack_forget() # Hide status bar momentarily
        self.app.show_splash_screen()
        threading.Thread(target=self.app.initialize_data_pipeline, daemon=True).start()
        
    def run_analysis_pipeline(self):
        """Asynchronously pre-calculates and caches every module's metrics."""
        self.loading.show()
        self.app.topbar.set_status(True, "Running pipeline...")
        self.app.update_status("Running analytical pipeline computation...")
        
        threading.Thread(target=self._execute_pipeline_thread, daemon=True).start()
        
    def _execute_pipeline_thread(self):
        """Executes all calculations sequentially in background."""
        import time
        try:
            df_cl = self.state.df_clean
            df_rec = self.state.df_records
            
            if df_cl is None or df_cl.empty:
                logger.error("No preprocessed comparison records to run pipeline.")
                self.after(0, self.loading.hide)
                return
                
            # 1. Keywords & Global TF-IDF
            from core.keyword_engine import analyze_keywords
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.after(0, lambda: self.loading.set_message("Fitting TF-IDF Vectors..."))
            
            # Global full vocabulary TF-IDF
            full_vectorizer = TfidfVectorizer(max_features=None)
            full_tfidf = full_vectorizer.fit_transform(df_cl["clean_text"].tolist())
            self.state.vectorizer = full_vectorizer
            self.state.tfidf_matrix = full_tfidf
            
            # Keyword page specific (restricted to 300 features)
            keyword_vec, keyword_tfidf, df_words = analyze_keywords(df_cl["clean_text"].tolist(), max_features=300)
            self.state.cache["keywords"] = (keyword_vec, keyword_tfidf, df_words)
            
            # 2. N-Grams
            from core.ngram_engine import compute_ngrams, compare_prompt_vs_review_ngrams
            self.after(0, lambda: self.loading.set_message("Mining unigrams & bigrams..."))
            p_texts = df_cl["clean_text"].tolist()
            r_texts = df_rec[df_rec["Type"] == "review"]["Review"].tolist()
            
            self.state.cache["ngram_1"] = compute_ngrams(p_texts, n=1)
            self.state.cache["ngram_2"] = compute_ngrams(p_texts, n=2)
            self.state.cache["ngram_3"] = compute_ngrams(p_texts, n=3)
            self.state.cache["ngram_compare"] = compare_prompt_vs_review_ngrams(p_texts, r_texts)
            
            # 3. Topic model (LDA)
            from core.topic_model import run_lda_topic_model
            self.after(0, lambda: self.loading.set_message("Fitting Latent Dirichlet Allocation (5 topics)..."))
            lda_res = run_lda_topic_model(p_texts, n_topics=5)
            self.state.cache["lda"] = lda_res
            
            # 4. Clustering (K-Means)
            from core.clustering import compute_clustering
            self.after(0, lambda: self.loading.set_message("Clustering prompts (K-Means, K=4)..."))
            cluster_res = compute_clustering(tfidf, vectorizer, k=4)
            self.state.cache["clustering"] = cluster_res
            
            # 5. Classification (NB & RF)
            from core.classification import train_and_evaluate_classifiers
            self.after(0, lambda: self.loading.set_message("Training Random Forest classifiers..."))
            class_res = train_and_evaluate_classifiers(df_cl, target_col="Winner")
            self.state.cache["classification_Winner"] = class_res
            
            # 6. Similarity matrix
            from core.similarity_engine import compute_similarity
            self.after(0, lambda: self.loading.set_message("Calculating Cosine Similarity matrix..."))
            sim_mat = compute_similarity(tfidf)
            self.state.cache["similarity"] = sim_mat
            
            # 7. Association Rules
            from core.association_rules import mine_association_rules
            self.after(0, lambda: self.loading.set_message("Extracting item baskets & mining rules..."))
            assoc_res = mine_association_rules(df_cl["lemmatized"].tolist(), min_support=0.03, min_confidence=0.1)
            self.state.cache["association"] = assoc_res
            
            # 8. Sentiment Analysis
            from core.sentiment_engine import analyze_sentiments
            self.after(0, lambda: self.loading.set_message("Analyzing VADER sentiment polarity..."))
            sent_res = analyze_sentiments(r_texts)
            self.state.cache["sentiment"] = sent_res
            
            # 9. Model Battles
            from core.model_battle import analyze_model_battles
            self.after(0, lambda: self.loading.set_message("Aggregating model win rates..."))
            battle_res = analyze_model_battles(df_cl)
            self.state.cache["battle"] = battle_res
            
            # 10. Tool Suitability
            from core.tool_suitability import analyze_tool_suitability
            self.after(0, lambda: self.loading.set_message("Computing Tool Suitability recommendations..."))
            suit_res = analyze_tool_suitability(df_cl, df_rec)
            self.state.cache["suitability"] = suit_res
            
            # Finish up
            logger.info("Comprehensive analytical pre-computation completed successfully.")
            self.after(0, lambda: self.app.topbar.set_status(False, "Ready"))
            self.after(0, lambda: self.app.update_status("Full Analysis Pipeline Completed"))
            self.after(0, self.update_kpis)
            self.after(0, self.draw_charts)
            
        except Exception as e:
            err_str = str(e)
            logger.error(f"Pipeline error: {e}", exc_info=True)
            self.after(0, lambda: self.app.topbar.set_status(False, "Error"))
            self.after(0, lambda msg=err_str: self.app.update_status(f"Pipeline Failed: {msg}"))
        finally:
            self.after(0, self.loading.hide)
