"""
Similarity Analysis Page for GenAI Prompt Intelligence & Analytics System.
Computes Cosine Similarity across document vectors.
Renders heatmaps, lists near-duplicates, and exposes record similarity query search boxes.
"""
import threading
import customtkinter as ctk
import pandas as pd
import numpy as np
from gui.theme import COLORS, FONTS, SHAPES, CHART_COLOR_SEQUENCE
from gui.widgets.stat_card import StatCard
from gui.widgets.chart_frame import ChartFrame
from gui.widgets.table_frame import TableFrame
from gui.widgets.loading_overlay import LoadingOverlay
from utils.state import AppState
from utils.logger import get_logger
from core.similarity_engine import (
    compute_similarity, 
    get_top_similar_pairs, 
    find_similar_prompts_to_id, 
    count_near_duplicates
)

logger = get_logger()

class SimilarityPage(ctk.CTkScrollableFrame):
    """
    Cosine Similarity heatmaps and query page.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1) # Main area takes space
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Duplicate Prompt & Semantic Similarity Finder",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 10), sticky="w")

        # Plain-English Explanation Card
        self.explanation_card = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.explanation_card.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_exp = ctk.CTkLabel(
            self.explanation_card,
            text="💡 Plain-English Concept: Cosine Similarity measures mathematical similarity between prompts on a scale from 0% (unrelated) to 100% (identical). This helps detect near-duplicate user questions, save API costs, and cache response answers.",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_exp.pack(padx=15, pady=12, anchor="w")
        
        # 1. Controls & KPIs row
        # Split: Left Controls, Right KPI Cards
        self.top_row = ctk.CTkFrame(self, fg_color="transparent")
        self.top_row.grid(row=2, column=0, sticky="ew", pady=(0, 15))
        self.top_row.grid_columnconfigure(0, weight=1)
        self.top_row.grid_columnconfigure(1, weight=1)
        
        # Sliders panel (Left)
        self.controls_panel = ctk.CTkFrame(self.top_row, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.controls_panel.grid(row=0, column=0, padx=5, sticky="nsew")
        
        self.lbl_slider = ctk.CTkLabel(
            self.controls_panel, 
            text="Near-Duplicate Similarity Threshold:", 
            font=FONTS["caption_bold"], 
            text_color=COLORS["text_secondary"]
        )
        self.lbl_slider.pack(anchor="w", padx=15, pady=(10, 2))
        
        self.slider_val = ctk.DoubleVar(value=0.75)
        self.lbl_val = ctk.CTkLabel(
            self.controls_panel,
            text="0.75",
            font=FONTS["body_bold"],
            text_color=COLORS["primary"][1]
        )
        self.lbl_val.pack(anchor="w", padx=15, pady=2)
        
        self.slider = ctk.CTkSlider(
            self.controls_panel,
            from_=0.5,
            to=0.99,
            variable=self.slider_val,
            command=self._on_slider_changed,
            progress_color=COLORS["primary"]
        )
        self.slider.pack(fill="x", padx=15, pady=(2, 10))
        
        # KPI panel (Right)
        self.kpi_panel = ctk.CTkFrame(self.top_row, fg_color="transparent")
        self.kpi_panel.grid(row=0, column=1, padx=5, sticky="nsew")
        self.kpi_panel.grid_columnconfigure(0, weight=1)
        self.kpi_panel.grid_columnconfigure(1, weight=1)
        
        self.card_avg = StatCard(self.kpi_panel, "Average Similarity", "0.0")
        self.card_avg.grid(row=0, column=0, padx=2, sticky="nsew")
        
        self.card_dup = StatCard(self.kpi_panel, "Near-Duplicate Pairs", "0")
        self.card_dup.grid(row=0, column=1, padx=2, sticky="nsew")
        
        # 2. Main Double-Column Layout
        # Left side: Heatmap (first 40 records for readability)
        # Right side: Ranked similar pairs table
        self.visuals_container = ctk.CTkFrame(self, fg_color="transparent")
        self.visuals_container.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 15))
        self.visuals_container.grid_columnconfigure(0, weight=1)
        self.visuals_container.grid_columnconfigure(1, weight=1)
        self.visuals_container.grid_rowconfigure(0, weight=1)
        
        self.chart_heatmap = ChartFrame(self.visuals_container, title="Sample Similarity Matrix (First 40 Records)")
        self.chart_heatmap.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.table_pairs = TableFrame(
            master=self.visuals_container,
            headers=["Doc A", "Doc B", "Prompt A Preview", "Prompt B Preview", "Score"],
            rows_per_page=6
        )
        self.table_pairs.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        # 3. Bottom Row: Query similarity Search panel
        self.query_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.query_panel.grid(row=4, column=0, sticky="nsew", padx=10)
        self.query_panel.grid_columnconfigure(0, weight=1)
        self.query_panel.grid_rowconfigure(1, weight=1)
        
        # Query controls
        self.query_controls = ctk.CTkFrame(self.query_panel, fg_color="transparent")
        self.query_controls.grid(row=0, column=0, sticky="ew", padx=15, pady=(10, 4))
        
        self.lbl_query = ctk.CTkLabel(
            self.query_controls,
            text="Query Closest Prompts to Document ID:",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_query.pack(side="left", padx=5)
        
        self.query_id_val = ctk.StringVar(value="0")
        self.entry_query_id = ctk.CTkEntry(
            self.query_controls,
            width=80,
            textvariable=self.query_id_val,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["bg"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"]
        )
        self.entry_query_id.pack(side="left", padx=10)
        
        self.btn_search = ctk.CTkButton(
            self.query_controls,
            text="Find Matches",
            width=90,
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.run_similarity_query
        )
        self.btn_search.pack(side="left", padx=5)
        
        # Query results table
        self.table_query_results = TableFrame(
            master=self.query_panel,
            headers=["Rank", "Matched Doc ID", "Prompt Snippet Context", "Winner Model", "Cosine Score"],
            rows_per_page=4
        )
        self.table_query_results.grid(row=1, column=0, sticky="nsew", padx=15, pady=(4, 12))
        
        self.loading = LoadingOverlay(self, message="Computing document vector dot products...")
        
    def on_visible(self):
        """Preloads cosine metrics."""
        if "similarity" in self.state.cache:
            self.load_results()
        else:
            self.trigger_similarity()
            
    def _on_slider_changed(self, val):
        self.lbl_val.configure(text=f"{val:.2f}")
        # Recalculate duplicate counts live
        if "similarity" in self.state.cache:
            sim_mat = self.state.cache["similarity"]
            dup_count = count_near_duplicates(sim_mat, threshold=val)
            self.card_dup.update_value(dup_count)
            
    def trigger_similarity(self):
        """Asynchronously runs similarity analysis."""
        self.loading.show()
        threading.Thread(target=self.run_matrix_comp, daemon=True).start()
        
    def run_matrix_comp(self):
        """Thread worker."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            texts = self.state.df_clean["clean_text"].tolist()
            
            # Use dedicated TF-IDF vectorizer with all features for similarity analysis
            sim_vectorizer = TfidfVectorizer(max_features=None)
            sim_tfidf = sim_vectorizer.fit_transform(texts)
            
            sim_mat = compute_similarity(sim_tfidf)
            self.state.cache["similarity"] = sim_mat
            
            # Share vectorizer and tfidf matrix globally if not already set
            if self.state.tfidf_matrix is None or self.state.vectorizer is None:
                self.state.vectorizer = sim_vectorizer
                self.state.tfidf_matrix = sim_tfidf
            
            self.after(0, self.load_results)
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
        finally:
            self.after(0, self.loading.hide)
            
    def load_results(self):
        """Populates layout frames and renders heatmap."""
        sim_mat = self.state.cache.get("similarity")
        df_cl = self.state.df_clean
        
        if sim_mat is None or df_cl is None or df_cl.empty:
            return
            
        # Update metrics
        avg_score = float(np.mean(sim_mat[np.triu_indices(sim_mat.shape[0], k=1)]))
        dup_count = count_near_duplicates(sim_mat, threshold=self.slider_val.get())
        
        self.card_avg.update_value(f"{avg_score:.3f}")
        self.card_dup.update_value(dup_count)
        
        # Populate Top Similar Pairs Table
        df_pairs = get_top_similar_pairs(sim_mat, df_cl, top_k=10)
        table_rows = []
        for idx, row in df_pairs.iterrows():
            table_rows.append([
                f"#{row['Doc A ID']}",
                f"#{row['Doc B ID']}",
                row["Prompt A"],
                row["Prompt B"],
                row["Similarity"]
            ])
        self.table_pairs.set_data(table_rows)
        
        # Render Heatmap (First 40 elements)
        def plot_heatmap(fig, ax):
            limit = min(40, sim_mat.shape[0])
            slice_mat = sim_mat[:limit, :limit]
            
            im = ax.imshow(
                slice_mat, 
                cmap="Purples" if self.state.theme == "dark" else "Blues", 
                interpolation="nearest",
                vmin=0, vmax=1.0
            )
            # Add mini colorbar
            fig.colorbar(im, ax=ax, shrink=0.8)
            ax.set_xlabel("Document ID Index")
            ax.set_ylabel("Document ID Index")
            
        self.chart_heatmap.draw_chart(plot_heatmap, save_filename="Similarity_chart.png")
        
        # Auto-run query on document #0 on load
        self.run_similarity_query()
        
    def run_similarity_query(self):
        """Queries and displays prompts similar to the requested ID."""
        sim_mat = self.state.cache.get("similarity")
        df_cl = self.state.df_clean
        
        if sim_mat is None or df_cl is None or df_cl.empty:
            return
            
        try:
            doc_id = int(self.query_id_val.get().strip())
            if doc_id < 0 or doc_id >= len(df_cl):
                self.app.update_status(f"⚠️ Document ID #{doc_id} out of bounds (0 to {len(df_cl)-1})")
                return
                
            df_matches = find_similar_prompts_to_id(doc_id, sim_mat, df_cl, top_n=5)
            
            rows = []
            for idx, row in df_matches.iterrows():
                rows.append([
                    idx + 1,
                    f"#{row['Doc ID']}",
                    row["Prompt"],
                    row["Winner"],
                    row["Similarity"]
                ])
            self.table_query_results.set_data(rows)
            self.app.update_status(f"Similarity query completed for Doc #{doc_id}")
            
        except ValueError:
            self.app.update_status("⚠️ Invalid Document ID (must be an integer)")
