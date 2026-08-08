"""
Keyword Intelligence Page for GenAI Prompt Intelligence & Analytics System.
Displays Word Clouds, TF-IDF ranking charts, and word frequency tables.
Supports exports of CSV wordlists and PNG clouds.
"""
import os
import threading
import customtkinter as ctk
import pandas as pd
import numpy as np
from PIL import Image
from wordcloud import WordCloud
from gui.theme import COLORS, FONTS, SHAPES, CHART_COLOR_SEQUENCE
from gui.widgets.stat_card import StatCard
from gui.widgets.chart_frame import ChartFrame
from gui.widgets.table_frame import TableFrame
from gui.widgets.loading_overlay import LoadingOverlay
from utils.state import AppState
from utils.logger import get_logger
from core.keyword_engine import analyze_keywords
from core.insight_generator import generate_keyword_insights

logger = get_logger()

class KeywordPage(ctk.CTkScrollableFrame):
    """
    Keyword frequency and TF-IDF statistics visualization page.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1) # Table container takes space
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Keyword Intelligence (TF-IDF)",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # 1. KPI cards
        self.kpi_container = ctk.CTkFrame(self, fg_color="transparent")
        self.kpi_container.grid(row=1, column=0, sticky="ew", pady=(0, 15))
        self.kpi_container.grid_columnconfigure(0, weight=1)
        self.kpi_container.grid_columnconfigure(1, weight=1)
        
        self.card_vocab = StatCard(self.kpi_container, "Top Features Displayed", "0")
        self.card_vocab.grid(row=0, column=0, padx=5, sticky="nsew")
        
        self.card_top_word = StatCard(self.kpi_container, "Most Frequent Term", "N/A")
        self.card_top_word.grid(row=0, column=1, padx=5, sticky="nsew")
        
        # 2. Natural Language Takeaways Banner
        self.banner_insight = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=8, border_width=1, border_color=COLORS["primary"][1])
        self.banner_insight.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_banner = ctk.CTkLabel(
            self.banner_insight,
            text="Computing text insights...",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_banner.pack(anchor="w", padx=20, pady=10)
        
        # 3. Charts Container
        self.visuals_container = ctk.CTkFrame(self, fg_color="transparent")
        self.visuals_container.grid(row=3, column=0, sticky="nsew", pady=(0, 15))
        self.visuals_container.grid_columnconfigure(0, weight=1)
        self.visuals_container.grid_columnconfigure(1, weight=1)
        self.visuals_container.grid_rowconfigure(0, weight=1)
        
        self.chart_cloud = ChartFrame(self.visuals_container, title="Corpus Word Cloud")
        self.chart_cloud.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.chart_freq = ChartFrame(self.visuals_container, title="Top 10 Key Terms (Mean TF-IDF)")
        self.chart_freq.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        # 4. Table and Export actions
        self.table_container = ctk.CTkFrame(self, fg_color="transparent")
        self.table_container.grid(row=4, column=0, sticky="nsew")
        self.table_container.grid_columnconfigure(0, weight=1)
        
        self.table_words = TableFrame(
            master=self.table_container,
            headers=["Rank", "Word Token", "Overall Count", "Mean TF-IDF", "Max TF-IDF"],
            rows_per_page=6
        )
        self.table_words.pack(fill="both", expand=True, pady=(0, 10))
        
        self.btn_export_png = ctk.CTkButton(
            self.table_container,
            text="Export Word Cloud PNG",
            fg_color=COLORS["card"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_cloud_image
        )
        self.btn_export_png.pack(side="right", padx=5)
        
        self.btn_export_csv = ctk.CTkButton(
            self.table_container,
            text="Export Wordlist CSV",
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_wordlist_csv
        )
        self.btn_export_csv.pack(side="right", padx=5)
        
        # Overlay
        self.loading = LoadingOverlay(self, message="Computing TF-IDF vector matrices...")
        
    def on_visible(self):
        """Triggers load or compute of TF-IDF vocabulary."""
        if "keywords" in self.state.cache:
            self.load_results()
        else:
            self.loading.show()
            threading.Thread(target=self.run_computation, daemon=True).start()
            
    def run_computation(self):
        """Asynchronous execution thread."""
        try:
            df_cl = self.state.get_clean_df()
            if df_cl is None or df_cl.empty or "clean_text" not in df_cl.columns:
                self.after(0, self.loading.hide)
                return
                
            texts = [str(t) for t in df_cl["clean_text"].dropna().tolist() if str(t).strip()]
            if not texts:
                self.after(0, self.loading.hide)
                return

            vectorizer, tfidf, df_words = analyze_keywords(texts, max_features=300)
            
            # Save to cache
            self.state.vectorizer = vectorizer
            self.state.tfidf_matrix = tfidf
            self.state.cache["keywords"] = (vectorizer, tfidf, df_words)
            
            self.after(0, self.load_results)
        except Exception as e:
            logger.error(f"Error computing keywords: {e}", exc_info=True)
        finally:
            self.after(0, self.loading.hide)
            
    def load_results(self):
        """Populates layout from precomputed states."""
        _, _, df_words = self.state.cache["keywords"]
        
        if df_words.empty:
            return
            
        # Update banner
        insight_txt = generate_keyword_insights(df_words)
        self.lbl_banner.configure(text=insight_txt.replace("**", "").replace("*", ""))
        
        # Update metrics
        self.card_vocab.update_value(len(df_words))
        # Find the most frequent term regardless of TF-IDF ranking order
        most_frequent_row = df_words.loc[df_words["frequency"].idxmax()]
        top_word = most_frequent_row["word"]
        top_count = int(most_frequent_row["frequency"])
        self.card_top_word.update_value(f"'{top_word}' ({top_count}x)")
        
        # Populate Paginated Grid
        table_rows = []
        for idx, row in df_words.iterrows():
            table_rows.append([
                idx + 1, 
                row["word"], 
                int(row["frequency"]), 
                f"{row['mean_tfidf']:.4f}", 
                f"{row['max_tfidf']:.4f}"
            ])
        self.table_words.set_data(table_rows)
        
        # Render charts
        self.draw_wordcloud(df_words)
        self.draw_freq_bar(df_words)
        
    def draw_wordcloud(self, df_words):
        """Generates wordcloud inside matplotlib."""
        # Convert df_words to frequency dictionary
        freq_dict = dict(zip(df_words["word"], df_words["frequency"]))
        
        def plot_cloud(fig, ax):
            wc = WordCloud(
                width=500, 
                height=350, 
                background_color="#262832" if self.state.theme == "dark" else "#FFFFFF",
                colormap="rainbow",
                max_words=100
            ).generate_from_frequencies(freq_dict)
            
            # Cache the wordcloud object internally for PNG export
            self.active_wordcloud = wc
            
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            
        self.chart_cloud.draw_chart(plot_cloud, save_filename="Keywords_chart.png")
        
    def draw_freq_bar(self, df_words):
        """Generates frequency bar chart."""
        top_10 = df_words.head(10).copy()
        # Sort ascending for horizontal bar chart
        top_10 = top_10.sort_values(by="mean_tfidf", ascending=True)
        
        def plot_bar(fig, ax):
            bars = ax.barh(
                top_10["word"],
                top_10["mean_tfidf"],
                color=CHART_COLOR_SEQUENCE[0]
            )
            ax.set_xlabel("Mean TF-IDF")
            
        self.chart_freq.draw_chart(plot_bar, save_filename="Keywords_freq_chart.png")
        
    def export_cloud_image(self):
        """Saves WordCloud PNG directly to export outputs."""
        if not hasattr(self, "active_wordcloud") or not self.active_wordcloud:
            return
            
        export_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "output", "exports", "wordcloud.png"
        )
        self.active_wordcloud.to_file(export_path)
        self.app.update_status(f"Word Cloud PNG saved to: {os.path.basename(export_path)}")
        
    def export_wordlist_csv(self):
        """Saves keywords df to CSV."""
        if "keywords" not in self.state.cache:
            return
            
        _, _, df_words = self.state.cache["keywords"]
        export_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "output", "exports", "keyword_list.csv"
        )
        df_words.to_csv(export_path, index=False)
        self.app.update_status(f"Keyword table CSV saved to: {os.path.basename(export_path)}")
