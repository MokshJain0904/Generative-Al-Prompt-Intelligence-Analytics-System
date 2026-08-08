"""
Topic Intelligence (LDA) Page for GenAI Prompt Intelligence & Analytics System.
Extracts semantic themes using Latent Dirichlet Allocation.
Displays topic cards with keyword weight progress bars, assignments, and CSV exports.
"""
import threading
import customtkinter as ctk
import pandas as pd
import numpy as np
from gui.theme import COLORS, FONTS, SHAPES, CHART_COLOR_SEQUENCE
from gui.widgets.chart_frame import ChartFrame
from gui.widgets.table_frame import TableFrame
from gui.widgets.loading_overlay import LoadingOverlay
from utils.state import AppState
from utils.logger import get_logger
from core.topic_model import run_lda_topic_model
from core.insight_generator import generate_topic_insights

logger = get_logger()

class TopicPage(ctk.CTkScrollableFrame):
    """
    Topic Modeling page running LDA.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1) # Main workspace takes weight
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Automatic Theme Classifier (LDA Topic Modeling)",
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
            text="💡 Plain-English Concept: LDA Topic Modeling scans thousands of user prompts without manual human labeling, discovering high-level themes (e.g. Coding Tasks, Creative Writing, Mathematics, Philosophy) and ranking top keywords per topic.",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_exp.pack(padx=15, pady=12, anchor="w")
        
        # 1. Controls Row (Slider + Button)
        self.controls_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.controls_panel.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_slider = ctk.CTkLabel(
            self.controls_panel, 
            text="Number of Topics (K):", 
            font=FONTS["caption_bold"], 
            text_color=COLORS["text_secondary"]
        )
        self.lbl_slider.pack(side="left", padx=(20, 10), pady=12)
        
        self.slider_val = ctk.IntVar(value=5)
        self.lbl_val = ctk.CTkLabel(
            self.controls_panel,
            text="5",
            font=FONTS["body_bold"],
            text_color=COLORS["primary"][1],
            width=20
        )
        self.lbl_val.pack(side="left", padx=2, pady=12)
        
        self.slider = ctk.CTkSlider(
            self.controls_panel,
            from_=3,
            to=10,
            number_of_steps=7,
            variable=self.slider_val,
            command=self._on_slider_changed,
            progress_color=COLORS["primary"]
        )
        self.slider.pack(side="left", padx=10, pady=12)
        
        self.btn_run = ctk.CTkButton(
            self.controls_panel,
            text="Run LDA Modeling",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.trigger_lda
        )
        self.btn_run.pack(side="left", padx=20, pady=12)
        
        # 2. Natural Language Takeaways Banner
        self.banner_insight = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=8, border_width=1, border_color=COLORS["primary"][1])
        self.banner_insight.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_banner = ctk.CTkLabel(
            self.banner_insight,
            text="Extracting semantic insights...",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_banner.pack(anchor="w", padx=20, pady=10)
        
        # 3. Main Workspace Layout: Double column
        # Left side: Scrollable Topic Cards
        # Right side: Distribution Chart + Document table
        self.workspace = ctk.CTkFrame(self, fg_color="transparent")
        self.workspace.grid(row=4, column=0, sticky="nsew", padx=10)
        self.workspace.grid_columnconfigure(0, weight=1)
        self.workspace.grid_columnconfigure(1, weight=1)
        self.workspace.grid_rowconfigure(0, weight=1)
        
        # Left Topic cards container
        self.cards_scroll = ctk.CTkScrollableFrame(
            master=self.workspace,
            label_text="IDENTIFIED SEMANTIC TOPICS",
            label_font=FONTS["caption_bold"],
            label_text_color=COLORS["text_secondary"],
            fg_color=COLORS["card"],
            corner_radius=SHAPES["card_radius"]
        )
        self.cards_scroll.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        # Right subpanel
        self.right_panel = ctk.CTkFrame(self.workspace, fg_color="transparent")
        self.right_panel.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.grid_rowconfigure(0, weight=1)
        self.right_panel.grid_rowconfigure(1, weight=2) # Table gets more space
        
        self.chart_dist = ChartFrame(self.right_panel, title="Topic Popularity Distribution")
        self.chart_dist.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        
        # Document assignments Table
        self.table_assignments = TableFrame(
            master=self.right_panel,
            headers=["Doc ID", "Dominant Topic", "Fit Probability", "Snippet"],
            rows_per_page=6
        )
        self.table_assignments.grid(row=1, column=0, sticky="nsew")
        
        # 3. Export button
        self.btn_export = ctk.CTkButton(
            self,
            text="Export Topic Assignments CSV",
            font=FONTS["caption_bold"],
            fg_color=COLORS["card"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_topics_csv
        )
        self.btn_export.grid(row=3, column=0, sticky="e", padx=15, pady=10)
        
        self.topic_card_widgets = []
        self.loading = LoadingOverlay(self, message="Fitting LDA topics on documents...")
        
    def on_visible(self):
        """Preloads LDA from state cache."""
        if "lda" in self.state.cache:
            self.load_results()
        else:
            self.trigger_lda()
            
    def _on_slider_changed(self, val):
        self.lbl_val.configure(text=str(int(val)))
        
    def trigger_lda(self):
        """Asynchronously triggers LDA model fitting."""
        self.loading.show()
        threading.Thread(target=self.run_lda_model, daemon=True).start()
        
    def run_lda_model(self):
        """Thread worker."""
        try:
            df_cl = self.state.df_clean
            if df_cl is None or df_cl.empty:
                self.after(0, self.loading.hide)
                return
                
            n_topics = int(self.slider_val.get())
            lda_res = run_lda_topic_model(df_cl["clean_text"].tolist(), n_topics=n_topics)
            
            # Save in cache
            self.state.cache["lda"] = lda_res
            self.state.cache[f"lda_{n_topics}"] = lda_res
            self.state.topic_results = lda_res
            
            self.after(0, self.load_results)
        except Exception as e:
            logger.error(f"Error executing LDA topic model: {e}")
        finally:
            self.after(0, self.loading.hide)
            
    def load_results(self):
        """Loads and draws cards/charts for LDA output."""
        # Check active cached results
        n_topics = int(self.slider_val.get())
        cache_key = f"lda_{n_topics}" if f"lda_{n_topics}" in self.state.cache else "lda"
        lda_res = self.state.cache.get(cache_key)
        
        if not lda_res or not lda_res.get("topics"):
            return
            
        # Update banner
        insight_txt = generate_topic_insights(lda_res)
        self.lbl_banner.configure(text=insight_txt.replace("**", "").replace("*", ""))
            
        # Synchronize slider UI
        actual_topics = len(lda_res["topics"])
        self.slider_val.set(actual_topics)
        self.lbl_val.configure(text=str(actual_topics))
        
        # 1. Rebuild topic cards scroll container
        for c in self.topic_card_widgets:
            c.destroy()
        self.topic_card_widgets.clear()
        
        for t in lda_res["topics"]:
            # Card frame matching style
            t_card = ctk.CTkFrame(self.cards_scroll, fg_color=COLORS["bg"], corner_radius=SHAPES["button_radius"])
            t_card.pack(fill="x", padx=10, pady=5)
            self.topic_card_widgets.append(t_card)
            
            # Title
            t_lbl = ctk.CTkLabel(t_card, text=f"Topic #{t['topic_id'] + 1}", font=FONTS["caption_bold"], text_color=COLORS["primary"][1])
            t_lbl.pack(anchor="nw", padx=10, pady=(6, 2))
            
            # Layout keywords
            for word, weight in t["keywords"]:
                word_row = ctk.CTkFrame(t_card, fg_color="transparent")
                word_row.pack(fill="x", padx=15, pady=2)
                
                w_lbl = ctk.CTkLabel(word_row, text=word, font=FONTS["caption"], text_color=COLORS["text_primary"], width=80, anchor="w")
                w_lbl.pack(side="left")
                
                pb = ctk.CTkProgressBar(word_row, height=6, progress_color=COLORS["secondary"])
                pb.pack(side="left", fill="x", expand=True, padx=5)
                pb.set(weight)
                
                val_lbl = ctk.CTkLabel(word_row, text=f"{weight:.2f}", font=FONTS["caption"], text_color=COLORS["text_secondary"], width=30)
                val_lbl.pack(side="right")
                
        # 2. Draw Table rows
        doc_df = lda_res["doc_topic_df"]
        table_rows = []
        for idx, row in doc_df.iterrows():
            table_rows.append([
                int(row["Document_ID"]),
                row["Dominant_Topic"],
                row["Topic_Probability"],
                row["Clean_Text"][:70] + ("..." if len(row["Clean_Text"]) > 70 else "")
            ])
        self.table_assignments.set_data(table_rows)
        
        # 3. Draw Distribution bar chart
        def plot_dist(fig, ax):
            counts = doc_df["Dominant_Topic"].value_counts()
            # Reorder indices Topic #1, Topic #2 etc.
            indices = [f"Topic #{i+1}" for i in range(actual_topics)]
            values = [counts.get(idx_name, 0) for idx_name in indices]
            
            bars = ax.bar(
                [f"T#{i+1}" for i in range(actual_topics)],
                values,
                color=CHART_COLOR_SEQUENCE[:actual_topics]
            )
            ax.set_ylabel("Document Count")
            
        self.chart_dist.draw_chart(plot_dist, save_filename="Topics_chart.png")
        
    def export_topics_csv(self):
        """Saves current topic list CSV."""
        if "lda" not in self.state.cache:
            return
            
        doc_df = self.state.cache["lda"]["doc_topic_df"]
        export_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "output", "exports", "topic_assignments.csv"
        )
        doc_df.to_csv(export_path, index=False)
        self.app.update_status(f"Exported topic mapping to: {os.path.basename(export_path)}")
