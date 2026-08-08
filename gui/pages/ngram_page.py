"""
N-Gram Analysis Page for GenAI Prompt Intelligence & Analytics System.
Displays unigram, bigram, and trigram statistics.
Includes a stopwords toggle and comparative bigram distribution chart (Prompts vs Reviews).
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
from core.ngram_engine import compute_ngrams, compare_prompt_vs_review_ngrams
from core.insight_generator import generate_ngram_insights

logger = get_logger()

class NGramPage(ctk.CTkScrollableFrame):
    """
    N-Gram frequency and distribution analyzer page.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1) # Bottom panel comparative chart takes space
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="N-Gram Frequency Analysis",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # 1. Controls Row (Toggle stopwords + active sizing)
        self.controls_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.controls_panel.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.stopwords_val = ctk.BooleanVar(value=True) # Exclude stopwords by default
        self.switch_stopwords = ctk.CTkSwitch(
            self.controls_panel,
            text="Exclude English Stopwords",
            variable=self.stopwords_val,
            font=FONTS["caption_bold"],
            text_color=COLORS["text_primary"],
            progress_color=COLORS["primary"],
            command=self.trigger_recompute
        )
        self.switch_stopwords.pack(side="left", padx=20, pady=12)
        
        self.lbl_info = ctk.CTkLabel(
            self.controls_panel,
            text="💡 Tip: Toggling stopwords recalculates unigrams, bigrams, and trigrams live.",
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_info.pack(side="right", padx=20, pady=12)
        
        # 2. Natural Language Takeaways Banner
        self.banner_insight = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=8, border_width=1, border_color=COLORS["primary"][1])
        self.banner_insight.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_banner = ctk.CTkLabel(
            self.banner_insight,
            text="Extracting phrasing insights...",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_banner.pack(anchor="w", padx=20, pady=10)
        
        # 3. Tabs panel for sizes: Unigrams / Bigrams / Trigrams
        self.tabs_container = ctk.CTkTabview(
            self,
            fg_color=COLORS["card"],
            segmented_button_selected_color=COLORS["primary"],
            segmented_button_selected_hover_color=COLORS["hover"]
        )
        self.tabs_container.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 15))
        
        self.tab_uni = self.tabs_container.add("Unigrams (1-Gram)")
        self.tab_bi = self.tabs_container.add("Bigrams (2-Gram)")
        self.tab_tri = self.tabs_container.add("Trigrams (3-Gram)")
        
        # We will build identical layouts inside each tab: Left Chart, Right Table
        self.tab_layouts = {}
        for tab_name, tab_obj in [("uni", self.tab_uni), ("bi", self.tab_bi), ("tri", self.tab_tri)]:
            tab_obj.grid_columnconfigure(0, weight=1)
            tab_obj.grid_columnconfigure(1, weight=1)
            tab_obj.grid_rowconfigure(0, weight=1)
            
            chart = ChartFrame(tab_obj, title="Top 10 Frequencies")
            chart.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
            
            table = TableFrame(tab_obj, headers=["Rank", "N-Gram Sequence", "Frequency Count"], rows_per_page=6)
            table.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
            
            self.tab_layouts[tab_name] = {"chart": chart, "table": table}
            
        # Hook tab switch to draw correctly
        # In customTkinter, tabview command callback triggers on tabs changes
        self.tabs_container.configure(command=self.on_tab_changed)
        
        # 4. Bottom Row: Grouped Comparative Chart (Prompts vs Reviews Bigrams)
        self.bottom_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.bottom_panel.grid(row=4, column=0, sticky="nsew", padx=10)
        self.bottom_panel.grid_columnconfigure(0, weight=1)
        self.bottom_panel.grid_rowconfigure(0, weight=1)
        
        self.chart_compare = ChartFrame(self.bottom_panel, title="Bigram Frequency Comparison: User Prompts vs User Reviews")
        self.chart_compare.grid(row=0, column=0, sticky="nsew", pady=5)
        
        # Overlay spinner
        self.loading = LoadingOverlay(self, message="Generating N-Gram models...")
        
    def on_visible(self):
        """Preloads or calculates results."""
        if "ngram_1" in self.state.cache:
            self.load_results()
        else:
            self.trigger_recompute()
            
    def trigger_recompute(self):
        """Runs n-gram counting on background thread."""
        self.loading.show()
        threading.Thread(target=self.run_counting, daemon=True).start()
        
    def run_counting(self):
        """Threaded count operations."""
        try:
            df_cl = self.state.get_clean_df()
            df_rec = self.state.df_records
            
            if df_cl is None or df_cl.empty or "clean_text" not in df_cl.columns:
                self.after(0, self.loading.hide)
                return
                
            p_texts = df_cl["clean_text"].tolist()
            r_texts = df_rec[df_rec["Type"] == "review"]["Review"].tolist()
            
            # Use original text if stopwords are included (or let vectorizer handle)
            remove_stops = self.stopwords_val.get()
            
            # Generate unigrams/bigrams/trigrams
            self.state.cache["ngram_1"] = compute_ngrams(p_texts, n=1, remove_stopwords=remove_stops)
            self.state.cache["ngram_2"] = compute_ngrams(p_texts, n=2, remove_stopwords=remove_stops)
            self.state.cache["ngram_3"] = compute_ngrams(p_texts, n=3, remove_stopwords=remove_stops)
            
            # Generate prompts vs reviews bigrams comparison
            self.state.cache["ngram_compare"] = compare_prompt_vs_review_ngrams(
                p_texts, r_texts, remove_stopwords=remove_stops
            )
            
            self.after(0, self.load_results)
        except Exception as e:
            logger.error(f"Error generating N-Grams: {e}")
        finally:
            self.after(0, self.loading.hide)
            
    def load_results(self):
        """Draws components for current view."""
        # Update banner
        df_comp = self.state.cache.get("ngram_compare")
        insight_txt = generate_ngram_insights(df_comp)
        self.lbl_banner.configure(text=insight_txt.replace("**", "").replace("*", ""))
        
        self.on_tab_changed()
        self.draw_comparison_chart()
        
    def on_tab_changed(self):
        """Called when user changes tabs. Draws the specific n-gram size."""
        current_tab_name = self.tabs_container.get()
        
        # Map tab name string to key
        tab_key = "uni"
        cache_key = "ngram_1"
        if "Bigrams" in current_tab_name:
            tab_key = "bi"
            cache_key = "ngram_2"
        elif "Trigrams" in current_tab_name:
            tab_key = "tri"
            cache_key = "ngram_3"
            
        df_ng = self.state.cache.get(cache_key)
        if df_ng is None or df_ng.empty:
            return
            
        layout = self.tab_layouts[tab_key]
        
        # 1. Load table cells
        rows = []
        for idx, row in df_ng.iterrows():
            rows.append([idx + 1, row["ngram"], int(row["frequency"])])
        layout["table"].set_data(rows)
        
        # 2. Draw chart
        # Horizontal bars sorted ascending
        df_plot = df_ng.head(10).copy().sort_values(by="frequency", ascending=True)
        
        def plot_ng(fig, ax):
            ax.barh(
                df_plot["ngram"],
                df_plot["frequency"],
                color=CHART_COLOR_SEQUENCE[1]
            )
            ax.set_xlabel("Frequencies")
            
        layout["chart"].draw_chart(plot_ng, save_filename="N-Grams_chart.png")
        
    def draw_comparison_chart(self):
        """Draws comparative prompt-vs-review bigram grouped bars."""
        df_comp = self.state.cache.get("ngram_compare")
        if df_comp is None or df_comp.empty:
            return
            
        # Draw grouped bar chart
        def plot_grouped(fig, ax):
            x = np.arange(len(df_comp))
            width = 0.35
            
            bars_p = ax.bar(x - width/2, df_comp["Prompt Frequency"], width, label="Prompts", color=CHART_COLOR_SEQUENCE[0])
            bars_r = ax.bar(x + width/2, df_comp["Review Frequency"], width, label="Reviews", color=CHART_COLOR_SEQUENCE[1])
            
            ax.set_ylabel("Frequencies")
            ax.set_xticks(x)
            # Truncate long bigram labels and rotate 45 degrees to prevent overlap
            labels = [str(w)[:15] + "..." if len(str(w)) > 15 else str(w) for w in df_comp["ngram"]]
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
            ax.legend()
            fig.tight_layout()
            
        self.chart_compare.draw_chart(plot_grouped, save_filename="N-Grams_compare_chart.png")
