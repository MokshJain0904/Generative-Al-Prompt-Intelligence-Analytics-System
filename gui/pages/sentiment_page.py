"""
Sentiment Analysis Page for GenAI Prompt Intelligence & Analytics System.
Evaluates user review comments using NLTK VADER.
Renders sentiment donut charts, model mention sentiments, extreme polar reviews, and raw scores.
"""
import customtkinter as ctk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from gui.theme import COLORS, FONTS, SHAPES, CHART_COLOR_SEQUENCE
from gui.widgets.stat_card import StatCard
from gui.widgets.chart_frame import ChartFrame
from gui.widgets.table_frame import TableFrame
from utils.state import AppState
from utils.logger import get_logger
from core.sentiment_engine import analyze_sentiments
from core.insight_generator import generate_sentiment_insights

logger = get_logger()

class SentimentPage(ctk.CTkScrollableFrame):
    """
    Page analyzing user review text blocks.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Layout
        self.grid_columnconfigure(0, weight=1)
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="User Satisfaction & Sentiment Intelligence (NLTK VADER)",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.pack(anchor="nw", padx=10, pady=(0, 10))

        # Plain-English Explanation Card
        self.explanation_card = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.explanation_card.pack(fill="x", padx=10, pady=(0, 15))
        
        self.lbl_exp = ctk.CTkLabel(
            self.explanation_card,
            text="💡 Plain-English Concept: Sentiment Analysis reads community reviews and feedback comments, scoring them as Positive, Neutral, or Negative to quantify overall user satisfaction per LLM model.",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_exp.pack(padx=15, pady=12, anchor="w")
        
        # Containers
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.pack(fill="both", expand=True)
        self.main_container.grid_columnconfigure(0, weight=1)
        
        # Empty State container (mounted when review counts < 5)
        self.empty_state_frame = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        
    def on_visible(self):
        """Precomputes and displays sentiments."""
        df_rec = self.state.df_records
        if df_rec is None or df_rec.empty:
            self.show_empty_state("No data loaded. Please verify dataset.txt.")
            return
            
        df_revs = df_rec[df_rec["Type"] == "review"]
        
        if len(df_revs) < 5:
            # Show empty state
            self.show_empty_state(f"Insufficient Reviews Found ({len(df_revs)} records).\nEnsure dataset.txt contains User Review blocks for Sentiment Analysis.")
            return
            
        # Run calculations or grab cache
        if "sentiment" not in self.state.cache:
            from core.sentiment_engine import analyze_sentiments
            res = analyze_sentiments(df_revs["Review"].tolist())
            self.state.cache["sentiment"] = res
            
        self.hide_empty_state()
        self.load_results()
        
    def show_empty_state(self, message):
        """Displays friendly empty state overlay."""
        self.main_container.pack_forget()
        self.empty_state_frame.pack(fill="both", expand=True, padx=10, pady=20)
        
        # Clear old items
        for child in self.empty_state_frame.winfo_children():
            child.destroy()
            
        lbl_icon = ctk.CTkLabel(self.empty_state_frame, text="💬", font=("Segoe UI", 48))
        lbl_icon.pack(expand=True, pady=(40, 5))
        
        lbl_msg = ctk.CTkLabel(
            self.empty_state_frame,
            text=message,
            font=FONTS["subheader"],
            text_color=COLORS["text_secondary"],
            justify="center"
        )
        lbl_msg.pack(expand=True, pady=(5, 40))
        
    def hide_empty_state(self):
        """Restores content panels."""
        self.empty_state_frame.pack_forget()
        self.main_container.pack(fill="both", expand=True)
        
    def load_results(self):
        """Rebuilds stats layout."""
        res = self.state.cache.get("sentiment")
        if not res:
            return
            
        # Re-build panels inside main container to refresh
        for child in self.main_container.winfo_children():
            child.destroy()
            
        # Natural Language Takeaways Banner
        banner_insight = ctk.CTkFrame(self.main_container, fg_color=COLORS["card"], corner_radius=8, border_width=1, border_color=COLORS["primary"][1])
        banner_insight.pack(fill="x", pady=(0, 15))
        
        insight_txt = generate_sentiment_insights(res)
        lbl_banner = ctk.CTkLabel(
            banner_insight,
            text=insight_txt.replace("**", "").replace("*", ""),
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        lbl_banner.pack(anchor="w", padx=20, pady=10)
        
        # 1. KPIs Row
        kpis = ctk.CTkFrame(self.main_container, fg_color="transparent")
        kpis.pack(fill="x", pady=(0, 15))
        for col in range(3):
            kpis.grid_columnconfigure(col, weight=1)
            
        c_pos = StatCard(kpis, "Positive Share", f"{res['pos_pct']}%")
        c_pos.grid(row=0, column=0, padx=5, sticky="nsew")
        
        c_neu = StatCard(kpis, "Neutral Share", f"{res['neu_pct']}%")
        c_neu.grid(row=0, column=1, padx=5, sticky="nsew")
        
        c_neg = StatCard(kpis, "Negative Share", f"{res['neg_pct']}%")
        c_neg.grid(row=0, column=2, padx=5, sticky="nsew")
        
        # 2. Charts Section (Donut, Grouped Bars)
        charts_row = ctk.CTkFrame(self.main_container, fg_color="transparent")
        charts_row.pack(fill="x", pady=(0, 15))
        charts_row.grid_columnconfigure(0, weight=1)
        charts_row.grid_columnconfigure(1, weight=1)
        
        chart_donut = ChartFrame(charts_row, title="Overall Sentiment Split")
        chart_donut.grid(row=0, column=0, padx=5, sticky="nsew")
        
        chart_model = ChartFrame(charts_row, title="Sentiment Count by Model Mentions")
        chart_model.grid(row=0, column=1, padx=5, sticky="nsew")
        
        # 3. Highlights Row (Extreme Reviews)
        highlights = ctk.CTkFrame(self.main_container, fg_color="transparent")
        highlights.pack(fill="x", pady=(0, 15))
        highlights.grid_columnconfigure(0, weight=1)
        highlights.grid_columnconfigure(1, weight=1)
        
        # Most Positive Card (Green border accent)
        c_most_pos = ctk.CTkFrame(highlights, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"], border_width=1, border_color="#00C2A8")
        c_most_pos.grid(row=0, column=0, padx=5, sticky="nsew")
        
        lbl_p_hdr = ctk.CTkLabel(c_most_pos, text="🟢 MOST POSITIVE USER REVIEW", font=FONTS["caption_bold"], text_color="#00C2A8")
        lbl_p_hdr.pack(anchor="nw", padx=15, pady=(10, 2))
        
        lbl_p_score = ctk.CTkLabel(c_most_pos, text=f"Polarity: {res['most_positive']['score']:.3f}", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        lbl_p_score.pack(anchor="nw", padx=15, pady=2)
        
        lbl_p_text = ctk.CTkLabel(c_most_pos, text=f'"{res["most_positive"]["text"]}"', font=FONTS["body"], text_color=COLORS["text_primary"], wraplength=450, justify="left")
        lbl_p_text.pack(anchor="nw", padx=15, pady=(2, 10))
        
        # Most Negative Card (Red border accent)
        c_most_neg = ctk.CTkFrame(highlights, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"], border_width=1, border_color="#FF6B6B")
        c_most_neg.grid(row=0, column=1, padx=5, sticky="nsew")
        
        lbl_n_hdr = ctk.CTkLabel(c_most_neg, text="🔴 MOST NEGATIVE USER REVIEW", font=FONTS["caption_bold"], text_color="#FF6B6B")
        lbl_n_hdr.pack(anchor="nw", padx=15, pady=(10, 2))
        
        lbl_n_score = ctk.CTkLabel(c_most_neg, text=f"Polarity: {res['most_negative']['score']:.3f}", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        lbl_n_score.pack(anchor="nw", padx=15, pady=2)
        
        lbl_n_text = ctk.CTkLabel(c_most_neg, text=f'"{res["most_negative"]["text"]}"', font=FONTS["body"], text_color=COLORS["text_primary"], wraplength=450, justify="left")
        lbl_n_text.pack(anchor="nw", padx=15, pady=(2, 10))
        
        # 4. Detailed Table
        table_sent = TableFrame(
            master=self.main_container,
            headers=["Review Snippet", "Positive", "Neutral", "Negative", "Compound", "Sentiment Rating"],
            rows_per_page=5
        )
        table_sent.pack(fill="both", expand=True)
        
        # Populate table
        t_rows = []
        for idx, row in res["df_results"].iterrows():
            txt = row["Review"]
            txt_short = txt[:90] + ("..." if len(txt) > 90 else "")
            t_rows.append([
                txt_short,
                row["pos"],
                row["neu"],
                row["neg"],
                row["compound"],
                row["sentiment"]
            ])
        table_sent.set_data(t_rows)
        
        # --- Draw Charts ---
        # Donut Chart
        def plot_donut(fig, ax):
            labels = ["Positive", "Neutral", "Negative"]
            sizes = [res["pos_count"], res["neu_count"], res["neg_count"]]
            # Green, Orange, Red
            colors = ["#00C2A8", "#FFA94D", "#FF6B6B"]
            
            # Remove empty segments to avoid warnings
            valid_labels = [l for l, s in zip(labels, sizes) if s > 0]
            valid_sizes = [s for s in sizes if s > 0]
            valid_colors = [c for c, s in zip(colors, sizes) if s > 0]
            
            ax.pie(
                valid_sizes, 
                labels=valid_labels, 
                autopct="%1.1f%%", 
                startangle=90, 
                colors=valid_colors,
                pctdistance=0.8,
                textprops={'fontsize': 9}
            )
            # Draw center circle to create donut effect
            center_color = COLORS["card"][1] if self.state.theme == "dark" else COLORS["card"][0]
            circle = plt.Circle((0,0), 0.65, fc=center_color)
            ax.add_artist(circle)
            
        chart_donut.draw_chart(plot_donut, save_filename="Sentiment_chart.png")
        
        # Model Mention Bar Chart
        def plot_model_bars(fig, ax):
            md_sent = res["sentiment_by_model"]
            if not md_sent:
                ax.text(0.5, 0.5, "No reviews mention specific models.", ha="center", va="center")
                return
                
            models = list(md_sent.keys())
            pos = [md_sent[m]["Positive"] for m in models]
            neu = [md_sent[m]["Neutral"] for m in models]
            neg = [md_sent[m]["Negative"] for m in models]
            
            x = np.arange(len(models))
            width = 0.25
            
            ax.bar(x - width, pos, width, label="Pos", color="#00C2A8")
            ax.bar(x, neu, width, label="Neu", color="#FFA94D")
            ax.bar(x + width, neg, width, label="Neg", color="#FF6B6B")
            
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_ylabel("Count")
            ax.legend(fontsize=8)
            
        chart_model.draw_chart(plot_model_bars, save_filename="Sentiment_Model_chart.png")
