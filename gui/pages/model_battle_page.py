"""
Model Battle Page for GenAI Prompt Intelligence & Analytics System.
Displays win statistics, head-to-head records, stacked category charts,
and natural language takeaways.
"""
import customtkinter as ctk
import pandas as pd
import numpy as np
from gui.theme import COLORS, FONTS, SHAPES, CHART_COLOR_SEQUENCE
from gui.widgets.stat_card import StatCard
from gui.widgets.chart_frame import ChartFrame
from gui.widgets.table_frame import TableFrame
from utils.state import AppState
from utils.logger import get_logger
from core.model_battle import analyze_model_battles
from core.insight_generator import generate_battle_insights

logger = get_logger()

class ModelBattlePage(ctk.CTkFrame):
    """
    Model winner aggregation and comparative analysis page.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1) # Charts row
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Model Battle (Winner Analytics)",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 10), sticky="w")
        
        # 1. Natural Language Takeaways Banner
        self.banner_insight = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=8, border_width=1, border_color=COLORS["primary"][1])
        self.banner_insight.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_banner = ctk.CTkLabel(
            self.banner_insight,
            text="Extracting insights...",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_banner.pack(anchor="w", padx=20, pady=10)
        
        # 2. KPIs Row
        self.kpi_container = ctk.CTkFrame(self, fg_color="transparent")
        self.kpi_container.grid(row=2, column=0, sticky="ew", pady=(0, 15))
        for col in range(4):
            self.kpi_container.grid_columnconfigure(col, weight=1)
            
        self.card_total = StatCard(self.kpi_container, "Total Battles", "0")
        self.card_total.grid(row=0, column=0, padx=5, sticky="nsew")
        
        self.card_winner = StatCard(self.kpi_container, "Arena Leader", "N/A")
        self.card_winner.grid(row=0, column=1, padx=5, sticky="nsew")
        
        self.card_win_rate = StatCard(self.kpi_container, "Highest Win Rate", "0.0%")
        self.card_win_rate.grid(row=0, column=2, padx=5, sticky="nsew")
        
        self.card_closest = StatCard(self.kpi_container, "Closest Category", "N/A")
        self.card_closest.grid(row=0, column=3, padx=5, sticky="nsew")
        
        # 3. Main Double-Column Layout: Left overall bar, Right stacked category bar
        self.visuals_container = ctk.CTkFrame(self, fg_color="transparent")
        self.visuals_container.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 15))
        self.visuals_container.grid_columnconfigure(0, weight=1)
        self.visuals_container.grid_columnconfigure(1, weight=1)
        self.visuals_container.grid_rowconfigure(0, weight=1)
        
        self.chart_wins = ChartFrame(self.visuals_container, title="Overall Model Win Frequencies")
        self.chart_wins.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.chart_stacked = ChartFrame(self.visuals_container, title="Win Allocation by Prompt Category")
        self.chart_stacked.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        # 4. Bottom Row: Head-to-Head Table
        self.bottom_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.bottom_panel.grid(row=4, column=0, sticky="nsew", padx=10)
        self.bottom_panel.grid_columnconfigure(0, weight=1)
        self.bottom_panel.grid_rowconfigure(0, weight=1)
        
        self.table_h2h = TableFrame(
            master=self.bottom_panel,
            headers=["Model A Name", "Model B Name", "Model A Wins", "Model B Wins", "Total Ties", "Total Battles"],
            rows_per_page=6
        )
        self.table_h2h.grid(row=0, column=0, sticky="nsew", padx=15, pady=(15, 12))
        
    def on_visible(self):
        """Precomputes battles stats."""
        df_cl = self.state.df_clean
        if df_cl is None or df_cl.empty:
            return
            
        if "battle" not in self.state.cache:
            res = analyze_model_battles(df_cl)
            self.state.cache["battle"] = res
            self.state.model_battle_results = res
        else:
            self.state.model_battle_results = self.state.cache["battle"]
            
        self.load_results()
        
    def load_results(self):
        """Draws battle components."""
        res = self.state.cache.get("battle")
        if not res:
            return
            
        stats = res["summary_stats"]
        win_counts = res["win_counts"]
        category_wins = res["category_wins"]
        h2h_df = res["h2h_df"]
        
        # 1. Update Insight banner
        insight_txt = generate_battle_insights(res)
        self.lbl_banner.configure(text=insight_txt.replace("**", "").replace("*", ""))
        
        # 2. Update KPIs
        self.card_total.update_value(stats["total_battles"])
        self.card_winner.update_value(stats["most_winning_model"])
        self.card_win_rate.update_value(f"{stats['highest_win_rate']:.1f}%")
        self.card_closest.update_value(stats["closest_category"])
        
        # 3. Populate Head-to-Head grid table
        h2h_rows = []
        for idx, row in h2h_df.iterrows():
            h2h_rows.append([
                row["Model A"],
                row["Model B"],
                int(row["A Wins"]),
                int(row["B Wins"]),
                int(row["Ties"]),
                int(row["Total Battles"])
            ])
        self.table_h2h.set_data(h2h_rows)
        
        # 4. Draw Wins Bar chart
        def plot_wins(fig, ax):
            models_labels = list(win_counts.index)
            # Reorder labels to look clean: ChatGPT, Claude, Gemini, Llama, Tie
            ordered = ["ChatGPT", "Claude", "Gemini", "Llama", "Tie"]
            ordered = [m for m in ordered if m in models_labels]
            values = [win_counts[m] for m in ordered]
            
            bars = ax.bar(
                ordered,
                values,
                color=CHART_COLOR_SEQUENCE[:len(ordered)],
                width=0.5
            )
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f'{h}',
                            xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)
            ax.set_ylabel("Win Count")
            
        self.chart_wins.draw_chart(plot_wins, save_filename="Model Battle_chart.png")
        
        # 5. Draw Stacked Bar chart
        def plot_stacked(fig, ax):
            categories = list(category_wins.index)
            models_list = ["ChatGPT", "Claude", "Gemini", "Llama", "Tie"]
            
            x = np.arange(len(categories))
            bottom = np.zeros(len(categories))
            
            for idx, m in enumerate(models_list):
                if m in category_wins.columns:
                    vals = category_wins[m].values
                    ax.bar(
                        x, 
                        vals, 
                        width=0.4, 
                        bottom=bottom, 
                        label=m, 
                        color=CHART_COLOR_SEQUENCE[idx % len(CHART_COLOR_SEQUENCE)]
                    )
                    bottom += vals
                    
            ax.set_xticks(x)
            ax.set_xticklabels(categories)
            ax.set_ylabel("Win Contributions")
            ax.legend(fontsize=8)
            
        self.chart_stacked.draw_chart(plot_stacked, save_filename="Model Battle_stacked_chart.png")
