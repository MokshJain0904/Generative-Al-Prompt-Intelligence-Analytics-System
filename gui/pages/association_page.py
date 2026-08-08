"""
Association Rules Mining Page for GenAI Prompt Intelligence & Analytics System.
Extracts logical word associations from prompt baskets using Mlxtend's Apriori.
Displays support-vs-confidence bubble charts, frequent itemsets, and rules tables.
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
from core.association_rules import mine_association_rules
from core.insight_generator import generate_association_insights

logger = get_logger()

class AssociationPage(ctk.CTkScrollableFrame):
    """
    Apriori association rule visualizer and tuner page.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid Layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1) # Bottom panel rules table takes space
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Smart Word Association Patterns (Apriori Mining)",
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
            text="💡 Plain-English Concept: Apriori Association Mining finds words that frequently co-occur in user prompts (e.g. if a prompt mentions 'Python', it has an 80% chance of also mentioning 'function'). This helps optimize prompt suggestions and auto-completion.",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_exp.pack(padx=15, pady=12, anchor="w")
        
        # 1. Slider controls panel
        self.controls_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.controls_panel.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        # Support Slider
        self.lbl_support = ctk.CTkLabel(
            self.controls_panel, 
            text="Min Support:", 
            font=FONTS["caption_bold"], 
            text_color=COLORS["text_secondary"]
        )
        self.lbl_support.pack(side="left", padx=(15, 5), pady=12)
        
        self.support_val = ctk.DoubleVar(value=0.03)
        self.lbl_supp_num = ctk.CTkLabel(self.controls_panel, text="0.03", font=FONTS["body_bold"], text_color=COLORS["primary"][1], width=35)
        self.lbl_supp_num.pack(side="left", padx=2)
        
        self.slider_supp = ctk.CTkSlider(
            self.controls_panel,
            from_=0.01,
            to=0.15,
            variable=self.support_val,
            command=self._on_supp_changed,
            progress_color=COLORS["primary"],
            width=130
        )
        self.slider_supp.pack(side="left", padx=5, pady=12)
        
        # Confidence Slider
        self.lbl_confidence = ctk.CTkLabel(
            self.controls_panel, 
            text="Min Confidence:", 
            font=FONTS["caption_bold"], 
            text_color=COLORS["text_secondary"]
        )
        self.lbl_confidence.pack(side="left", padx=(15, 5), pady=12)
        
        self.confidence_val = ctk.DoubleVar(value=0.10)
        self.lbl_conf_num = ctk.CTkLabel(self.controls_panel, text="0.10", font=FONTS["body_bold"], text_color=COLORS["primary"][1], width=35)
        self.lbl_conf_num.pack(side="left", padx=2)
        
        self.slider_conf = ctk.CTkSlider(
            self.controls_panel,
            from_=0.05,
            to=0.60,
            variable=self.confidence_val,
            command=self._on_conf_changed,
            progress_color=COLORS["primary"],
            width=130
        )
        self.slider_conf.pack(side="left", padx=5, pady=12)
        
        # Mine Button
        self.btn_mine = ctk.CTkButton(
            self.controls_panel,
            text="Mine Association Rules",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.trigger_mining
        )
        self.btn_mine.pack(side="left", padx=20, pady=12)
        
        # 2. Natural Language Takeaways Banner
        self.banner_insight = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=8, border_width=1, border_color=COLORS["primary"][1])
        self.banner_insight.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_banner = ctk.CTkLabel(
            self.banner_insight,
            text="Mining association insights...",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_banner.pack(anchor="w", padx=20, pady=10)
        
        # 3. Main Double-Column Layout
        # Left side: Support vs Confidence Bubble plot
        # Right side: Frequent Itemsets Table
        self.visuals_container = ctk.CTkFrame(self, fg_color="transparent")
        self.visuals_container.grid(row=4, column=0, sticky="nsew", padx=10, pady=(0, 15))
        self.visuals_container.grid_columnconfigure(0, weight=1)
        self.visuals_container.grid_columnconfigure(1, weight=1)
        self.visuals_container.grid_rowconfigure(0, weight=1)
        
        self.chart_bubble = ChartFrame(self.visuals_container, title="Rules Space (Bubble size/color = Lift)")
        self.chart_bubble.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.table_itemsets = TableFrame(
            master=self.visuals_container,
            headers=["Rank", "Frequent Itemset Group", "Support Score"],
            rows_per_page=6
        )
        self.table_itemsets.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        # 3. Bottom Row: Full Rules Table
        self.bottom_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.bottom_panel.grid(row=5, column=0, sticky="nsew", padx=10)
        self.bottom_panel.grid_columnconfigure(0, weight=1)
        self.bottom_panel.grid_rowconfigure(0, weight=1)
        
        self.table_rules = TableFrame(
            master=self.bottom_panel,
            headers=["Antecedent (If X)", "Consequent (Then Y)", "Support", "Confidence", "Lift Value"],
            rows_per_page=5
        )
        self.table_rules.grid(row=0, column=0, sticky="nsew", padx=15, pady=(15, 12))
        
        self.loading = LoadingOverlay(self, message="Running Apriori basket logic...")
        
    def on_visible(self):
        """Loads cache if present."""
        if "association" in self.state.cache:
            self.load_results()
        else:
            self.trigger_mining()
            
    def _on_supp_changed(self, val):
        self.lbl_supp_num.configure(text=f"{val:.2f}")
        
    def _on_conf_changed(self, val):
        self.lbl_conf_num.configure(text=f"{val:.2f}")
        
    def trigger_mining(self):
        """Mines rules on background thread."""
        self.loading.show()
        threading.Thread(target=self.run_rules_mining, daemon=True).start()
        
    def run_rules_mining(self):
        """Thread worker."""
        try:
            df_cl = self.state.df_clean
            if df_cl is None or df_cl.empty:
                self.after(0, self.loading.hide)
                return
                
            supp = self.support_val.get()
            conf = self.confidence_val.get()
            
            # Run mining
            res = mine_association_rules(df_cl["lemmatized"].tolist(), min_support=supp, min_confidence=conf)
            
            self.state.cache["association"] = res
            self.state.cache[f"association_{supp}_{conf}"] = res
            
            self.after(0, self.load_results)
        except Exception as e:
            logger.error(f"Error mining association rules: {e}")
        finally:
            self.after(0, self.loading.hide)
            
    def load_results(self):
        """Draws scatter charts and populates lists."""
        supp = self.support_val.get()
        conf = self.confidence_val.get()
        
        # Check cache
        cache_key = f"association_{supp}_{conf}" if f"association_{supp}_{conf}" in self.state.cache else "association"
        res = self.state.cache.get(cache_key)
        
        if not res:
            return
            
        # Update banner
        insight_txt = generate_association_insights(res)
        self.lbl_banner.configure(text=insight_txt.replace("**", "").replace("*", ""))
            
        freq_df = res["frequent_itemsets"]
        rules_df = res["rules"]
        
        # 1. Frequent Itemsets list
        itemset_rows = []
        for idx, row in freq_df.iterrows():
            itemset_rows.append([idx + 1, row["itemsets"], row["support"]])
        self.table_itemsets.set_data(itemset_rows)
        
        # 2. Association Rules table (sort by lift descending)
        sorted_rules = rules_df.sort_values(by="lift", ascending=False).reset_index(drop=True)
        rules_rows = []
        for idx, row in sorted_rules.iterrows():
            rules_rows.append([
                row["antecedents"],
                row["consequents"],
                row["support"],
                f"{row['confidence']*100:.1f}%" if isinstance(row["confidence"], float) else row["confidence"],
                row["lift"]
            ])
        self.table_rules.set_data(rules_rows)
        
        # 3. Support vs Confidence Bubble chart (scatter where sizes = lift * 80)
        def plot_bubble(fig, ax):
            if rules_df.empty:
                ax.text(0.5, 0.5, "No association rules found.\nTry decreasing Support/Confidence.", ha="center", va="center")
                return
                
            supports = rules_df["support"]
            confidences = rules_df["confidence"]
            lifts = rules_df["lift"]
            
            # Map bubble size to lift
            sizes = lifts * 70
            
            sc = ax.scatter(
                supports, 
                confidences, 
                s=sizes, 
                c=lifts, 
                cmap="viridis" if self.state.theme == "dark" else "plasma",
                alpha=0.7,
                edgecolors="none"
            )
            
            # Include colorbar
            fig.colorbar(sc, ax=ax, label="Lift")
            
            ax.set_xlabel("Support")
            ax.set_ylabel("Confidence")
            
        self.chart_bubble.draw_chart(plot_bubble, save_filename="Association_chart.png")
