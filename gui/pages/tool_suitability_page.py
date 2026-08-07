"""
Tool & Model Suitability Page for GenAI Prompt Intelligence & Analytics System.
Displays data-driven recommendations, model suitability scores per work type,
visual comparative charts, and actionable prompt strategies.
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
from core.tool_suitability import analyze_tool_suitability

logger = get_logger()

class ToolSuitabilityPage(ctk.CTkScrollableFrame):
    """
    GUI Page providing LLM tool recommendations based on work type intelligence.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        self.active_category = "All"
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        
        # 0. Title & Description
        self.top_container = ctk.CTkFrame(self, fg_color="transparent")
        self.top_container.grid(row=0, column=0, padx=10, pady=(0, 10), sticky="ew")
        
        self.lbl_title = ctk.CTkLabel(
            master=self.top_container,
            text="Tool & Model Suitability Advisor",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.pack(anchor="w")
        
        self.lbl_subtitle = ctk.CTkLabel(
            master=self.top_container,
            text="Data-driven intelligence matching specific work categories to optimal LLM tools based on benchmark performance & NLP metrics.",
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"],
            anchor="w"
        )
        self.lbl_subtitle.pack(anchor="w", pady=(2, 0))
        
        # 1. Filter / Domain Selector Bar
        self.filter_frame = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.filter_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_filter = ctk.CTkLabel(
            self.filter_frame,
            text="Select Work Type Category:",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_primary"]
        )
        self.lbl_filter.pack(side="left", padx=(15, 10), pady=10)
        
        self.btn_all = ctk.CTkButton(
            self.filter_frame,
            text="All Work Types",
            width=110,
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            command=lambda: self.set_category_filter("All")
        )
        self.btn_all.pack(side="left", padx=4, pady=10)
        
        self.btn_coding = ctk.CTkButton(
            self.filter_frame,
            text="Coding & Tech",
            width=110,
            font=FONTS["caption_bold"],
            fg_color=COLORS["bg"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            command=lambda: self.set_category_filter("Coding")
        )
        self.btn_coding.pack(side="left", padx=4, pady=10)
        
        self.btn_explain = ctk.CTkButton(
            self.filter_frame,
            text="Explanation & Theory",
            width=140,
            font=FONTS["caption_bold"],
            fg_color=COLORS["bg"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            command=lambda: self.set_category_filter("Explanation")
        )
        self.btn_explain.pack(side="left", padx=4, pady=10)
        
        self.btn_creative = ctk.CTkButton(
            self.filter_frame,
            text="Creative Writing",
            width=120,
            font=FONTS["caption_bold"],
            fg_color=COLORS["bg"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            command=lambda: self.set_category_filter("Creative")
        )
        self.btn_creative.pack(side="left", padx=4, pady=10)
        
        self.btn_general = ctk.CTkButton(
            self.filter_frame,
            text="General QA",
            width=100,
            font=FONTS["caption_bold"],
            fg_color=COLORS["bg"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            command=lambda: self.set_category_filter("General")
        )
        self.btn_general.pack(side="left", padx=4, pady=10)
        
        self.filter_btns = {
            "All": self.btn_all,
            "Coding": self.btn_coding,
            "Explanation": self.btn_explain,
            "Creative": self.btn_creative,
            "General": self.btn_general
        }
        
        # 2. Recommendation Banner
        self.banner_rec = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=8, border_width=1, border_color=COLORS["primary"][1])
        self.banner_rec.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_rec_title = ctk.CTkLabel(
            self.banner_rec,
            text="🏆 TOP RECOMMENDED TOOL: Calculating...",
            font=FONTS["header"],
            text_color=COLORS["primary"][1],
            anchor="w"
        )
        self.lbl_rec_title.pack(anchor="w", padx=20, pady=(12, 4))
        
        self.lbl_rec_body = ctk.CTkLabel(
            self.banner_rec,
            text="Analyzing benchmark metrics...",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1050
        )
        self.lbl_rec_body.pack(anchor="w", padx=20, pady=(0, 12))
        
        # 3. KPI Cards Row
        self.kpi_container = ctk.CTkFrame(self, fg_color="transparent")
        self.kpi_container.grid(row=3, column=0, sticky="ew", pady=(0, 15))
        for col in range(4):
            self.kpi_container.grid_columnconfigure(col, weight=1)
            
        self.card_top_tool = StatCard(self.kpi_container, "Recommended Tool", "N/A")
        self.card_top_tool.grid(row=0, column=0, padx=5, sticky="nsew")
        
        self.card_score = StatCard(self.kpi_container, "Suitability Rating", "0.0%")
        self.card_score.grid(row=0, column=1, padx=5, sticky="nsew")
        
        self.card_runner = StatCard(self.kpi_container, "Runner-Up Tool", "N/A")
        self.card_runner.grid(row=0, column=2, padx=5, sticky="nsew")
        
        self.card_categories = StatCard(self.kpi_container, "Evaluated Domains", "4 Categories")
        self.card_categories.grid(row=0, column=3, padx=5, sticky="nsew")
        
        # 4. Main Section: Left Chart + Right Tool Profiles
        self.content_grid = ctk.CTkFrame(self, fg_color="transparent")
        self.content_grid.grid(row=4, column=0, sticky="nsew", padx=10, pady=(0, 15))
        self.content_grid.grid_columnconfigure(0, weight=1)
        self.content_grid.grid_columnconfigure(1, weight=1)
        
        self.chart_frame = ChartFrame(self.content_grid, title="Tool Suitability Benchmark Breakdown")
        self.chart_frame.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.profiles_frame = ctk.CTkFrame(self.content_grid, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.profiles_frame.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        self.lbl_prof_hdr = ctk.CTkLabel(
            self.profiles_frame,
            text="MODEL CAPABILITY PROFILES",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_prof_hdr.pack(anchor="w", padx=15, pady=(12, 8))
        
        self.profiles_container = ctk.CTkFrame(self.profiles_frame, fg_color="transparent")
        self.profiles_container.pack(fill="both", expand=True, padx=15, pady=(0, 12))
        
        # 5. Bottom Panel: Matrix Table
        self.bottom_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.bottom_panel.grid(row=5, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self.bottom_panel.grid_columnconfigure(0, weight=1)
        
        self.lbl_tbl_hdr = ctk.CTkLabel(
            self.bottom_panel,
            text="WORK CATEGORY SUITABILITY MATRIX & PROMPT STRATEGIES",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_tbl_hdr.pack(anchor="w", padx=15, pady=(12, 4))
        
        self.table_matrix = TableFrame(
            master=self.bottom_panel,
            headers=["Work Category", "Top Recommended Tool", "Key Advantage", "Runner-Up Tool", "Recommended Prompt Strategy"],
            rows_per_page=5
        )
        self.table_matrix.pack(fill="both", expand=True, padx=15, pady=(4, 15))
        
    def on_visible(self):
        """Computes or retrieves suitability metrics."""
        df_cl = self.state.df_clean
        if df_cl is None or df_cl.empty:
            return
            
        if "suitability" not in self.state.cache:
            res = analyze_tool_suitability(df_cl, self.state.df_records)
            self.state.cache["suitability"] = res
            
        self.load_results()
        
    def set_category_filter(self, cat_key):
        """Updates active category filter and refreshes UI components."""
        self.active_category = cat_key
        
        # Highlight active button
        for k, btn in self.filter_btns.items():
            if k == cat_key:
                btn.configure(fg_color=COLORS["primary"], text_color="#FFFFFF")
            else:
                btn.configure(fg_color=COLORS["bg"], text_color=COLORS["text_primary"])
                
        self.load_results()
        
    def load_results(self):
        """Renders suitability dashboard elements."""
        res = self.state.cache.get("suitability")
        if not res:
            return
            
        cat_recs = res["category_recommendations"]
        scores_matrix = res["suitability_scores"]
        tool_profiles = res["tool_profiles"]
        matrix_df = res["matrix_df"]
        
        # Determine current active recommendation focus
        if self.active_category in cat_recs:
            rec_info = cat_recs[self.active_category]
            top_tool = rec_info["top_model"]
            top_score = rec_info["top_score"]
            runner = rec_info["runner_up"]
            adv = rec_info["key_advantage"]
            strat = rec_info["prompt_strategy"]
            cat_name = rec_info["category_name"]
            
            banner_title = f"🏆 RECOMMENDED FOR {cat_name.upper()}: {top_tool} ({top_score}% Match)"
            banner_body = f"Key Advantage: {adv}\nStrategy: {strat}"
        else:
            # All categories overall top
            # Find tool with highest average score across categories
            avg_scores = {}
            for m in ["ChatGPT", "Claude", "Gemini", "Llama"]:
                avg_scores[m] = round(np.mean([scores_matrix[c][m] for c in scores_matrix]), 1)
            sorted_avg = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)
            top_tool, top_score = sorted_avg[0]
            runner, runner_score = sorted_avg[1]
            cat_name = "All Work Domains"
            
            banner_title = f"🏆 OVERALL MOST VERSATILE TOOL: {top_tool} ({top_score}% Overall Match)"
            banner_body = f"Across all evaluated benchmark domains (Coding, Theory, Creative Writing, & QA), {top_tool} holds the highest average suitability score ({top_score}%), followed closely by {runner} ({runner_score}%)."
            
        # Update Banner
        self.lbl_rec_title.configure(text=banner_title)
        self.lbl_rec_body.configure(text=banner_body)
        
        # Update KPIs
        self.card_top_tool.update_value(top_tool)
        self.card_score.update_value(f"{top_score}%")
        self.card_runner.update_value(runner)
        self.card_categories.update_value(f"4 Categories")
        
        # Populate Matrix Table
        rows = []
        for idx, row in matrix_df.iterrows():
            rows.append([
                row["Work Category"],
                row["Top Recommended Tool"],
                row["Key Advantage"],
                row["Runner-Up Tool"],
                row["Recommended Prompt Strategy"]
            ])
        self.table_matrix.set_data(rows)
        
        # Render Tool Capability Profiles Cards
        for child in self.profiles_container.winfo_children():
            child.destroy()
            
        models = ["ChatGPT", "Claude", "Gemini", "Llama"]
        for m in models:
            prof = tool_profiles[m]
            
            # Card Container
            card = ctk.CTkFrame(self.profiles_container, fg_color=COLORS["bg"], corner_radius=6, border_width=1, border_color=COLORS["border"][1])
            card.pack(fill="x", pady=4)
            
            # Header line: Model Name + Best Category Tag
            hdr_f = ctk.CTkFrame(card, fg_color="transparent")
            hdr_f.pack(fill="x", padx=10, pady=(8, 2))
            
            lbl_m = ctk.CTkLabel(hdr_f, text=m, font=FONTS["caption_bold"], text_color=COLORS["primary"][1])
            lbl_m.pack(side="left")
            
            lbl_tag = ctk.CTkLabel(hdr_f, text=f"Best: {prof['best_category_key']}", font=FONTS["caption"], text_color=COLORS["text_secondary"])
            lbl_tag.pack(side="right")
            
            # Suitability Progress Bar
            cur_cat_score = prof["scores_by_category"].get(self.active_category, prof["overall_suitability"]) if self.active_category != "All" else prof["overall_suitability"]
            
            p_frame = ctk.CTkFrame(card, fg_color="transparent")
            p_frame.pack(fill="x", padx=10, pady=(2, 4))
            
            lbl_score_pct = ctk.CTkLabel(p_frame, text=f"Suitability: {cur_cat_score}%", font=FONTS["caption"], text_color=COLORS["text_primary"])
            lbl_score_pct.pack(side="left")
            
            pbar = ctk.CTkProgressBar(p_frame, height=8, progress_color=COLORS["primary"])
            pbar.pack(side="right", fill="x", expand=True, padx=(10, 0))
            pbar.set(cur_cat_score / 100.0)
            
            # Key Strengths text
            strengths_str = " • " + "\n • ".join(prof["strengths"])
            lbl_st = ctk.CTkLabel(card, text=strengths_str, font=("Segoe UI", 9), text_color=COLORS["text_secondary"], justify="left")
            lbl_st.pack(anchor="w", padx=10, pady=(0, 8))
            
        # Draw Chart
        def plot_chart(fig, ax):
            categories = ["Coding", "Explanation", "Creative", "General"]
            x = np.arange(len(categories))
            width = 0.18
            
            for idx, m in enumerate(models):
                scores = [scores_matrix[c][m] for c in categories]
                rects = ax.bar(
                    x + (idx - 1.5) * width, 
                    scores, 
                    width, 
                    label=m,
                    color=CHART_COLOR_SEQUENCE[idx % len(CHART_COLOR_SEQUENCE)]
                )
                
            ax.set_ylabel("Suitability Score (%)")
            ax.set_xticks(x)
            ax.set_xticklabels(["Coding", "Theory", "Creative", "General QA"])
            ax.set_ylim(40, 105)
            ax.legend(fontsize=8, loc="upper right")
            
        self.chart_frame.draw_chart(plot_chart, save_filename="Tool Suitability_chart.png")
