"""
Prompt Clustering Page for GenAI Prompt Intelligence & Analytics System.
Partitions user prompts into clusters using K-Means and reduces dimensions with PCA for 2D visualization.
Displays elbow charts, cluster keyword tables, and filterable assignment grids.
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
from core.clustering import compute_clustering

logger = get_logger()

class ClusteringPage(ctk.CTkScrollableFrame):
    """
    Prompt Clustering and PCA projection visualizer page.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1) # Main panels
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Visual Prompt Cluster Map (K-Means + PCA)",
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
            text="💡 Plain-English Concept: K-Means Clustering groups user prompts into natural clusters based on similarity. PCA reduces multi-dimensional text features into a 2D visual map where dots close to each other represent similar prompt topics.",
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
            text="Number of Clusters (K):", 
            font=FONTS["caption_bold"], 
            text_color=COLORS["text_secondary"]
        )
        self.lbl_slider.pack(side="left", padx=(20, 10), pady=12)
        
        self.slider_val = ctk.IntVar(value=4)
        self.lbl_val = ctk.CTkLabel(
            self.controls_panel,
            text="4",
            font=FONTS["body_bold"],
            text_color=COLORS["primary"][1],
            width=20
        )
        self.lbl_val.pack(side="left", padx=2, pady=12)
        
        self.slider = ctk.CTkSlider(
            self.controls_panel,
            from_=2,
            to=8,
            number_of_steps=6,
            variable=self.slider_val,
            command=self._on_slider_changed,
            progress_color=COLORS["primary"]
        )
        self.slider.pack(side="left", padx=10, pady=12)
        
        self.btn_run = ctk.CTkButton(
            self.controls_panel,
            text="Partition Clusters",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.trigger_clustering
        )
        self.btn_run.pack(side="left", padx=20, pady=12)
        
        # 2. Main Double-Column Layout
        # Left column: 2D Scatter plot
        # Right column: Elbow Chart + Cluster Stats Table
        self.panels_container = ctk.CTkFrame(self, fg_color="transparent")
        self.panels_container.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 15))
        self.panels_container.grid_columnconfigure(0, weight=1)
        self.panels_container.grid_columnconfigure(1, weight=1)
        self.panels_container.grid_rowconfigure(0, weight=1)
        
        self.chart_scatter = ChartFrame(self.panels_container, title="2D Cluster Projection (PCA Reduction)")
        self.chart_scatter.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.right_col = ctk.CTkFrame(self.panels_container, fg_color="transparent")
        self.right_col.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        self.right_col.grid_columnconfigure(0, weight=1)
        self.right_col.grid_rowconfigure(0, weight=1)
        self.right_col.grid_rowconfigure(1, weight=1)
        
        self.chart_elbow = ChartFrame(self.right_col, title="Elbow Method Curve (Inertia vs. K)")
        self.chart_elbow.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        
        self.table_stats = TableFrame(
            master=self.right_col,
            headers=["Cluster ID", "Documents Size", "Centroid Key Terms"],
            rows_per_page=4
        )
        self.table_stats.grid(row=1, column=0, sticky="nsew")
        
        # 3. Bottom Grid: Prompt assignment view + filters
        self.assignments_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.assignments_panel.grid(row=4, column=0, sticky="nsew", padx=10)
        self.assignments_panel.grid_columnconfigure(0, weight=1)
        self.assignments_panel.grid_rowconfigure(1, weight=1)
        
        # Assignments Filter bar
        self.assign_bar = ctk.CTkFrame(self.assignments_panel, fg_color="transparent")
        self.assign_bar.grid(row=0, column=0, sticky="ew", padx=15, pady=(8, 4))
        
        self.lbl_filter = ctk.CTkLabel(
            self.assign_bar, 
            text="Filter assignments by Cluster:", 
            font=FONTS["caption_bold"], 
            text_color=COLORS["text_secondary"]
        )
        self.lbl_filter.pack(side="left", padx=5)
        
        self.cluster_filter = ctk.CTkOptionMenu(
            self.assign_bar,
            values=["All Clusters"],
            command=self._on_filter_changed,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["hover"]
        )
        self.cluster_filter.pack(side="left", padx=10)
        
        self.table_assignments = TableFrame(
            master=self.assignments_panel,
            headers=["Doc ID", "Assigned Cluster", "Prompt Text Context"],
            rows_per_page=5
        )
        self.table_assignments.grid(row=1, column=0, sticky="nsew", padx=15, pady=(4, 12))
        
        self.loading = LoadingOverlay(self, message="Running K-Means Partitioning...")
        
    def on_visible(self):
        """Loads cached clusters on show."""
        if "clustering" in self.state.cache:
            self.load_results()
        else:
            self.trigger_clustering()
            
    def _on_slider_changed(self, val):
        self.lbl_val.configure(text=str(int(val)))
        
    def trigger_clustering(self):
        """Fits KMeans on background thread."""
        self.loading.show()
        threading.Thread(target=self.run_clustering_model, daemon=True).start()
        
    def run_clustering_model(self):
        """Thread worker fitting KMeans."""
        try:
            # Check vectorizer
            if self.state.tfidf_matrix is None or self.state.vectorizer is None:
                from sklearn.feature_extraction.text import TfidfVectorizer
                texts = self.state.df_clean["clean_text"].tolist()
                vec = TfidfVectorizer(max_features=None)
                tfidf = vec.fit_transform(texts)
                self.state.vectorizer = vec
                self.state.tfidf_matrix = tfidf
                
            k = int(self.slider_val.get())
            cluster_res = compute_clustering(self.state.tfidf_matrix, self.state.vectorizer, k=k)
            
            self.state.cache["clustering"] = cluster_res
            self.state.cache[f"clustering_{k}"] = cluster_res
            
            self.after(0, self.load_results)
        except Exception as e:
            logger.error(f"Error computing clustering: {e}", exc_info=True)
        finally:
            self.after(0, self.loading.hide)
            
    def load_results(self):
        """Draws scatter plots, elbow lines, and tables."""
        k = int(self.slider_val.get())
        cache_key = f"clustering_{k}" if f"clustering_{k}" in self.state.cache else "clustering"
        res = self.state.cache.get(cache_key)
        
        if not res:
            return
            
        labels = res["labels"]
        pca_coords = res["pca_coords"]
        keywords = res["cluster_keywords"]
        sizes = res["cluster_sizes"]
        elbow_data = res["elbow_data"]
        
        # 1. Update dropdown filter choices
        filter_choices = ["All Clusters"] + [f"Cluster #{i}" for i in range(k)]
        self.cluster_filter.configure(values=filter_choices)
        self.cluster_filter.set("All Clusters")
        
        # 2. Populate stats table
        stats_rows = []
        for i in range(k):
            kw_str = ", ".join(keywords.get(i, []))
            stats_rows.append([f"Cluster #{i}", sizes.get(i, 0), kw_str])
        self.table_stats.set_data(stats_rows)
        
        # 3. Populate assignments grid table
        self.all_assignments = []
        for idx, lbl in enumerate(labels):
            prompt = self.state.df_clean.iloc[idx]["Prompt"]
            prompt_short = prompt[:90] + ("..." if len(prompt) > 90 else "")
            self.all_assignments.append([int(idx), f"Cluster #{lbl}", prompt_short])
            
        self.table_assignments.set_data(self.all_assignments)
        
        # 4. Draw 2D Scatter Chart
        def plot_scatter(fig, ax):
            for i in range(k):
                pts = pca_coords[labels == i]
                ax.scatter(
                    pts[:, 0], 
                    pts[:, 1], 
                    label=f"Cluster {i}", 
                    color=CHART_COLOR_SEQUENCE[i % len(CHART_COLOR_SEQUENCE)],
                    alpha=0.8,
                    edgecolors="none",
                    s=40
                )
            ax.set_xlabel("PCA component 1")
            ax.set_ylabel("PCA component 2")
            ax.legend(fontsize=8)
            
        # 5. Draw Elbow Chart
        def plot_elbow(fig, ax):
            if not elbow_data:
                ax.text(0.5, 0.5, "Elbow data missing", ha="center", va="center")
                return
            ks = [d["k"] for d in elbow_data]
            inertias = [d["inertia"] for d in elbow_data]
            ax.plot(ks, inertias, marker="o", linestyle="-", color=COLORS["primary"][1], linewidth=2)
            ax.axvline(x=k, linestyle="--", color=COLORS["warning"][1], alpha=0.8, label=f"Current K={k}")
            ax.set_xlabel("Number of Clusters (K)")
            ax.set_ylabel("Inertia (WCSS)")
            ax.legend(fontsize=8)
            
        self.chart_scatter.draw_chart(plot_scatter, save_filename="Clustering_chart.png")
        self.chart_elbow.draw_chart(plot_elbow, save_filename="Clustering_elbow_chart.png")
        
    def _on_filter_changed(self, choice):
        """Filters prompt assignment rows by selected cluster ID."""
        if choice == "All Clusters":
            self.table_assignments.set_data(self.all_assignments)
        else:
            filtered = [row for row in self.all_assignments if row[1] == choice]
            self.table_assignments.set_data(filtered)
