"""
Visualization Center Page for GenAI Prompt Intelligence & Analytics System.
Aggregates generated Matplotlib charts into a central thumbnail gallery.
Supports filtering by chart type/source, click-to-navigate triggers, and ZIP exports.
"""
import os
import zipfile
import customtkinter as ctk
from PIL import Image
from gui.theme import COLORS, FONTS, SHAPES

class VisualizationCenterPage(ctk.CTkFrame):
    """
    Gallery view page for all generated charts.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState = app_controller.app_state
        
        self.export_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "output", "exports"
        )
        os.makedirs(self.export_dir, exist_ok=True)
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1) # Gallery scroll takes space
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Visualization Center Gallery",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # 1. Filter Panel
        self.filter_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.filter_panel.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_source = ctk.CTkLabel(self.filter_panel, text="Source Module:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_source.pack(side="left", padx=(15, 5), pady=12)
        
        self.source_filter = ctk.CTkOptionMenu(
            self.filter_panel,
            values=["All Modules", "Keywords", "N-Grams", "Topics", "Clustering", "Classification", "Similarity", "Sentiment", "Model Battle"],
            command=self._on_filter_changed,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"]
        )
        self.source_filter.pack(side="left", padx=5, pady=12)
        
        self.lbl_type = ctk.CTkLabel(self.filter_panel, text="Chart Type:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_type.pack(side="left", padx=(15, 5), pady=12)
        
        self.type_filter = ctk.CTkOptionMenu(
            self.filter_panel,
            values=["All Types", "Bar Chart", "Scatter Plot", "Heatmap", "Pie/Donut Chart"],
            command=self._on_filter_changed,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"]
        )
        self.type_filter.pack(side="left", padx=5, pady=12)
        
        self.btn_zip = ctk.CTkButton(
            self.filter_panel,
            text="Export All Charts (ZIP)",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.zip_all_charts
        )
        self.btn_zip.pack(side="right", padx=15, pady=12)
        
        # 2. Main Scroll Gallery (Grid layout of thumbnails)
        self.gallery_scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.gallery_scroll.grid(row=2, column=0, sticky="nsew", padx=10)
        self.gallery_scroll.grid_columnconfigure(0, weight=1)
        self.gallery_scroll.grid_columnconfigure(1, weight=1)
        self.gallery_scroll.grid_columnconfigure(2, weight=1)
        
        # Metadata mapping charts to files, pages, and descriptors
        self.all_visualizations = [
            {"name": "Word Cloud", "file": "Keywords_chart.png", "page": "keyword", "source": "Keywords", "type": "Pie/Donut Chart", "desc": "Visual representation of vocabulary frequency weights."},
            {"name": "Word Frequency Bar", "file": "Keywords_freq_chart.png", "page": "keyword", "source": "Keywords", "type": "Bar Chart", "desc": "Top 20 most frequent prompt terms."},
            {"name": "N-Gram Distribution", "file": "N-Grams_chart.png", "page": "ngram", "source": "N-Grams", "type": "Bar Chart", "desc": "Top horizontal frequency distributions (Unigrams/Bigrams/Trigrams)."},
            {"name": "N-Gram Comparison", "file": "N-Grams_compare_chart.png", "page": "ngram", "source": "N-Grams", "type": "Bar Chart", "desc": "Comparative grouped bar chart: Prompts vs Reviews."},
            {"name": "Topic Popularity", "file": "Topics_chart.png", "page": "topic", "source": "Topics", "type": "Bar Chart", "desc": "Dominant LDA topic sizes mapped across prompts."},
            {"name": "2D Cluster Scatter", "file": "Clustering_chart.png", "page": "clustering", "source": "Clustering", "type": "Scatter Plot", "desc": "PCA-reduced coordinate scatter mapping cluster groups."},
            {"name": "Optimal K Elbow", "file": "Clustering_elbow_chart.png", "page": "clustering", "source": "Clustering", "type": "Scatter Plot", "desc": "Elbow method WCSS line showing clustering inflections."},
            {"name": "Confusion Heatmap (MNB)", "file": "Classification_MNB_chart.png", "page": "classification", "source": "Classification", "type": "Heatmap", "desc": "Multinomial Naive Bayes prediction mapping targets."},
            {"name": "Confusion Heatmap (RF)", "file": "Classification_RF_chart.png", "page": "classification", "source": "Classification", "type": "Heatmap", "desc": "Random Forest prediction mapping accuracy outputs."},
            {"name": "Feature Importances", "file": "Classification_Feat_chart.png", "page": "classification", "source": "Classification", "type": "Bar Chart", "desc": "Relative word Gini importance computed in RF model."},
            {"name": "Classifier Benchmarks", "file": "Classification_Comp_chart.png", "page": "classification", "source": "Classification", "type": "Bar Chart", "desc": "Side-by-side performance benchmarks (MNB vs RF)."},
            {"name": "Similarity Matrix Heatmap", "file": "Similarity_chart.png", "page": "similarity", "source": "Similarity", "type": "Heatmap", "desc": "Vivid cosine similarity grid of first 40 prompt pairs."},
            {"name": "Word Association Bubble", "file": "Association_chart.png", "page": "association", "source": "Association", "type": "Scatter Plot", "desc": "Support vs. Confidence rules (diameter = rule lift value)."},
            {"name": "Review Sentiment Donut", "file": "Sentiment_chart.png", "page": "sentiment", "source": "Sentiment", "type": "Pie/Donut Chart", "desc": "VADER positive, neutral, and negative segments breakdown."},
            {"name": "Sentiment by Model Mention", "file": "Sentiment_Model_chart.png", "page": "sentiment", "source": "Sentiment", "type": "Bar Chart", "desc": "Review compound counts grouped by model name mentions."},
            {"name": "Overall Battle wins", "file": "Model Battle_chart.png", "page": "battle", "source": "Model Battle", "type": "Bar Chart", "desc": "Total winning frequencies aggregated in comparison polls."},
            {"name": "Wins Allocation stacked", "file": "Model Battle_stacked_chart.png", "page": "battle", "source": "Model Battle", "type": "Bar Chart", "desc": "Category contributions stacked by model win rates."}
        ]
        
        self.thumbnail_widgets = []
        
    def on_visible(self):
        """Loads and filters thumbnail panels."""
        # Auto-create output folder files by triggering saving callbacks in Matplotlib charts
        # We can trigger saving automatically from our widgets!
        # But for now, let's load what exists
        self.render_gallery()
        
    def _on_filter_changed(self, val):
        self.render_gallery()
        
    def render_gallery(self):
        """Builds thumbnail panels based on active dropdown selections."""
        for w in self.thumbnail_widgets:
            w.destroy()
        self.thumbnail_widgets.clear()
        
        src_flt = self.source_filter.get()
        typ_flt = self.type_filter.get()
        
        col = 0
        row = 0
        
        for item in self.all_visualizations:
            # Filter matches
            if src_flt != "All Modules" and item["source"] != src_flt:
                continue
            if typ_flt != "All Types" and item["type"] != typ_flt:
                continue
                
            # Render card
            card = ctk.CTkFrame(self.gallery_scroll, fg_color=COLORS["card"], corner_radius=SHAPES["button_radius"])
            card.grid(row=row, column=col, padx=8, pady=8, sticky="nsew")
            self.thumbnail_widgets.append(card)
            
            # Text headers
            lbl_title = ctk.CTkLabel(card, text=item["name"].upper(), font=FONTS["caption_bold"], text_color=COLORS["primary"][1])
            lbl_title.pack(anchor="w", padx=15, pady=(10, 2))
            
            # Find pre-saved file
            img_path = os.path.join(self.export_dir, item["file"])
            
            ctk_img = None
            if os.path.exists(img_path):
                try:
                    pil_img = Image.open(img_path)
                    # Create small preview image
                    ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(280, 180))
                except Exception as e:
                    logger.error(f"Error loading image thumbnail: {e}")
                    
            if ctk_img:
                # Clickable image button
                btn_img = ctk.CTkButton(
                    master=card,
                    text="",
                    image=ctk_img,
                    fg_color="transparent",
                    hover_color=COLORS["hover"],
                    command=lambda page_key=item["page"]: self.app.show_page(page_key)
                )
                btn_img.pack(fill="both", expand=True, padx=10, pady=5)
            else:
                # Placeholder frame
                placeholder = ctk.CTkFrame(card, fg_color=COLORS["bg"], height=180, corner_radius=6)
                placeholder.pack(fill="x", padx=10, pady=5)
                
                lbl_pl = ctk.CTkLabel(
                    placeholder,
                    text="📉\nChart not generated yet\nClick to go to page & run fit",
                    font=FONTS["caption"],
                    text_color=COLORS["text_secondary"],
                    justify="center"
                )
                lbl_pl.place(relx=0.5, rely=0.5, anchor="center")
                
                # Make placeholder box itself clickable
                # We can overlay a button or bind mouse clicks
                placeholder.bind("<Button-1>", lambda event, page_key=item["page"]: self.app.show_page(page_key))
                lbl_pl.bind("<Button-1>", lambda event, page_key=item["page"]: self.app.show_page(page_key))
                
            # Details Caption
            lbl_desc = ctk.CTkLabel(card, text=item["desc"], font=FONTS["caption"], text_color=COLORS["text_secondary"], wraplength=280, justify="left")
            lbl_desc.pack(anchor="w", padx=15, pady=(2, 10))
            
            # Advance grid coordinates
            col += 1
            if col > 2:
                col = 0
                row += 1
                
        # If no thumbnails match filters, show a message
        if not self.thumbnail_widgets:
            lbl_empty = ctk.CTkLabel(
                self.gallery_scroll,
                text="No charts match the active filters.",
                font=FONTS["subheader"],
                text_color=COLORS["text_secondary"]
            )
            lbl_empty.pack(pady=40)
            self.thumbnail_widgets.append(lbl_empty)
            
    def zip_all_charts(self):
        """Zips all pre-saved PNG figures under exports folder."""
        zip_path = os.path.join(self.export_dir, "analytics_charts_bundle.zip")
        
        # Get list of images
        images = [f for f in os.listdir(self.export_dir) if f.endswith(".png")]
        if not images:
            self.app.update_status("⚠️ No charts generated yet. Run the full pipeline first.")
            return
            
        try:
            with zipfile.ZipFile(zip_path, "w") as zipf:
                for img in images:
                    full_p = os.path.join(self.export_dir, img)
                    zipf.write(full_p, img)
                    
            self.app.update_status(f"Exported {len(images)} charts to ZIP bundle: {os.path.basename(zip_path)}")
        except Exception as e:
            logger.error(f"Error zipping charts: {e}")
            self.app.update_status(f"⚠️ Failed to create ZIP bundle: {e}")
