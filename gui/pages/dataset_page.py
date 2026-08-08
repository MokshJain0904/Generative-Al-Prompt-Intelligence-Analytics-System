"""
Dataset Page for GenAI Prompt Intelligence & Analytics System.
Displays dataset insights, topic domain intelligence, and full database records in a paginated table.
Supports dataset upload (CSV, TXT, JSON, Parquet, TSV), search, record filters, and CSV exports.
"""
import os
import threading
import pandas as pd
import customtkinter as ctk
from tkinter import filedialog
from gui.theme import COLORS, FONTS, SHAPES
from gui.widgets.table_frame import TableFrame
from gui.widgets.stat_card import StatCard
from utils.state import AppState
from utils.logger import get_logger
from core.data_parser import parse_uploaded_dataset, save_dataframe_to_dataset_txt
from core.preprocessing import filter_english_records, preprocess_dataframe
from core.insight_generator import generate_dataset_overview_insights

logger = get_logger()

class DatasetPage(ctk.CTkScrollableFrame):
    """
    Page displaying dataset overview insights, topic classification, and paginated records table.
    Supports uploading new dataset files and real-time filtering.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout configuration
        self.grid_columnconfigure(0, weight=1)
        
        # 1. Header Frame (Title + Upload Button)
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.header_frame.grid(row=0, column=0, padx=10, pady=(0, 10), sticky="ew")
        self.header_frame.grid_columnconfigure(0, weight=1)
        
        self.lbl_title = ctk.CTkLabel(
            master=self.header_frame,
            text="Dataset Overview & Ingestion",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, sticky="w")
        
        self.btn_upload = ctk.CTkButton(
            master=self.header_frame,
            text="📂 Upload New Dataset",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.upload_dataset
        )
        self.btn_upload.grid(row=0, column=1, sticky="e", padx=(10, 0))
        
        # 2. Dataset Topic & Insights Overview Card
        self.insights_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.insights_panel.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        self.insights_panel.grid_columnconfigure(0, weight=1)
        
        # Section Header
        self.lbl_insights_hdr = ctk.CTkLabel(
            self.insights_panel,
            text="DATASET TOPIC & INSIGHTS SUMMARY",
            font=FONTS["caption_bold"],
            text_color=COLORS["primary"][1]
        )
        self.lbl_insights_hdr.pack(anchor="w", padx=15, pady=(12, 6))
        
        # KPI Stat Cards Container inside Insights Panel
        self.kpi_grid = ctk.CTkFrame(self.insights_panel, fg_color="transparent")
        self.kpi_grid.pack(fill="x", padx=10, pady=(0, 10))
        for col in range(4):
            self.kpi_grid.grid_columnconfigure(col, weight=1)
            
        self.card_topic = StatCard(self.kpi_grid, "Topic Domain", "Analyzing...")
        self.card_topic.grid(row=0, column=0, padx=4, pady=4, sticky="nsew")
        
        self.card_total = StatCard(self.kpi_grid, "Total Records", "0")
        self.card_total.grid(row=0, column=1, padx=4, pady=4, sticky="nsew")
        
        self.card_vocab = StatCard(self.kpi_grid, "Vocabulary Tokens", "0")
        self.card_vocab.grid(row=0, column=2, padx=4, pady=4, sticky="nsew")
        
        self.card_winner = StatCard(self.kpi_grid, "Leading Winner Model", "N/A")
        self.card_winner.grid(row=0, column=3, padx=4, pady=4, sticky="nsew")
        
        # Executive Summary Textbox
        self.txt_summary = ctk.CTkTextbox(
            self.insights_panel,
            height=85,
            fg_color=COLORS["bg"],
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            wrap="word"
        )
        self.txt_summary.pack(fill="x", padx=15, pady=(0, 15))
        
        # 3. Filter Control Panel
        self.filter_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.filter_panel.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        # Search Box
        self.lbl_search = ctk.CTkLabel(self.filter_panel, text="Search Prompt:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_search.pack(side="left", padx=(15, 5), pady=12)
        
        self.search_val = ctk.StringVar()
        self.search_val.trace_add("write", self._on_filter_changed)
        self.entry_search = ctk.CTkEntry(
            self.filter_panel,
            placeholder_text="Enter text to search...",
            textvariable=self.search_val,
            width=200,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["bg"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"]
        )
        self.entry_search.pack(side="left", padx=5, pady=12)
        
        # Type Filter
        self.lbl_type = ctk.CTkLabel(self.filter_panel, text="Record Type:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_type.pack(side="left", padx=(15, 5), pady=12)
        
        self.type_filter = ctk.CTkOptionMenu(
            self.filter_panel,
            values=["All", "Comparison", "Review"],
            command=self._on_filter_changed_option,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["hover"]
        )
        self.type_filter.pack(side="left", padx=5, pady=12)
        
        # Winner Filter
        self.lbl_winner = ctk.CTkLabel(self.filter_panel, text="Winner Model:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_winner.pack(side="left", padx=(15, 5), pady=12)
        
        self.winner_filter = ctk.CTkOptionMenu(
            self.filter_panel,
            values=["All", "ChatGPT", "Claude", "Gemini", "Llama", "Tie"],
            command=self._on_filter_changed_option,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["hover"]
        )
        self.winner_filter.pack(side="left", padx=5, pady=12)
        
        # Reset button
        self.btn_reset = ctk.CTkButton(
            self.filter_panel,
            text="Reset Filters",
            width=90,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["bg"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            command=self.reset_filters
        )
        self.btn_reset.pack(side="right", padx=15, pady=12)
        
        # 4. Main Paginated Grid Table
        self.table = TableFrame(
            master=self,
            headers=["ID", "Type", "Prompt / Review", "Response", "Winner"],
            rows_per_page=15
        )
        self.table.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        # 5. Actions Row
        self.actions_container = ctk.CTkFrame(self, fg_color="transparent")
        self.actions_container.grid(row=4, column=0, sticky="ew", padx=10)
        
        self.btn_export = ctk.CTkButton(
            master=self.actions_container,
            text="Export Filtered CSV",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_csv
        )
        self.btn_export.pack(side="right")
        
        self.lbl_records_found = ctk.CTkLabel(
            master=self.actions_container,
            text="Records Found: 0",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_records_found.pack(side="left")
        
        self.filtered_df = pd.DataFrame()
        
    def on_visible(self):
        """Refreshes active records and insights overview."""
        self.update_insights_card()
        self.apply_filters()
        
    def update_insights_card(self):
        """Fetches natural language topic and statistical insights from AppState."""
        df_rec = self.state.df_records
        df_cl = self.state.df_clean
        
        insights = generate_dataset_overview_insights(df_rec, df_cl)
        
        self.card_topic.update_value(insights.get("topic_domain", "N/A"))
        self.card_total.update_value(f"{insights.get('total_records', 0):,}")
        self.card_vocab.update_value(f"{insights.get('vocab_size', 0):,}")
        self.card_winner.update_value(insights.get("top_winner", "N/A"))
        
        # Update summary text
        self.txt_summary.configure(state="normal")
        self.txt_summary.delete("1.0", "end")
        self.txt_summary.insert("1.0", insights.get("executive_summary", ""))
        self.txt_summary.configure(state="disabled")
        
    def upload_dataset(self):
        """Opens a file dialog for user to upload a new dataset file."""
        file_path = filedialog.askopenfilename(
            title="Select Dataset File to Upload",
            filetypes=[
                ("Supported Datasets", "*.csv *.txt *.json *.parquet *.tsv *.xlsx"),
                ("CSV Files", "*.csv"),
                ("Text Blocks", "*.txt"),
                ("JSON Files", "*.json *.jsonl"),
                ("Parquet Files", "*.parquet"),
                ("All Files", "*.*")
            ]
        )
        if not file_path:
            return
            
        logger.info(f"User selected new dataset file to upload: {file_path}")
        self.app.update_status(f"Ingesting dataset from {os.path.basename(file_path)}...")
        
        # Run background ingestion thread
        threading.Thread(target=self._process_uploaded_file, args=(file_path,), daemon=True).start()
        
    def _process_uploaded_file(self, file_path):
        """Processes the uploaded dataset file on a background thread."""
        try:
            # 1. Parse raw uploaded file
            df_new = parse_uploaded_dataset(file_path)
            if df_new.empty:
                self.app.after(0, lambda: self.app.update_status("Uploaded file contained no valid records."))
                return
                
            # 2. Filter English records
            df_new = filter_english_records(df_new)
            
            # 3. Preprocess comparison records
            df_comp = df_new[df_new["Type"] == "comparison"].copy().reset_index(drop=True)
            df_clean = preprocess_dataframe(df_comp, "Prompt") if not df_comp.empty else pd.DataFrame()
            
            # 4. Save to persistent dataset.txt in project data directory
            dataset_txt_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "data", "dataset.txt"
            )
            save_dataframe_to_dataset_txt(df_new, dataset_txt_path)
            
            # 5. Update global state
            self.state.df_records = df_new
            self.state.df_clean = df_clean
            self.state.clear_cache()
            
            logger.info(f"Successfully processed uploaded dataset ({len(df_new)} records). Saved to {dataset_txt_path}")
            
            # 6. Update GUI components on main thread
            self.after(0, self._on_dataset_updated_ui)
            
        except Exception as e:
            logger.error(f"Error parsing uploaded dataset: {e}", exc_info=True)
            self.after(0, lambda: self.app.update_status(f"Failed to ingest dataset: {e}"))
            
    def _on_dataset_updated_ui(self):
        """Triggers UI updates after dataset ingestion completes."""
        self.update_insights_card()
        self.apply_filters()
        total_rec = len(self.state.df_records) if self.state.df_records is not None else 0
        self.app.update_status(f"Dataset successfully updated ({total_rec} records loaded)")
        
    def apply_search_filter(self, query):
        """Allows receiving search text from the global topbar search."""
        self.search_val.set(query)
        
    def reset_filters(self):
        """Resets inputs to defaults."""
        self.search_val.set("")
        self.type_filter.set("All")
        self.winner_filter.set("All")
        self.apply_filters()
        
    def _on_filter_changed(self, *args):
        self.apply_filters()
        
    def _on_filter_changed_option(self, val):
        self.apply_filters()
        
    def apply_filters(self):
        """Performs filter queries on AppState dataframes."""
        df_rec = self.state.df_records
        if df_rec is None or df_rec.empty:
            return
            
        temp_df = df_rec.copy()
        
        # Filter 1: Search Query
        q = self.search_val.get().strip().lower()
        if q:
            temp_df = temp_df[
                (temp_df["Prompt"].str.lower().str.contains(q)) |
                (temp_df["Response"].str.lower().str.contains(q)) |
                (temp_df["Review"].str.lower().str.contains(q))
            ]
            
        # Filter 2: Record Type
        t = self.type_filter.get()
        if t != "All":
            temp_df = temp_df[temp_df["Type"] == t.lower()]
            
        # Filter 3: Winner Model
        w = self.winner_filter.get()
        if w != "All":
            if w == "Tie":
                temp_df = temp_df[temp_df["Winner"].str.lower().str.contains("tie")]
            else:
                temp_df = temp_df[temp_df["Winner"].str.lower().str.contains(w.lower())]
                
        self.filtered_df = temp_df
        
        # Populate Grid Table
        table_rows = []
        for idx, row in temp_df.iterrows():
            rec_id = f"#{idx}"
            rec_type = str(row["Type"]).capitalize()
            
            context = row["Prompt"] if row["Type"] == "comparison" else row["Review"]
            response = row["Response"] if row["Type"] == "comparison" else "N/A"
            winner = row["Winner"] if row["Type"] == "comparison" else "N/A"
            
            context_clean = " ".join(context.split())
            response_clean = " ".join(response.split())
            
            table_rows.append([rec_id, rec_type, context_clean, response_clean, winner])
            
        self.table.set_data(table_rows)
        self.lbl_records_found.configure(text=f"Records Found: {len(temp_df)} (filtered from {len(df_rec)})")
        
    def export_csv(self):
        """Saves filtered view as raw CSV."""
        if self.filtered_df.empty:
            return
            
        export_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "output", "exports", "filtered_dataset.csv"
        )
        os.makedirs(os.path.dirname(export_path), exist_ok=True)
        self.filtered_df.to_csv(export_path, index=True)
        self.app.update_status(f"Exported filtered rows to: {os.path.basename(export_path)}")
        logger.info(f"Filtered dataset CSV exported to: {export_path}")

