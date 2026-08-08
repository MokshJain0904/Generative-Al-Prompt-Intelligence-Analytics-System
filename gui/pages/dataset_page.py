"""
Dataset Page for GenAI Prompt Intelligence & Analytics System.
Displays the full database records in a paginated table.
Supports real-time search, filters (winner, type), and CSV exports.
"""
import os
import customtkinter as ctk
import pandas as pd
from gui.theme import COLORS, FONTS, SHAPES
from gui.widgets.table_frame import TableFrame
from utils.state import AppState
from utils.logger import get_logger

logger = get_logger()

class DatasetPage(ctk.CTkFrame):
    """
    Page displaying parsed records from dataset.txt.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Dataset Overview & Custom Upload",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 10), sticky="w")
        
        # Dataset Upload Schema Guidance Banner
        self.banner_schema = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"], border_width=1, border_color=COLORS["border"][1])
        self.banner_schema.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 12))
        
        lbl_schema_text = ctk.CTkLabel(
            self.banner_schema,
            text="💡 Custom Dataset Guidelines: Upload CSV, TXT, or JSON. Supported fields: Prompt (query text), Response (LLM output), Winner (ChatGPT/Claude/Gemini/Llama/Tie), Review (feedback), and Type (comparison/review). Click '📁 Upload Custom Dataset' below.",
            font=FONTS["caption"],
            text_color=COLORS["secondary"],
            anchor="w",
            justify="left"
        )
        lbl_schema_text.pack(anchor="w", padx=15, pady=8)
        
        # 1. Filter Control Panel
        self.filter_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.filter_panel.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 12))
        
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
        
        # Grid layout configuration
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1) # Table area expands
        
        # 2. Main Paginated Grid Table
        self.table = TableFrame(
            master=self,
            headers=["ID", "Type", "Prompt / Review", "Response", "Winner"],
            rows_per_page=15
        )
        self.table.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 15))
        
        # 3. Actions Row
        self.actions_container = ctk.CTkFrame(self, fg_color="transparent")
        self.actions_container.grid(row=4, column=0, sticky="ew", padx=10)
        
        self.btn_export = ctk.CTkButton(
            master=self.actions_container,
            text="Export Filtered CSV",
            font=FONTS["caption_bold"],
            fg_color=COLORS["card"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_csv
        )
        self.btn_export.pack(side="right", padx=(5, 0))

        self.btn_upload = ctk.CTkButton(
            master=self.actions_container,
            text="📁 Upload Custom Dataset",
            font=FONTS["caption_bold"],
            fg_color=COLORS["accent"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.upload_custom_dataset
        )
        self.btn_upload.pack(side="right", padx=(0, 5))
        
        self.lbl_records_found = ctk.CTkLabel(
            master=self.actions_container,
            text="Records Found: 0",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_records_found.pack(side="left")
        
        self.filtered_df = pd.DataFrame()
        
    def upload_custom_dataset(self):
        """Opens file dialog for user to upload a custom CSV, JSON, or TXT dataset."""
        from tkinter import filedialog, messagebox
        from core.data_parser import parse_custom_dataset
        from core.preprocessing import preprocess_dataframe
        
        file_path = filedialog.askopenfilename(
            title="Select Custom Dataset File",
            filetypes=[
                ("All Supported Files", "*.csv *.txt *.json"),
                ("CSV Files (*.csv)", "*.csv"),
                ("Text Files (*.txt)", "*.txt"),
                ("JSON Files (*.json)", "*.json")
            ]
        )
        
        if not file_path:
            return
            
        try:
            filename = os.path.basename(file_path)
            self.app.update_status(f"Parsing uploaded file '{filename}'...")
            
            df = parse_custom_dataset(file_path)
            if df.empty:
                messagebox.showwarning("Empty Dataset", "The uploaded file contained no valid data records.")
                return
                
            df_comp = df[df["Type"] == "comparison"]
            df_clean = preprocess_dataframe(df_comp) if not df_comp.empty else pd.DataFrame()
            
            self.state.df_records = df
            self.state.df_clean = df_clean
            self.state.clear_cache()
            
            msg = f"✔ Successfully loaded custom dataset '{filename}' ({len(df)} total records)."
            self.app.update_status(msg)
            logger.info(msg)
            messagebox.showinfo("Dataset Uploaded", f"Successfully loaded '{filename}' with {len(df)} records!\n\nAll analytics, charts, and model battles are now updated.")
            
            self.apply_filters()
        except Exception as e:
            err_msg = f"Failed to parse uploaded dataset: {e}"
            logger.error(err_msg, exc_info=True)
            messagebox.showerror("Upload Error", err_msg)
            self.app.update_status("Error loading custom dataset.")
        
    def on_visible(self):
        """Refreshes active records."""
        self.apply_filters()
        
    def apply_search_filter(self, query):
        """Allows receiving search text from the global topbar search."""
        self.search_val.set(query) # Triggers apply_filters
        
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
            # Matches inside prompt, response or review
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
            
            # Context cell combines Prompt and Review depending on block
            context = row["Prompt"] if row["Type"] == "comparison" else row["Review"]
            response = row["Response"] if row["Type"] == "comparison" else "N/A"
            winner = row["Winner"] if row["Type"] == "comparison" else "N/A"
            
            # Strip newlines for a clean grid cell preview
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
        self.filtered_df.to_csv(export_path, index=True)
        self.app.update_status(f"Exported filtered rows to: {os.path.basename(export_path)}")
        logger.info(f"Filtered dataset CSV exported to: {export_path}")
