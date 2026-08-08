"""
Preprocessing Page for GenAI Prompt Intelligence & Analytics System.
Demonstrates the text mining cleaning steps on selected prompts.
Displays side-by-side text, intermediate token lists, and token frequency tables.
"""
import customtkinter as ctk
import pandas as pd
from collections import Counter
from gui.theme import COLORS, FONTS, SHAPES
from gui.widgets.stat_card import StatCard
from gui.widgets.table_frame import TableFrame
from utils.state import AppState
from utils.logger import get_logger

logger = get_logger()

class PreprocessingPage(ctk.CTkScrollableFrame):
    """
    Page visualizing lowercase, tokenization, stopword removal, and lemmatization.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1) # Tables take rest
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Text Preprocessing & Cleaning",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # 1. KPIs Row
        self.kpi_container = ctk.CTkFrame(self, fg_color="transparent")
        self.kpi_container.grid(row=1, column=0, sticky="ew", pady=(0, 15))
        for col in range(4):
            self.kpi_container.grid_columnconfigure(col, weight=1)
            
        self.card_total_tok = StatCard(self.kpi_container, "Total Raw Tokens", "0")
        self.card_total_tok.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.card_unique_tok = StatCard(self.kpi_container, "Unique Tokens", "0")
        self.card_unique_tok.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        self.card_stops = StatCard(self.kpi_container, "Stopwords Filtered", "0")
        self.card_stops.grid(row=0, column=2, padx=5, pady=5, sticky="nsew")
        
        self.card_avg_tok = StatCard(self.kpi_container, "Avg Tokens/Record", "0")
        self.card_avg_tok.grid(row=0, column=3, padx=5, pady=5, sticky="nsew")
        
        # 2. Inspector Row (Record selector + Side-by-side displays)
        self.inspector_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.inspector_panel.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 15))
        
        self.inspector_panel.grid_columnconfigure(0, weight=1)
        self.inspector_panel.grid_columnconfigure(1, weight=1)
        
        # Selection Bar
        self.selection_bar = ctk.CTkFrame(self.inspector_panel, fg_color="transparent")
        self.selection_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=15, pady=(12, 4))
        
        self.lbl_picker = ctk.CTkLabel(
            self.selection_bar,
            text="Select Document to Inspect:",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_picker.pack(side="left", padx=5)
        
        self.picker_val = ctk.StringVar()
        self.dropdown_picker = ctk.CTkOptionMenu(
            self.selection_bar,
            values=["Record #0"],
            command=self._on_record_selected,
            variable=self.picker_val,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["hover"]
        )
        self.dropdown_picker.pack(side="left", padx=10)
        
        # Text areas (Original vs Cleaned)
        self.lbl_orig = ctk.CTkLabel(self.inspector_panel, text="ORIGINAL TEXT:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_orig.grid(row=1, column=0, padx=15, pady=(8, 2), sticky="w")
        
        self.txt_original = ctk.CTkTextbox(self.inspector_panel, height=120, fg_color=COLORS["bg"], border_width=1, border_color=COLORS["border"])
        self.txt_original.grid(row=2, column=0, padx=15, pady=(2, 12), sticky="nsew")
        
        self.lbl_cleaned = ctk.CTkLabel(self.inspector_panel, text="CLEANED LEMMATIZED TEXT (OUTPUT):", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_cleaned.grid(row=1, column=1, padx=15, pady=(8, 2), sticky="w")
        
        self.txt_cleaned = ctk.CTkTextbox(self.inspector_panel, height=120, fg_color=COLORS["bg"], border_width=1, border_color=COLORS["border"])
        self.txt_cleaned.grid(row=2, column=1, padx=15, pady=(2, 12), sticky="nsew")
        
        # 3. Tabs + Frequencies Row
        self.details_row = ctk.CTkFrame(self, fg_color="transparent")
        self.details_row.grid(row=3, column=0, sticky="nsew", padx=10)
        
        self.details_row.grid_columnconfigure(0, weight=1)
        self.details_row.grid_columnconfigure(1, weight=1)
        
        # Tab View for Token steps
        self.tabview = ctk.CTkTabview(
            self.details_row,
            fg_color=COLORS["card"],
            segmented_button_selected_color=COLORS["primary"],
            segmented_button_selected_hover_color=COLORS["hover"]
        )
        self.tabview.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.tab_tokens = self.tabview.add("1. Raw Tokens")
        self.tab_filtered = self.tabview.add("2. Stopwords Removed")
        self.tab_lemmatized = self.tabview.add("3. Lemmatized")
        
        # Create textboxes inside tabs
        self.txt_tokens = ctk.CTkTextbox(self.tab_tokens, fg_color=COLORS["bg"], height=120)
        self.txt_tokens.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.txt_filtered = ctk.CTkTextbox(self.tab_filtered, fg_color=COLORS["bg"], height=120)
        self.txt_filtered.pack(fill="both", expand=True, padx=5, pady=5)
        
        self.txt_lemmatized = ctk.CTkTextbox(self.tab_lemmatized, fg_color=COLORS["bg"], height=120)
        self.txt_lemmatized.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Frequency table frame
        self.table_freq = TableFrame(
            master=self.details_row,
            headers=["Word Token", "Before Stopwords (Count)", "After Clean (Count)"],
            rows_per_page=6
        )
        self.table_freq.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
    def on_visible(self):
        """Precomputes metrics and loads selector dropdown."""
        df_cl = self.state.get_clean_df()
        if df_cl is None or df_cl.empty or "clean_text" not in df_cl.columns:
            return
            
        # 1. Update overall preprocessing metrics
        self.calculate_overall_metrics()
        
        # 2. Populate record picker dropdown
        picker_options = [f"Record #{i}" for i in range(len(df_cl))]
        self.dropdown_picker.configure(values=picker_options)
        
        # Select first record if none chosen
        if not self.picker_val.get() or self.picker_val.get() not in picker_options:
            self.picker_val.set(picker_options[0])
            self._on_record_selected(picker_options[0])
        else:
            self._on_record_selected(self.picker_val.get())
            
    def calculate_overall_metrics(self):
        """Calculates macro metrics for text preprocessing."""
        df_cl = self.state.get_clean_df()
        if df_cl is None or df_cl.empty or "clean_text" not in df_cl.columns:
            return
            
        total_raw_tokens = sum(df_cl["tokens"].apply(len)) if "tokens" in df_cl.columns else 0
        all_clean = " ".join(df_cl["clean_text"].dropna().astype(str).tolist()).split()
        unique_tokens = len(set(all_clean))
        
        # Stopwords filtered: tokens count - clean words count
        total_clean_tokens = sum(df_cl["lemmatized"].apply(len)) if "lemmatized" in df_cl.columns else len(all_clean)
        stopwords_filtered = max(0, total_raw_tokens - total_clean_tokens)
        
        avg_tokens = total_raw_tokens / len(df_cl) if len(df_cl) > 0 else 0.0
        
        self.card_total_tok.update_value(f"{total_raw_tokens:,}")
        self.card_unique_tok.update_value(f"{unique_tokens:,}")
        self.card_stops.update_value(f"{stopwords_filtered:,}")
        self.card_avg_tok.update_value(f"{avg_tokens:.1f}")
        
    def _on_record_selected(self, val):
        """Updates inspector text containers for selected record."""
        df_cl = self.state.get_clean_df()
        if df_cl is None or df_cl.empty or "clean_text" not in df_cl.columns:
            return
            
        try:
            # Parse record index
            idx = int(val.split("#")[1])
            row = df_cl.iloc[idx]
            
            orig_val = row.get("Prompt") or row.get("combined_text") or row.get("Review") or ""
            
            # Show original and cleaned text
            self.txt_original.delete("1.0", "end")
            self.txt_original.insert("1.0", str(orig_val))
            
            self.txt_cleaned.delete("1.0", "end")
            self.txt_cleaned.insert("1.0", str(row["clean_text"]))
            
            # Display step-by-step token lists
            self.txt_tokens.delete("1.0", "end")
            self.txt_tokens.insert("1.0", ", ".join(row["tokens"]))
            
            self.txt_filtered.delete("1.0", "end")
            self.txt_filtered.insert("1.0", ", ".join(row["filtered_tokens"]))
            
            self.txt_lemmatized.delete("1.0", "end")
            self.txt_lemmatized.insert("1.0", ", ".join(row["lemmatized"]))
            
            # Update frequency table for this specific record
            raw_counts = Counter(row["tokens"])
            clean_counts = Counter(row["lemmatized"])
            
            # Merge keys to compare before/after counts
            all_keys = set(list(raw_counts.keys()) + list(clean_counts.keys()))
            freq_rows = []
            for k in sorted(all_keys):
                before = raw_counts.get(k, 0)
                after = clean_counts.get(k, 0)
                freq_rows.append([k, before, after])
                
            # Sort by before count descending
            freq_rows = sorted(freq_rows, key=lambda x: x[1], reverse=True)
            self.table_freq.set_data(freq_rows)
            
        except Exception as e:
            logger.error(f"Error inspecting preprocessed record: {e}")
