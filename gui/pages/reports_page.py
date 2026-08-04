"""
Reports Page for GenAI Prompt Intelligence & Analytics System.
Aggregates analytical results into TXT, CSV table zips, and formatted ReportLab PDFs.
Exposes modular checklist filters and live summary preview textboxes.
"""
import os
import customtkinter as ctk
from gui.theme import COLORS, FONTS, SHAPES
from utils.state import AppState
from utils.logger import get_logger
from core.report_generator import generate_txt_summary, export_csv_data, generate_pdf_report

logger = get_logger()

class ReportsPage(ctk.CTkFrame):
    """
    Page configuring and exporting research reports.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState = app_controller.app_state
        
        self.export_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "output", "exports"
        )
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1) # Preview textbox takes space
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Reports & Exports Center",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # 1. Config panel: Checklist
        self.config_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.config_panel.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_cfg = ctk.CTkLabel(self.config_panel, text="Select Sections to Include in Report:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_cfg.pack(anchor="nw", padx=20, pady=(12, 4))
        
        # Checkbox variables
        self.inc_battle = ctk.BooleanVar(value=True)
        self.inc_sentiment = ctk.BooleanVar(value=True)
        self.inc_topics = ctk.BooleanVar(value=True)
        self.inc_association = ctk.BooleanVar(value=True)
        
        self.cb_battle = ctk.CTkCheckBox(self.config_panel, text="Model Battle Stats", variable=self.inc_battle, font=FONTS["caption"], text_color=COLORS["text_primary"], hover_color=COLORS["hover"], progress_color=COLORS["primary"], command=self.refresh_preview)
        self.cb_battle.pack(side="left", padx=20, pady=(4, 15))
        
        self.cb_sentiment = ctk.CTkCheckBox(self.config_panel, text="Review Sentiment Scores", variable=self.inc_sentiment, font=FONTS["caption"], text_color=COLORS["text_primary"], hover_color=COLORS["hover"], progress_color=COLORS["primary"], command=self.refresh_preview)
        self.cb_sentiment.pack(side="left", padx=20, pady=(4, 15))
        
        self.cb_topics = ctk.CTkCheckBox(self.config_panel, text="LDA Topic Modeling", variable=self.inc_topics, font=FONTS["caption"], text_color=COLORS["text_primary"], hover_color=COLORS["hover"], progress_color=COLORS["primary"], command=self.refresh_preview)
        self.cb_topics.pack(side="left", padx=20, pady=(4, 15))
        
        self.cb_association = ctk.CTkCheckBox(self.config_panel, text="Association Rules", variable=self.inc_association, font=FONTS["caption"], text_color=COLORS["text_primary"], hover_color=COLORS["hover"], progress_color=COLORS["primary"], command=self.refresh_preview)
        self.cb_association.pack(side="left", padx=20, pady=(4, 15))
        
        # 2. Main Center: Preview Pane
        self.preview_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.preview_panel.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 15))
        self.preview_panel.grid_columnconfigure(0, weight=1)
        self.preview_panel.grid_rowconfigure(1, weight=1)
        
        self.lbl_preview_hdr = ctk.CTkLabel(self.preview_panel, text="REPORT TEXT SUMMARY PREVIEW (AUTO-GENERATED):", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        self.lbl_preview_hdr.grid(row=0, column=0, padx=15, pady=(12, 4), sticky="w")
        
        self.txt_preview = ctk.CTkTextbox(self.preview_panel, fg_color=COLORS["bg"], font=("Courier New", 12), text_color=COLORS["text_primary"])
        self.txt_preview.grid(row=1, column=0, sticky="nsew", padx=15, pady=(4, 15))
        
        # 3. Bottom Row: Three Export Buttons
        self.actions_container = ctk.CTkFrame(self, fg_color="transparent")
        self.actions_container.grid(row=3, column=0, sticky="ew", padx=10)
        
        self.btn_export_txt = ctk.CTkButton(
            self.actions_container,
            text="Export Plain TXT Summary",
            font=FONTS["caption_bold"],
            fg_color=COLORS["card"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_txt
        )
        self.btn_export_txt.pack(side="left", padx=5)
        
        self.btn_export_csv = ctk.CTkButton(
            self.actions_container,
            text="Export Tables to CSV (ZIP)",
            font=FONTS["caption_bold"],
            fg_color=COLORS["card"],
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_csv_bundle
        )
        self.btn_export_csv.pack(side="left", padx=5)
        
        self.btn_export_pdf = ctk.CTkButton(
            self.actions_container,
            text="Generate Full PDF Report",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.export_pdf
        )
        self.btn_export_pdf.pack(side="right", padx=5)
        
    def on_visible(self):
        """Builds default preview."""
        self.refresh_preview()
        
    def get_selected_modules(self):
        """Constructs list of active segment strings."""
        modules = []
        if self.inc_battle.get():
            modules.append("Model Battle")
        if self.inc_sentiment.get():
            modules.append("Sentiment")
        if self.inc_topics.get():
            modules.append("Topics")
        if self.inc_association.get():
            modules.append("Association")
        return modules
        
    def refresh_preview(self):
        """Re-generates text preview panel dynamically."""
        self.txt_preview.delete("1.0", "end")
        
        # Run standard TXT writer to a buffer or temp file and load it
        temp_p = os.path.join(self.export_dir, "temp_preview.txt")
        generate_txt_summary(self.state, self.get_selected_modules(), temp_p)
        
        if os.path.exists(temp_p):
            with open(temp_p, "r", encoding="utf-8") as f:
                content = f.read()
            self.txt_preview.insert("1.0", content)
            try:
                os.remove(temp_p)
            except Exception:
                pass
                
    def export_txt(self):
        """Saves current preview as plain text summary."""
        fp = generate_txt_summary(self.state, self.get_selected_modules())
        self.app.update_status(f"TXT report exported: {os.path.basename(fp)}")
        
    def export_csv_bundle(self):
        """Zips CSV representations of models."""
        fp = export_csv_data(self.state)
        self.app.update_status(f"CSV table zip exported: {os.path.basename(fp)}")
        
    def export_pdf(self):
        """Compiles ReportLab PDF."""
        # Check chart images map to link them inside PDF Flowables
        chart_images_map = {
            "Model Battle": os.path.join(self.export_dir, "Model Battle_chart.png"),
            "Sentiment": os.path.join(self.export_dir, "Sentiment_chart.png"),
            "Topics": os.path.join(self.export_dir, "Topics_chart.png"),
            "Association": os.path.join(self.export_dir, "Association_chart.png")
        }
        
        # Verify charts exist on disk, otherwise warn user to navigate first
        missing = [k for k, path in chart_images_map.items() if k in self.get_selected_modules() and not os.path.exists(path)]
        
        if missing:
            self.app.update_status(f"⚠️ Missing chart PNG captures for: {', '.join(missing)}. Visit those pages first.")
            # We can still draw PDF without images, so let's continue but warn
            
        fp = generate_pdf_report(self.state, self.get_selected_modules(), chart_images_map)
        self.app.update_status(f"PDF document report exported: {os.path.basename(fp)}")
        logger.info(f"PDF report generated: {fp}")
