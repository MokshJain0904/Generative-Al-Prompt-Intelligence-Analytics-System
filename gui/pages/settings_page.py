"""
Settings Page for GenAI Prompt Intelligence & Analytics System.
Configures dynamic theme states, custom stopword lists, and cache resets.
Includes log inspectors loading records directly from output/logs/.
"""
import os
import customtkinter as ctk
from gui.theme import COLORS, FONTS, SHAPES
from utils.state import AppState
from utils.logger import get_logger
from utils.cache_manager import clear_cache

logger = get_logger()

class SettingsPage(ctk.CTkFrame):
    """
    Configuration panel managing themes, custom stopwords, and app logs.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState = app_controller.app_state
        
        self.log_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "output", "logs", "app.log"
        )
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1) # Panel grids take rest
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="System Settings",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, columnspan=2, padx=10, pady=(0, 15), sticky="w")
        
        # 1. Left Panel: General Settings (Theme, Color presets, Stopwords)
        self.left_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.left_panel.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self.left_panel.grid_columnconfigure(0, weight=1)
        
        # Appearance Mode
        lbl_app = ctk.CTkLabel(self.left_panel, text="APPEARANCE & THEMING", font=FONTS["caption_bold"], text_color=COLORS["primary"][1])
        lbl_app.pack(anchor="w", padx=20, pady=(15, 5))
        
        self.lbl_theme = ctk.CTkLabel(self.left_panel, text="Theme Mode:", font=FONTS["body_bold"], text_color=COLORS["text_primary"])
        self.lbl_theme.pack(anchor="w", padx=25, pady=2)
        
        self.theme_menu = ctk.CTkOptionMenu(
            self.left_panel,
            values=["Dark", "Light", "System"],
            command=self.change_appearance_mode,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"]
        )
        self.theme_menu.pack(anchor="w", padx=25, pady=(2, 12))
        self.theme_menu.set(self.state.theme.capitalize())
        
        # Custom Stopwords Config
        lbl_stops = ctk.CTkLabel(self.left_panel, text="CUSTOM STOPWORD LIST (ONE PER LINE)", font=FONTS["caption_bold"], text_color=COLORS["primary"][1])
        lbl_stops.pack(anchor="w", padx=20, pady=(12, 4))
        
        self.txt_stopwords = ctk.CTkTextbox(self.left_panel, height=180, fg_color=COLORS["bg"], text_color=COLORS["text_primary"])
        self.txt_stopwords.pack(fill="x", padx=25, pady=5)
        # Load existing stopwords
        self.txt_stopwords.insert("1.0", "\n".join(self.state.custom_stopwords))
        
        # Action Buttons
        self.btn_save_stops = ctk.CTkButton(
            self.left_panel,
            text="Save Custom Stopwords",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.save_stopwords
        )
        self.btn_save_stops.pack(anchor="w", padx=25, pady=10)
        
        # Divider Line
        divider = ctk.CTkFrame(self.left_panel, height=1, fg_color=COLORS["border"])
        divider.pack(fill="x", padx=20, pady=15)
        
        # Cache reset
        self.btn_clear_cache = ctk.CTkButton(
            self.left_panel,
            text="Clear Cache & Recompute",
            font=FONTS["caption_bold"],
            fg_color=COLORS["warning"],
            hover_color="#E05252",
            corner_radius=SHAPES["button_radius"],
            command=self.trigger_cache_flush
        )
        self.btn_clear_cache.pack(anchor="w", padx=25, pady=(5, 20))
        
        # 2. Right Panel: Logs inspector
        self.right_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.right_panel.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.grid_rowconfigure(1, weight=1)
        
        # Title logs
        self.lbl_logs_hdr = ctk.CTkLabel(self.right_panel, text="SYSTEM RUNTIME LOGS", font=FONTS["caption_bold"], text_color=COLORS["primary"][1])
        self.lbl_logs_hdr.grid(row=0, column=0, padx=20, pady=(15, 5), sticky="w")
        
        # Logs Textbox
        self.txt_logs = ctk.CTkTextbox(self.right_panel, fg_color=COLORS["bg"], font=("Courier New", 11), text_color=COLORS["text_primary"])
        self.txt_logs.grid(row=1, column=0, sticky="nsew", padx=20, pady=5)
        
        # Logs controls
        self.logs_controls = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        self.logs_controls.grid(row=2, column=0, sticky="ew", padx=20, pady=(10, 20))
        
        self.btn_refresh_logs = ctk.CTkButton(
            self.logs_controls,
            text="Refresh Log View",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.refresh_logs
        )
        self.btn_refresh_logs.pack(side="left", padx=5)
        
        self.btn_clear_logs = ctk.CTkButton(
            self.logs_controls,
            text="Clear Logs File",
            font=FONTS["caption_bold"],
            fg_color="transparent",
            text_color=COLORS["text_primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.clear_logs_file
        )
        self.btn_clear_logs.pack(side="left", padx=5)
        
    def on_visible(self):
        """Loads settings states and reads logs."""
        self.refresh_logs()
        
    def change_appearance_mode(self, new_mode):
        """Triggers live UI color style transformations."""
        logger.info(f"Changing appearance mode to: {new_mode}")
        ctk.set_appearance_mode(new_mode.lower())
        self.state.theme = new_mode.lower()
        self.app.update_status(f"Theme mode altered to: {new_mode}")
        
    def save_stopwords(self):
        """Saves text stops to state."""
        raw_text = self.txt_stopwords.get("1.0", "end")
        words = [w.strip().lower() for w in raw_text.split("\n") if w.strip()]
        
        self.state.custom_stopwords = words
        # Invalidate existing pipelines caches since vocab requirements changed
        clear_cache()
        
        logger.info(f"Custom stopword list updated with {len(words)} tokens. Caches cleared.")
        self.app.update_status("✔ Custom stopwords saved. Cache cleared to recompute models.")
        
    def trigger_cache_flush(self):
        """Wipes AppState cache."""
        clear_cache()
        self.app.update_status("✔ Computation cache cleared successfully.")
        
    def refresh_logs(self):
        """Reads logs text from app.log."""
        self.txt_logs.delete("1.0", "end")
        if os.path.exists(self.log_file):
            try:
                # Read last 150 lines for speed
                with open(self.log_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                snippet = "".join(lines[-150:])
                self.txt_logs.insert("1.0", snippet)
                self.txt_logs.see("end") # Scroll to end
            except Exception as e:
                self.txt_logs.insert("1.0", f"Error reading log file: {e}")
        else:
            self.txt_logs.insert("1.0", "No runtime log entries found.")
            
    def clear_logs_file(self):
        """Wipes app.log content."""
        if os.path.exists(self.log_file):
            try:
                # Empty file
                open(self.log_file, "w").close()
                self.refresh_logs()
                self.app.update_status("✔ Runtime logs file cleared.")
            except Exception as e:
                logger.error(f"Failed to clear log file: {e}")
