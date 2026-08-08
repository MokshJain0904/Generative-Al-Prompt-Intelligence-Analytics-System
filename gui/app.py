"""
Main App controller class for the CustomTkinter GUI.
Manages main window layout, theme toggles, status bars, and page routing shell.
"""
import os
import sys

# Disable NLTK CWD security block to prevent sandbox import error
os.environ["NLTK_DISABLE_IMPORT_SECURITY"] = "1"

import threading
import customtkinter as ctk
from gui.theme import COLORS, FONTS
from gui.sidebar import Sidebar
from gui.widgets.topbar import Topbar
from utils.state import AppState
from utils.logger import get_logger
from core.data_parser import parse_dataset
from core.preprocessing import preprocess_dataframe

logger = get_logger()

class GenAIApp(ctk.CTk):
    """
    Main CustomTkinter Application window class.
    """
    def __init__(self):
        super().__init__()
        
        # 1. Main Window Properties
        self.title("Generative AI Prompt Intelligence & Analytics System")
        self.geometry("1280x850")
        self.minsize(1280, 800)
        
        # Configure overall grid layout: 2 columns (sidebar, content)
        # Content column contains topbar, page area, and statusbar in vertical stack
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        self.app_state = AppState()
        
        # Set default appearance mode
        ctk.set_appearance_mode("dark")
        self.app_state.theme = "dark"
        
        # Cached page instances
        self.pages = {}
        self.current_page_key = None
        
        # Show Splash Screen on startup
        self.show_splash_screen()
        
        # Run loading parser on background thread to keep GUI responsive
        threading.Thread(target=self.initialize_data_pipeline, daemon=True).start()
        
    def show_splash_screen(self):
        """Displays a clean loading splash screen while parsing files."""
        self.splash_frame = ctk.CTkFrame(self, fg_color=COLORS["bg"])
        self.splash_frame.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.splash_frame.grid_columnconfigure(0, weight=1)
        self.splash_frame.grid_rowconfigure(0, weight=1)
        
        inner_splash = ctk.CTkFrame(self.splash_frame, fg_color="transparent")
        inner_splash.grid(row=0, column=0)
        
        lbl_logo = ctk.CTkLabel(
            master=inner_splash,
            text="GENAI PROMPT INTEL",
            font=("Segoe UI", 24, "bold"),
            text_color=COLORS["primary"][1]
        )
        lbl_logo.pack(pady=10)
        
        self.lbl_splash_status = ctk.CTkLabel(
            master=inner_splash,
            text="Initializing system modules and parsing dataset...",
            font=FONTS["body"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_splash_status.pack(pady=10)
        
        self.splash_progress = ctk.CTkProgressBar(
            master=inner_splash,
            width=300,
            progress_color=COLORS["primary"]
        )
        self.splash_progress.pack(pady=10)
        self.splash_progress.set(0.2)
        
    def initialize_data_pipeline(self):
        """Loads and pre-processes dataset.txt on a background thread."""
        logger.info("Initializing offline data mining pipeline...")
        try:
            # 1. Ensure dynamic icons exist
            from utils.icon_generator import ensure_icons_exist
            self.update_splash_status("Generating visual UI assets...", 0.4)
            ensure_icons_exist()
            
            # 2. Parse dataset
            self.update_splash_status("Loading data/dataset.txt...", 0.6)
            dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dataset.txt")
            
            if not os.path.exists(dataset_path):
                # Critical check: if missing, run converter to build it!
                logger.warning(f"dataset.txt not found at {dataset_path}. Re-running generator...")
                from scripts.convert_lmsys_dataset import run_conversion
                run_conversion()
                
            df = parse_dataset(dataset_path)
            from core.preprocessing import filter_english_records
            df = filter_english_records(df)
            self.app_state.df_records = df
            
            # 3. Clean and pre-process comparison records
            self.update_splash_status("Tokenizing & lemmatizing prompt texts...", 0.8)
            df_comp = df[df["Type"] == "comparison"].copy().reset_index(drop=True)
            if not df_comp.empty:
                df_comp_clean = preprocess_dataframe(df_comp, "Prompt")
                self.app_state.df_clean = df_comp_clean
            else:
                self.app_state.df_clean = df_comp
                
            self.update_splash_status("Ready!", 1.0)
            
            # 4. Mount core UI frame components
            self.after(500, self.build_main_gui)
            
        except Exception as e:
            logger.critical(f"Startup crash: {e}", exc_info=True)
            self.update_splash_status(f"Error loading: {e}\nEnsure data/dataset.txt is formatted.", 0.0)
            
    def update_splash_status(self, text, progress):
        """Thread-safe updates to splash texts during initial startup."""
        if hasattr(self, "lbl_splash_status") and self.lbl_splash_status.winfo_exists():
            self.after(0, lambda: self.lbl_splash_status.configure(text=text))
        if hasattr(self, "splash_progress") and self.splash_progress.winfo_exists():
            self.after(0, lambda: self.splash_progress.set(progress))
            
    def reload_dataset_pipeline(self):
        """Reloads and pre-processes dataset.txt after live web data scraping or dataset updates."""
        logger.info("Reloading data mining pipeline with new dataset...")
        try:
            dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dataset.txt")
            if not os.path.exists(dataset_path):
                from scripts.convert_lmsys_dataset import run_conversion
                run_conversion()
                
            df = parse_dataset(dataset_path)
            from core.preprocessing import filter_english_records
            df = filter_english_records(df)
            self.app_state.df_records = df
            
            df_comp = df[df["Type"] == "comparison"].copy().reset_index(drop=True)
            if not df_comp.empty:
                df_comp_clean = preprocess_dataframe(df_comp, "Prompt")
                self.app_state.df_clean = df_comp_clean
            else:
                self.app_state.df_clean = df_comp

            # Clear cached page views so they re-render with new data
            self.pages.clear()
            
            # Destroy current children in content_area
            if hasattr(self, "content_area") and self.content_area.winfo_exists():
                for child in self.content_area.winfo_children():
                    child.destroy()
            
            total_records = len(df)
            self.after(0, lambda: self.update_status(f"Live dataset updated ({total_records} records)!"))
            self.after(0, lambda: self.show_page(self.current_page_key or "dashboard"))
            
        except Exception as e:
            logger.error(f"Error reloading pipeline: {e}", exc_info=True)
            self.after(0, lambda: self.update_status(f"Reload error: {e}"))
        
    def build_main_gui(self):
        """Builds sidebar, topbar, statusbar and mounts content frames."""
        self.splash_frame.destroy()
        
        # Left Sidebar (220px default)
        self.sidebar = Sidebar(self, nav_callback=self.show_page)
        self.sidebar.grid(row=0, column=0, rowspan=2, sticky="nsew")
        
        # Right Area containing Topbar + Content Panel + Status Bar
        self.right_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.right_panel.grid(row=0, column=1, sticky="nsew")
        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.grid_rowconfigure(1, weight=1) # Page container takes rest
        
        # Topbar inside right panel
        self.topbar = Topbar(
            master=self.right_panel,
            search_callback=self.handle_global_search,
            settings_callback=lambda: self.show_page("settings")
        )
        self.topbar.grid(row=0, column=0, sticky="ew")
        
        # Page contents container
        self.content_area = ctk.CTkFrame(self.right_panel, fg_color=COLORS["bg"])
        self.content_area.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        
        # Bottom Status Bar
        self.statusbar = ctk.CTkFrame(self, fg_color=COLORS["sidebar"], height=25, corner_radius=0)
        self.statusbar.grid(row=1, column=1, sticky="ew")
        
        total_records = len(self.app_state.df_records) if self.app_state.df_records is not None else 0
        self.lbl_status = ctk.CTkLabel(
            master=self.statusbar,
            text=f" ✔ Dataset Loaded ({total_records} records)  |  Ready",
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_status.pack(side="left", padx=15, pady=2)
        
        # Navigate directly to dashboard on load
        self.show_page("dashboard")
        
    def show_page(self, page_key):
        """
        Switches the main view to the page class matching page_key.
        """
        # Save key
        self.current_page_key = page_key
        
        # Hide current page if exists
        for page in self.pages.values():
            page.pack_forget()
            
        # Dynamically load the page classes using lazy imports
        if page_key not in self.pages:
            try:
                page_class = self._get_page_class(page_key)
                self.pages[page_key] = page_class(self.content_area, self)
            except Exception as e:
                logger.error(f"Failed to load page {page_key}: {e}", exc_info=True)
                # Show error placeholder page
                err_frame = ctk.CTkFrame(self.content_area)
                lbl = ctk.CTkLabel(err_frame, text=f"Error rendering page: {e}", font=FONTS["header"])
                lbl.pack(pady=40)
                self.pages[page_key] = err_frame
                
        # Update breadcrumbs and active button
        sec, name = self._get_page_breadcrumb_info(page_key)
        self.topbar.set_breadcrumb(sec, name)
        self.sidebar.set_active_page(page_key)
        
        # Display page
        self.pages[page_key].pack(fill="both", expand=True)
        
        # Trigger visiblity callbacks
        if hasattr(self.pages[page_key], "on_visible"):
            self.pages[page_key].on_visible()
            
    def update_status(self, action_text):
        """Updates the text on the status bar."""
        total_records = len(self.app_state.df_records) if self.app_state.df_records is not None else 0
        self.lbl_status.configure(text=f" ✔ Dataset Loaded ({total_records} records)  |  {action_text}")
        
    def handle_global_search(self, query):
        """Routes a global search request to the Dataset Overview page."""
        logger.info(f"Global search requested for query: {query}")
        self.show_page("dataset")
        # Trigger table filter inside DatasetPage
        if hasattr(self.pages["dataset"], "apply_search_filter"):
            self.pages["dataset"].apply_search_filter(query)
            
    def _get_page_class(self, page_key):
        """Maps page key to its imported Class construct (lazy loaded)."""
        if page_key == "dashboard":
            from gui.pages.dashboard_page import DashboardPage
            return DashboardPage
        elif page_key == "dataset":
            from gui.pages.dataset_page import DatasetPage
            return DatasetPage
        elif page_key == "prompt_board":
            from gui.pages.prompt_board_page import PromptBoardPage
            return PromptBoardPage
        elif page_key == "preprocessing":
            from gui.pages.preprocessing_page import PreprocessingPage
            return PreprocessingPage
        elif page_key == "keyword":
            from gui.pages.keyword_page import KeywordPage
            return KeywordPage
        elif page_key == "ngram":
            from gui.pages.ngram_page import NGramPage
            return NGramPage
        elif page_key == "topic":
            from gui.pages.topic_page import TopicPage
            return TopicPage
        elif page_key == "sentiment":
            from gui.pages.sentiment_page import SentimentPage
            return SentimentPage
        elif page_key == "battle":
            from gui.pages.model_battle_page import ModelBattlePage
            return ModelBattlePage
        elif page_key == "visualization":
            from gui.pages.visualization_center_page import VisualizationCenterPage
            return VisualizationCenterPage
        elif page_key == "settings":
            from gui.pages.settings_page import SettingsPage
            return SettingsPage
        elif page_key == "about":
            from gui.pages.about_page import AboutPage
            return AboutPage
        else:
            raise KeyError(f"Unknown page route: {page_key}")
            
    def _get_page_breadcrumb_info(self, page_key):
        """Returns (Section Name, Page Name) breadcrumb strings."""
        mappings = {
            "dashboard": ("Overview", "Dashboard"),
            "dataset": ("Overview", "Dataset Overview"),
            "prompt_board": ("Overview", "Prompt Navigation Board"),
            "preprocessing": ("Text Mining", "Preprocessing"),
            "keyword": ("Text Mining", "Keyword Intelligence"),
            "ngram": ("Text Mining", "N-Gram Analysis"),
            "topic": ("Text Mining", "Topic Intelligence"),
            "sentiment": ("Insights", "Sentiment Analysis"),
            "battle": ("Insights", "Model Battle"),
            "visualization": ("Insights", "Visualization Center"),
            "settings": ("System", "Settings"),
            "about": ("System", "About Project")
        }
        return mappings.get(page_key, ("System", "Project"))
