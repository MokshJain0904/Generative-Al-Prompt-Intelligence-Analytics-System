"""
Topbar widget for GenAI Prompt Intelligence & Analytics System.
Includes breadcrumbs, global search bar, status dot indicator, and settings trigger.
"""
import os
import customtkinter as ctk
from PIL import Image
from gui.theme import COLORS, FONTS, SHAPES

class Topbar(ctk.CTkFrame):
    """
    Application top bar containing breadcrumbs, search, and system statuses.
    """
    def __init__(self, master, search_callback=None, settings_callback=None, **kwargs):
        super().__init__(
            master=master,
            fg_color=COLORS["sidebar"],
            height=60,
            corner_radius=0,
            border_width=1,
            border_color=COLORS["border"][1],
            **kwargs
        )
        
        self.search_callback = search_callback
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1) # Breadcrumb takes space
        self.grid_rowconfigure(0, weight=1)
        
        # 1. Breadcrumbs
        self.lbl_breadcrumb = ctk.CTkLabel(
            master=self,
            text="OVERVIEW  >  DASHBOARD",
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_breadcrumb.grid(row=0, column=0, padx=20, sticky="w")
        
        # Right aligned elements container
        self.right_container = ctk.CTkFrame(self, fg_color="transparent")
        self.right_container.grid(row=0, column=1, padx=20, sticky="e")
        
        # 2. Upload Custom Dataset Button
        self.btn_upload_data = ctk.CTkButton(
            master=self.right_container,
            text="📁 Upload Custom Dataset",
            font=FONTS["caption_bold"],
            height=32,
            fg_color=COLORS["accent"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self._on_upload_data_clicked
        )
        self.btn_upload_data.pack(side="left", padx=10)

        # 3. Search Box
        self.search_val = ctk.StringVar()
        self.search_entry = ctk.CTkEntry(
            master=self.right_container,
            placeholder_text="Search prompt text...",
            textvariable=self.search_val,
            width=200,
            height=32,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["bg"],
            border_color=COLORS["border"],
            text_color=COLORS["text_primary"]
        )
        self.search_entry.pack(side="left", padx=5)
        self.search_entry.bind("<Return>", self._on_search_entered)
        
        # 3. Status Dot Indicator
        self.status_dot = ctk.CTkLabel(
            master=self.right_container,
            text="●",
            font=("Segoe UI", 18),
            text_color=COLORS["secondary"], # green (ready) by default
            width=20
        )
        self.status_dot.pack(side="left", padx=5)
        
        self.lbl_status_text = ctk.CTkLabel(
            master=self.right_container,
            text="Ready",
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_status_text.pack(side="left", padx=(0, 15))
        
        # 4. Settings Gear Icon Button
        self.btn_settings = None
        assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "icons")
        settings_icon_path = os.path.join(assets_dir, "settings.png")
        
        ctk_img = None
        if os.path.exists(settings_icon_path):
            pil_img = Image.open(settings_icon_path)
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(16, 16))
            
        self.btn_settings = ctk.CTkButton(
            master=self.right_container,
            text="",
            image=ctk_img,
            width=32,
            height=32,
            corner_radius=8,
            fg_color="transparent",
            hover_color=COLORS["hover"],
            command=settings_callback
        )
        self.btn_settings.pack(side="left", padx=2)
        
    def set_breadcrumb(self, section, page_name):
        """Updates the left breadcrumb path."""
        self.lbl_breadcrumb.configure(text=f"{str(section).upper()}  >  {str(page_name).upper()}")
        
    def set_status(self, is_processing, text=""):
        """Toggles the status dot between ready (green) and processing (orange)."""
        if is_processing:
            self.status_dot.configure(text_color=COLORS["warning"]) # Orange/red warning
            self.lbl_status_text.configure(text=text or "Processing...")
        else:
            self.status_dot.configure(text_color=COLORS["secondary"]) # Green ready
            self.lbl_status_text.configure(text=text or "Ready")
            
    def _on_upload_data_clicked(self):
        """Navigates to Dataset page and triggers the upload file dialog."""
        app_win = self.winfo_toplevel()
        if hasattr(app_win, "show_page"):
            app_win.show_page("dataset")
            if "dataset" in app_win.pages and hasattr(app_win.pages["dataset"], "upload_custom_dataset"):
                app_win.pages["dataset"].upload_custom_dataset()

    def _on_search_entered(self, event):
        """Triggers the search callback when the user hits Enter."""
        query = self.search_val.get()
        if self.search_callback:
            self.search_callback(query)
