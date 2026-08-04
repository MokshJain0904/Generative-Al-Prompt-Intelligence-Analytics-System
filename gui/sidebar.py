"""
Sidebar navigation menu for GenAI Prompt Intelligence & Analytics System.
Groups page links into labeled categories, supports active highlight states,
and implements a hamburger toggle to collapse from 220px to 60px width.
"""
import os
import customtkinter as ctk
from PIL import Image
from gui.theme import COLORS, FONTS, SHAPES
from gui.widgets.nav_button import NavButton

class Sidebar(ctk.CTkFrame):
    """
    Collapsible left sidebar for page routing.
    """
    def __init__(self, master, nav_callback, **kwargs):
        super().__init__(
            master=master,
            fg_color=COLORS["sidebar"],
            width=220,
            corner_radius=0,
            border_width=1,
            border_color=COLORS["border"][1],
            **kwargs
        )
        
        self.nav_callback = nav_callback
        self.collapsed = False
        self.active_page = "dashboard"
        
        # Prevent automatic resizing based on children
        self.pack_propagate(False)
        
        # Icon base directory
        self.icons_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 
            "assets", "icons"
        )
        
        # 1. Top Logo + Hamburger Frame
        self.top_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.top_frame.pack(fill="x", padx=10, pady=(15, 20))
        
        # Hamburger button
        h_icon_path = os.path.join(self.icons_dir, "hamburger.png")
        h_img = None
        if os.path.exists(h_icon_path):
            pil_img = Image.open(h_icon_path)
            h_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(16, 16))
            
        self.btn_toggle = ctk.CTkButton(
            master=self.top_frame,
            text="",
            image=h_img,
            width=32,
            height=32,
            corner_radius=8,
            fg_color="transparent",
            hover_color=COLORS["hover"],
            command=self.toggle_collapse
        )
        self.btn_toggle.pack(side="right")
        
        # Logo Label (Title)
        self.lbl_title = ctk.CTkLabel(
            master=self.top_frame,
            text="GenAI Prompt Intel",
            font=("Segoe UI", 14, "bold"),
            text_color=COLORS["primary"][1], # Hex primary
            anchor="w"
        )
        self.lbl_title.pack(side="left", fill="x", expand=True, padx=(5, 0))
        
        # 2. Main Navigation Panel (with categories)
        # Using CTkScrollableFrame to prevent clipping in smaller heights
        self.menu_container = ctk.CTkScrollableFrame(
            master=self,
            fg_color="transparent",
            corner_radius=0
        )
        self.menu_container.pack(fill="both", expand=True, padx=4, pady=2)
        
        # Page Groups definitions: list of dicts: group title + page specifications
        self.groups = [
            {
                "title": "Overview",
                "pages": [
                    {"key": "dashboard", "label": "Dashboard", "icon": "dashboard"},
                    {"key": "dataset", "label": "Dataset Overview", "icon": "dataset"}
                ]
            },
            {
                "title": "Text Mining",
                "pages": [
                    {"key": "preprocessing", "label": "Text Preprocessing", "icon": "preprocessing"},
                    {"key": "keyword", "label": "Keyword Intelligence", "icon": "keyword"},
                    {"key": "ngram", "label": "N-Gram Analysis", "icon": "ngram"},
                    {"key": "topic", "label": "Topic Intelligence", "icon": "topic"}
                ]
            },
            {
                "title": "Machine Learning",
                "pages": [
                    {"key": "clustering", "label": "Prompt Clustering", "icon": "clustering"},
                    {"key": "classification", "label": "Prompt Classification", "icon": "classification"},
                    {"key": "similarity", "label": "Similarity Analysis", "icon": "similarity"},
                    {"key": "association", "label": "Association Rules", "icon": "association"}
                ]
            },
            {
                "title": "Insights",
                "pages": [
                    {"key": "sentiment", "label": "Sentiment Analysis", "icon": "sentiment"},
                    {"key": "battle", "label": "Model Battle", "icon": "battle"},
                    {"key": "visualization", "label": "Visualization Center", "icon": "visualization"}
                ]
            },
            {
                "title": "System",
                "pages": [
                    {"key": "reports", "label": "Reports & Summary", "icon": "reports"},
                    {"key": "settings", "label": "Settings", "icon": "settings"},
                    {"key": "about", "label": "About Project", "icon": "about"}
                ]
            }
        ]
        
        self.buttons = {}
        self.headers = []
        
        # Build Sidebar menu dynamically
        for group in self.groups:
            # Group Header Label
            header_lbl = ctk.CTkLabel(
                master=self.menu_container,
                text=str(group["title"]).upper(),
                font=("Segoe UI", 9, "bold"),
                text_color=COLORS["text_secondary"],
                anchor="w"
            )
            header_lbl.pack(fill="x", padx=12, pady=(12, 4))
            self.headers.append(header_lbl)
            
            for page in group["pages"]:
                k = page["key"]
                lbl_txt = page["label"]
                icon_file = os.path.join(self.icons_dir, f"{page['icon']}.png")
                
                # Custom Command Closure
                cmd = lambda val=k: self._on_button_clicked(val)
                
                btn = NavButton(
                    master=self.menu_container,
                    text=lbl_txt,
                    icon_path=icon_file,
                    command=cmd,
                    collapsed=self.collapsed,
                    is_active=(k == self.active_page)
                )
                btn.pack(fill="x", padx=6, pady=2)
                self.buttons[k] = btn
                
    def toggle_collapse(self):
        """Collapses sidebar to 60px width or expands to 220px."""
        self.collapsed = not self.collapsed
        new_width = 60 if self.collapsed else 220
        
        # Apply new width
        self.configure(width=new_width)
        
        # Toggle top logo label visibility
        if self.collapsed:
            self.lbl_title.pack_forget()
        else:
            self.lbl_title.pack(side="left", fill="x", expand=True, padx=(5, 0))
            
        # Toggle section group header visibility
        for hdr in self.headers:
            if self.collapsed:
                hdr.pack_forget()
            else:
                # Need to find parent group name to restore correct layout
                # Simple unpack-repack structure
                hdr.pack(fill="x", padx=12, pady=(12, 4))
                
        # Re-pack buttons to update layout anchors
        for btn in self.buttons.values():
            btn.set_collapsed(self.collapsed)
            
        # In tkinter, packing changes order unless we carefully lay them out.
        # But since we just call pack_forget or configure, geometry manager preserves ordering.
        # Just to be safe, if we hide/show headers, let's rebuild packing to keep order.
        if not self.collapsed:
            self._repack_all()
            
    def _repack_all(self):
        """Repacks everything in the menu container to preserve scroll group ordering."""
        # Unpack everything
        for hdr in self.headers:
            hdr.pack_forget()
        for btn in self.buttons.values():
            btn.pack_forget()
            
        # Repack in order
        for group in self.groups:
            hdr = next((h for h in self.headers if h.cget("text") == group["title"].upper()), None)
            if hdr:
                hdr.pack(fill="x", padx=12, pady=(12, 4))
            for page in group["pages"]:
                btn = self.buttons[page["key"]]
                btn.pack(fill="x", padx=6, pady=2)
                
    def _on_button_clicked(self, page_key):
        """Switches the active button highlights and runs navigation callback."""
        self.set_active_page(page_key)
        self.nav_callback(page_key)
        
    def set_active_page(self, page_key):
        """Updates internal state and highlights selected sidebar button."""
        if page_key not in self.buttons:
            return
            
        self.active_page = page_key
        for k, btn in self.buttons.items():
            btn.set_active(k == page_key)
