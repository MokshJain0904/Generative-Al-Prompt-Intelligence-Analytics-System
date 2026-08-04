"""
NavButton widget for CustomTkinter sidebar navigation.
Supports collapsed icon-only states, text labels, and active highlight states.
"""
import os
import customtkinter as ctk
from PIL import Image
from gui.theme import COLORS, FONTS, SHAPES

class NavButton(ctk.CTkButton):
    """
    Custom navigation button matching the application theme.
    """
    def __init__(self, master, text, icon_path, command, collapsed=False, is_active=False, **kwargs):
        self.raw_text = text
        self.icon_path = icon_path
        self.collapsed = collapsed
        self.is_active = is_active
        
        # Load and scale icon
        self.ctk_image = None
        if icon_path and os.path.exists(icon_path):
            pil_img = Image.open(icon_path)
            self.ctk_image = ctk.CTkImage(
                light_image=pil_img,
                dark_image=pil_img,
                size=(18, 18)
            )
            
        # Determine button colors based on active state
        fg_color = COLORS["primary"] if is_active else "transparent"
        text_color = COLORS["text_primary"][1] if is_active else COLORS["text_secondary"]
        
        button_text = "" if collapsed else f"  {text}"
        
        super().__init__(
            master=master,
            text=button_text,
            image=self.ctk_image,
            command=command,
            fg_color=fg_color,
            text_color=text_color,
            hover_color=COLORS["hover"],
            font=FONTS["caption_bold"] if is_active else FONTS["caption"],
            corner_radius=SHAPES["button_radius"],
            height=36,
            anchor="w" if not collapsed else "center",
            **kwargs
        )
        
    def set_collapsed(self, collapsed):
        """Toggles the text display when sidebar collapses/expands."""
        self.collapsed = collapsed
        if collapsed:
            self.configure(text="", anchor="center")
        else:
            self.configure(text=f"  {self.raw_text}", anchor="w")
            
    def set_active(self, is_active):
        """Sets active highlight styling."""
        self.is_active = is_active
        if is_active:
            self.configure(
                fg_color=COLORS["primary"],
                text_color="#F5F6FA", # White/light text in active state
                font=FONTS["caption_bold"]
            )
        else:
            self.configure(
                fg_color="transparent",
                text_color=COLORS["text_secondary"],
                font=FONTS["caption"]
            )
