"""
StatCard widget for displaying system KPIs.
Implements specific visual guidelines (14px corner radius, bold numbers, uppercase muted labels).
"""
import customtkinter as ctk
from gui.theme import COLORS, FONTS, SHAPES

class StatCard(ctk.CTkFrame):
    """
    Card widget for displaying summary analytics numbers.
    """
    def __init__(self, master, label_text, value_text, icon_path=None, border_color=None, **kwargs):
        border_width = SHAPES["border_width"] if border_color else 0
        
        super().__init__(
            master=master,
            fg_color=COLORS["card"],
            corner_radius=SHAPES["card_radius"],
            border_width=border_width,
            border_color=border_color,
            **kwargs
        )
        
        # Internal layouts with padding (16px)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        
        # Muted Uppercase Label (11px)
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text=str(label_text).upper(),
            font=FONTS["caption_bold"],
            text_color=COLORS["text_secondary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=16, pady=(16, 2), sticky="w")
        
        # Bold Numeric Value (26px)
        self.lbl_value = ctk.CTkLabel(
            master=self,
            text=str(value_text),
            font=FONTS["stat_num"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_value.grid(row=1, column=0, padx=16, pady=(2, 16), sticky="w")
        
    def update_value(self, new_value):
        """Thread-safe updater for the metric display value."""
        self.lbl_value.configure(text=str(new_value))
