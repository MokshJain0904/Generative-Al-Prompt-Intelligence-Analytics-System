"""
LoadingOverlay widget for displaying indeterminate progress animations during ML fits.
Draws a full-frame overlay block containing a message and pulsing CTkProgressBar.
"""
import customtkinter as ctk
from gui.theme import COLORS, FONTS, SHAPES

class LoadingOverlay(ctk.CTkFrame):
    """
    An overlay panel designed to cover content during asynchronous computations.
    """
    def __init__(self, master, message="Computing analytics...", **kwargs):
        super().__init__(
            master=master,
            fg_color=COLORS["bg"], # Use background color to blend in
            corner_radius=SHAPES["card_radius"],
            **kwargs
        )
        
        # Center elements
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # Inner content frame
        self.inner_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.inner_frame.grid(row=0, column=0)
        
        # Loading message
        self.lbl_msg = ctk.CTkLabel(
            master=self.inner_frame,
            text=message,
            font=FONTS["subheader"],
            text_color=COLORS["text_primary"]
        )
        self.lbl_msg.pack(pady=10)
        
        # Indeterminate Progress Bar
        self.progress_bar = ctk.CTkProgressBar(
            master=self.inner_frame,
            width=260,
            height=6,
            corner_radius=3,
            mode="indeterminate",
            progress_color=COLORS["primary"]
        )
        self.progress_bar.pack(pady=5)
        self.progress_bar.start()
        
    def set_message(self, new_message):
        """Allows updating the loading message text dynamically."""
        self.lbl_msg.configure(text=new_message)
        
    def show(self):
        """Displays overlay dynamically using grid or pack depending on parent geometry manager."""
        self.progress_bar.start()
        # If parent has grid slaves, we must use grid to avoid Tkinter layout collision
        if self.master.grid_slaves():
            self.grid(row=0, column=0, rowspan=100, columnspan=100, sticky="nsew")
        else:
            self.pack(fill="both", expand=True)
        
    def hide(self):
        """Hides overlay."""
        self.progress_bar.stop()
        if self.grid_info():
            self.grid_forget()
        else:
            self.pack_forget()
