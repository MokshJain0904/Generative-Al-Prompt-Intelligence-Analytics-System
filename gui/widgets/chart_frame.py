"""
ChartFrame widget for hosting embedded Matplotlib plots within CustomTkinter frames.
Integrates FigureCanvasTkAgg, automatically applies themed styles, and exports captures to PNG.
"""
import os
import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from gui.theme import COLORS, apply_matplotlib_style, SHAPES
from utils.state import AppState

EXPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output", "exports")

class ChartFrame(ctk.CTkFrame):
    """
    Frame class that handles embedded matplotlib charts and exports them.
    """
    def __init__(self, master, title="Analytics Visualizer", **kwargs):
        super().__init__(
            master=master,
            fg_color=COLORS["card"],
            corner_radius=SHAPES["card_radius"],
            **kwargs
        )
        self.canvas = None
        self.fig = None
        
        # Simple heading label for charts
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text=title,
            font=("Segoe UI", 12, "bold"),
            text_color=COLORS["text_secondary"]
        )
        self.lbl_title.pack(anchor="nw", padx=16, pady=(12, 0))
        
    def draw_chart(self, plot_func, *args, save_filename=None, **kwargs):
        """
        Draws a plot inside the frame and saves a PNG capture to output/exports/.
        
        Args:
            plot_func (callable): Function signature: plot_func(fig, ax, *args, **kwargs)
            save_filename (str, optional): Target file name (e.g. 'Keywords_chart.png')
        """
        self.clear()
        
        state = AppState()
        is_dark_mode = state.theme == "dark"
        
        # Create standard figure size
        self.fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=100)
        
        # Call user's custom plot logic
        try:
            plot_func(self.fig, ax, *args, **kwargs)
        except Exception as e:
            ax.clear()
            ax.text(0.5, 0.5, f"Error rendering chart:\n{e}", 
                    ha="center", va="center", color=COLORS["warning"][0])
            
        # Apply standard theme configurations
        apply_matplotlib_style(self.fig, ax, is_dark_mode)
        
        # Save a PNG capture of the chart for the gallery/reports
        if save_filename:
            try:
                os.makedirs(EXPORT_DIR, exist_ok=True)
                full_path = os.path.join(EXPORT_DIR, save_filename)
                self.fig.savefig(
                    full_path, 
                    dpi=100, 
                    bbox_inches='tight', 
                    facecolor=self.fig.get_facecolor(), 
                    edgecolor='none'
                )
            except Exception as e:
                import sys
                sys.stderr.write(f"Failed to auto-save chart image: {e}\n")
        
        # Mount to canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=(4, 12))
        
    def clear(self):
        """Cleans up matplotlib memory allocations and destroys canvas widgets."""
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
            
        if self.fig:
            plt.close(self.fig)
            self.fig = None
