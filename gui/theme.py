"""
Theme configurations for GenAI Prompt Intelligence & Analytics System.
Defines color systems, fonts, and chart styles for CustomTkinter and Matplotlib.
"""
import customtkinter as ctk

# Color palette tuples for CustomTkinter widgets: (Light Mode, Dark Mode)
COLORS = {
    "bg": ("#F7F8FA", "#1E1F26"),
    "sidebar": ("#FFFFFF", "#181920"),
    "card": ("#FFFFFF", "#262832"),
    "primary": ("#5B4FE0", "#6C5CE7"),
    "secondary": ("#00C2A8", "#00C2A8"),
    "accent": ("#00C2A8", "#00C2A8"),
    "warning": ("#FF6B6B", "#FF6B6B"),
    "text_primary": ("#1E1F26", "#F5F6FA"),
    "text_secondary": ("#6B7280", "#9298A9"),
    "border": ("#E5E7EB", "#33353F"),
    "hover": ("#E8E7FC", "#4538C4"),
    "active": ("#DEDCFA", "#5B4FE0")
}

# Consistently used chart colors list
CHART_COLOR_SEQUENCE = ["#6C5CE7", "#00C2A8", "#FFA94D", "#FF6B6B", "#4D96FF", "#C77DFF"]

# Typography configuration
FONTS = {
    "title": ("Segoe UI", 22, "bold"),
    "header": ("Segoe UI", 16, "bold"),
    "subheader": ("Segoe UI", 14, "bold"),
    "body": ("Segoe UI", 13, "normal"),
    "body_bold": ("Segoe UI", 13, "bold"),
    "caption": ("Segoe UI", 11, "normal"),
    "caption_bold": ("Segoe UI", 11, "bold"),
    "stat_num": ("Segoe UI", 26, "bold"),
    "stat_lbl": ("Segoe UI", 10, "normal")
}

# Visual properties
SHAPES = {
    "card_radius": 14,
    "button_radius": 8,
    "border_width": 1
}

def apply_matplotlib_style(fig, ax, is_dark_mode=True):
    """
    Applies unified aesthetic styling to Matplotlib figures matching our app theme.
    """
    bg_color = COLORS["card"][1] if is_dark_mode else COLORS["card"][0]
    text_color = COLORS["text_primary"][1] if is_dark_mode else COLORS["text_primary"][0]
    grid_color = COLORS["border"][1] if is_dark_mode else COLORS["border"][0]
    
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    
    # Text and Label colors
    ax.title.set_color(text_color)
    ax.title.set_fontsize(10)
    ax.xaxis.label.set_color(text_color)
    ax.xaxis.label.set_fontsize(8.5)
    ax.yaxis.label.set_color(text_color)
    ax.yaxis.label.set_fontsize(8.5)
    
    # Style primary ticks
    ax.tick_params(colors=text_color, which='both', labelsize=8)
    
    # Style other nested axes like colorbars
    for a in fig.get_axes():
        if a != ax:
            a.title.set_color(text_color)
            a.title.set_fontsize(10)
            a.xaxis.label.set_color(text_color)
            a.xaxis.label.set_fontsize(8.5)
            a.yaxis.label.set_color(text_color)
            a.yaxis.label.set_fontsize(8.5)
            a.tick_params(colors=text_color, which='both', labelsize=8)
            
    # Hide top and right spines
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
        
    # Spine border colors
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(grid_color)
        ax.spines[spine].set_linewidth(1)
        
    # Add subtle grid lines
    ax.grid(True, linestyle="--", alpha=0.3, color=grid_color)
    
    # Adjust tight layout
    fig.tight_layout(pad=1.2)
