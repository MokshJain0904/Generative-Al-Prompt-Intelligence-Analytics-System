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
    def __init__(self, master, title="Analytics Visualizer", height=320, **kwargs):
        super().__init__(
            master=master,
            fg_color=COLORS["card"],
            corner_radius=SHAPES["card_radius"],
            height=height,
            **kwargs
        )
        self.canvas = None
        self.fig = None
        
        # Prevent collapsing to packed label size
        self.pack_propagate(False)
        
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

        # Attach interactive hover tooltips
        try:
            self.attach_interactive_hover(is_dark_mode)
        except Exception as e:
            import sys
            sys.stderr.write(f"Failed to attach hover tooltips: {e}\n")

    def attach_interactive_hover(self, is_dark_mode=True):
        """
        Attaches hover tooltips to display live data values on cursor movement.
        """
        if not self.fig:
            return

        bg_color = "#1E2235" if is_dark_mode else "#FFFFFF"
        border_color = "#6C5CE7" if is_dark_mode else "#4C6EF5"
        text_color = "#F1F5F9" if is_dark_mode else "#1E293B"

        annots = {}
        for ax in self.fig.axes:
            annot = ax.annotate(
                "",
                xy=(0, 0),
                xytext=(15, 15),
                textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.6", fc=bg_color, ec=border_color, lw=1.5, alpha=0.95),
                color=text_color,
                fontsize=9,
                fontweight="bold",
                zorder=5000
            )
            annot.set_visible(False)
            annots[ax] = annot

        def on_hover(event):
            vis_changed = False
            if event.inaxes and event.inaxes in annots:
                ax = event.inaxes
                annot = annots[ax]
                found = False
                tooltip_text = ""
                pos_x, pos_y = event.xdata, event.ydata

                # 1. Bar & Pie Patches
                for p in ax.patches:
                    if p.get_visible() and p.contains(event)[0]:
                        import matplotlib.patches as mpatches
                        if isinstance(p, mpatches.Wedge):
                            label = p.get_label()
                            pct = (p.theta2 - p.theta1) / 3.6
                            label_str = label if (label and not label.startswith("_")) else "Segment"
                            tooltip_text = f"{label_str}\nShare: {pct:.1f}%"
                            pos_x, pos_y = event.xdata, event.ydata
                            found = True
                            break
                        elif hasattr(p, "get_height"):
                            height = p.get_height()
                            width = p.get_width()
                            if width > 0 and height < 0.9: # Horizontal bar (barh)
                                val = width
                                y_center = p.get_y() + height / 2.0
                                pos_x, pos_y = val, y_center
                                y_labels = [l.get_text() for l in ax.get_yticklabels()]
                                y_ticks = ax.get_yticks()
                                lbl = ""
                                if len(y_ticks) > 0 and len(y_labels) == len(y_ticks):
                                    idx = int((abs(y_ticks - y_center)).argmin())
                                    if 0 <= idx < len(y_labels):
                                        lbl = y_labels[idx]
                                lbl_str = f"{lbl}: " if lbl else ""
                                tooltip_text = f"{lbl_str}{val:g}"
                            else: # Vertical bar
                                val = height
                                x_center = p.get_x() + width / 2.0
                                pos_x, pos_y = x_center, val
                                x_labels = [l.get_text() for l in ax.get_xticklabels()]
                                x_ticks = ax.get_xticks()
                                lbl = ""
                                if len(x_ticks) > 0 and len(x_labels) == len(x_ticks):
                                    idx = int((abs(x_ticks - x_center)).argmin())
                                    if 0 <= idx < len(x_labels):
                                        lbl = x_labels[idx]
                                lbl_str = f"{lbl}: " if lbl else ""
                                tooltip_text = f"{lbl_str}{val:g}"
                            found = True
                            break

                # 2. Collections (Scatter plots / Bubble points)
                if not found:
                    for coll in ax.collections:
                        if coll.get_visible():
                            cont, ind = coll.contains(event)
                            if cont and ind.get("ind") is not None and len(ind["ind"]) > 0:
                                idx = ind["ind"][0]
                                offsets = coll.get_offsets()
                                if idx < len(offsets):
                                    pos_x, pos_y = offsets[idx]
                                    label = coll.get_label()
                                    lbl_str = f"{label}\n" if (label and not label.startswith("_")) else ""
                                    tooltip_text = f"{lbl_str}X: {pos_x:.2f}, Y: {pos_y:.2f}"
                                    found = True
                                    break

                # 3. Heatmaps / Images
                if not found:
                    for img in ax.images:
                        if img.get_visible():
                            cont, _ = img.contains(event)
                            if cont and event.xdata is not None and event.ydata is not None:
                                col = int(round(event.xdata))
                                row = int(round(event.ydata))
                                arr = img.get_array()
                                if 0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]:
                                    val = arr[row, col]
                                    tooltip_text = f"Row {row}, Col {col}\nValue: {val:g}"
                                    pos_x, pos_y = event.xdata, event.ydata
                                    found = True
                                    break

                # 4. Lines (Line plots / curves)
                if not found:
                    for line in ax.lines:
                        if line.get_visible():
                            cont, ind = line.contains(event)
                            if cont and ind.get("ind") is not None and len(ind["ind"]) > 0:
                                idx = ind["ind"][0]
                                xdata = line.get_xdata()
                                ydata = line.get_ydata()
                                if idx < len(xdata) and idx < len(ydata):
                                    pos_x, pos_y = xdata[idx], ydata[idx]
                                    label = line.get_label()
                                    lbl_str = f"{label}\n" if (label and not label.startswith("_")) else ""
                                    tooltip_text = f"{lbl_str}X: {pos_x:g}, Y: {pos_y:g}"
                                    found = True
                                    break

                if found and tooltip_text:
                    annot.xy = (pos_x, pos_y)
                    annot.set_text(tooltip_text)
                    if not annot.get_visible():
                        annot.set_visible(True)
                        vis_changed = True
                else:
                    if annot.get_visible():
                        annot.set_visible(False)
                        vis_changed = True
            else:
                for ax_item, annot_item in annots.items():
                    if annot_item.get_visible():
                        annot_item.set_visible(False)
                        vis_changed = True

            if vis_changed:
                self.canvas.draw_idle()

        self.fig.canvas.mpl_connect("motion_notify_event", on_hover)
        
    def clear(self):
        """Cleans up matplotlib memory allocations and destroys canvas widgets."""
        if self.canvas:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
            
        if self.fig:
            plt.close(self.fig)
            self.fig = None
