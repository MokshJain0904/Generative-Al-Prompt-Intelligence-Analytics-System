"""
TableFrame widget for displaying paginated, scrollable tabular data in CustomTkinter.
Supports dynamically sized columns, bold headers, cell text truncation, and pagination controls.
"""
import customtkinter as ctk
from gui.theme import COLORS, FONTS, SHAPES

class TableFrame(ctk.CTkFrame):
    """
    Custom paginated table component for data frames.
    """
    def __init__(self, master, headers, rows_per_page=15, **kwargs):
        super().__init__(
            master=master,
            fg_color=COLORS["card"],
            corner_radius=SHAPES["card_radius"],
            **kwargs
        )
        
        self.headers = headers
        self.rows_per_page = rows_per_page
        self.all_data = [] # List of lists or list of dicts
        self.current_page = 0
        self.cell_widgets = []
        
        # Grid layout: 0 = header, 1 = scroll container, 2 = footer/pagination
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        # 1. Header Frame
        self.header_frame = ctk.CTkFrame(self, fg_color="transparent", height=32)
        self.header_frame.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))
        
        # Configure columns inside header
        num_cols = len(headers)
        for i in range(num_cols):
            self.header_frame.grid_columnconfigure(i, weight=1, uniform="table_col")
            lbl = ctk.CTkLabel(
                master=self.header_frame,
                text=str(headers[i]).upper(),
                font=FONTS["caption_bold"],
                text_color=COLORS["text_primary"],
                anchor="w"
            )
            lbl.grid(row=0, column=i, padx=8, pady=4, sticky="w")
            
        # Divider Line
        self.divider = ctk.CTkFrame(self, height=1, fg_color=COLORS["border"])
        self.divider.grid(row=0, column=0, sticky="ews", padx=12)
        
        # 2. Scrollable Body
        self.scroll_body = ctk.CTkScrollableFrame(
            master=self,
            fg_color="transparent",
            corner_radius=0
        )
        self.scroll_body.grid(row=1, column=0, sticky="nsew", padx=4, pady=2)
        for i in range(num_cols):
            self.scroll_body.grid_columnconfigure(i, weight=1, uniform="table_col")
            
        # 3. Footer / Pagination Frame
        self.footer_frame = ctk.CTkFrame(self, fg_color="transparent", height=40)
        self.footer_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 12))
        
        self.btn_prev = ctk.CTkButton(
            master=self.footer_frame,
            text="◀ Prev",
            width=70,
            height=28,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            command=self.prev_page
        )
        self.btn_prev.pack(side="left", padx=5)
        
        self.lbl_page_info = ctk.CTkLabel(
            master=self.footer_frame,
            text="Page 1 of 1",
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"]
        )
        self.lbl_page_info.pack(side="left", expand=True)
        
        self.btn_next = ctk.CTkButton(
            master=self.footer_frame,
            text="Next ▶",
            width=70,
            height=28,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            command=self.next_page
        )
        self.btn_next.pack(side="right", padx=5)
        
    def set_data(self, rows):
        """Loads data rows and resets page count."""
        self.all_data = list(rows)
        self.current_page = 0
        self.render_page()
        
    def render_page(self):
        """Cleans current row widgets and draws cells for the active page."""
        # 1. Destroy existing cell widgets
        for widget in self.cell_widgets:
            widget.destroy()
        self.cell_widgets.clear()
        
        # 2. Slice data for the page
        total_rows = len(self.all_data)
        total_pages = max(1, (total_rows + self.rows_per_page - 1) // self.rows_per_page)
        
        # Keep current page bounded
        if self.current_page >= total_pages:
            self.current_page = total_pages - 1
        if self.current_page < 0:
            self.current_page = 0
            
        start_idx = self.current_page * self.rows_per_page
        end_idx = min(start_idx + self.rows_per_page, total_rows)
        
        page_data = self.all_data[start_idx:end_idx]
        
        # Update pagination buttons
        self.btn_prev.configure(state="normal" if self.current_page > 0 else "disabled")
        self.btn_next.configure(state="normal" if self.current_page < total_pages - 1 else "disabled")
        self.lbl_page_info.configure(text=f"Showing {start_idx+1}-{end_idx} of {total_rows} records | Page {self.current_page+1} of {total_pages}")
        
        # 3. Draw rows
        num_cols = len(self.headers)
        for row_idx, row_vals in enumerate(page_data):
            # Alternating row backgrounds
            row_bg = "transparent" if row_idx % 2 == 0 else COLORS["bg"]
            
            # Row container to hold grid cells and give background highlight
            row_frame = ctk.CTkFrame(
                master=self.scroll_body,
                fg_color=row_bg,
                corner_radius=4,
                height=28
            )
            row_frame.grid(row=row_idx, column=0, columnspan=num_cols, sticky="ew", pady=1)
            self.cell_widgets.append(row_frame)
            
            for i in range(num_cols):
                row_frame.grid_columnconfigure(i, weight=1, uniform="table_col")
                val = str(row_vals[i]) if i < len(row_vals) else ""
                
                # Truncate cell text for clean rendering
                max_len = 70
                truncated_val = val[:max_len] + "..." if len(val) > max_len else val
                
                lbl = ctk.CTkLabel(
                    master=row_frame,
                    text=truncated_val,
                    font=FONTS["caption"],
                    text_color=COLORS["text_primary"],
                    anchor="w"
                )
                lbl.grid(row=0, column=i, padx=8, pady=4, sticky="ew")
                
    def next_page(self):
        total_rows = len(self.all_data)
        total_pages = (total_rows + self.rows_per_page - 1) // self.rows_per_page
        if self.current_page < total_pages - 1:
            self.current_page += 1
            self.render_page()
            
    def prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            self.render_page()
