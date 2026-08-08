"""
Prompt Navigation Board Page for GenAI Prompt Intelligence & Analytics System.
Displays multi-model comparison bars and interactive model tabs (ChatGPT, Claude, Gemini, Llama)
allowing users to inspect and copy top winning prompts per model for every domain category.
"""
import customtkinter as ctk
from gui.theme import COLORS, FONTS, SHAPES
from core.prompt_board_engine import get_category_navigation_board
from utils.logger import get_logger

logger = get_logger()

# Distinct color badges for AI models
MODEL_COLORS = {
    "ChatGPT": ("#6C5CE7", "#5B4FE0"),
    "Claude": ("#00C2A8", "#00A892"),
    "Gemini": ("#4D96FF", "#3B82F6"),
    "Llama": ("#FFA94D", "#F59E0B"),
    "Tie": ("#9298A9", "#6B7280")
}

class PromptBoardPage(ctk.CTkScrollableFrame):
    """
    Interactive Prompt Navigation Board displaying multi-model win comparisons
    and model-specific winning prompts.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = app_controller.app_state
        self.board_data = None
        self.active_model_tabs = {} # Maps category_name -> selected model ('Top Overall', 'ChatGPT', etc.)
        
        # Grid configuration
        self.grid_columnconfigure(0, weight=1)
        
        # 1. Header Section
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Prompt Navigation Board",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 5), sticky="w")
        
        self.lbl_subtitle = ctk.CTkLabel(
            master=self,
            text="Compare head-to-head model win rates across prompt domains and switch between models to copy top prompts.",
            font=FONTS["body"],
            text_color=COLORS["text_secondary"],
            anchor="w"
        )
        self.lbl_subtitle.grid(row=1, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # 2. Concept Overview Card
        self.concept_card = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.concept_card.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        lbl_concept = ctk.CTkLabel(
            self.concept_card,
            text="💡 **Multi-Model Intelligence**: Every prompt category compares ChatGPT, Claude, Gemini, and Llama. "
                 "Click on any model tab below (e.g. Claude or Gemini) to view and copy the top winning prompts for that specific AI tool!",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            wraplength=1000,
            justify="left"
        )
        lbl_concept.pack(anchor="w", padx=15, pady=12)
        
        # 3. Filter Bar (Category Filter, Tool Filter, Search Entry)
        self.filter_bar = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.filter_bar.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        lbl_cat_flt = ctk.CTkLabel(self.filter_bar, text="Category Filter:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        lbl_cat_flt.pack(side="left", padx=(15, 5), pady=12)
        
        self.cat_filter = ctk.CTkOptionMenu(
            self.filter_bar,
            values=[
                "All Categories", 
                "Frontend & Web Dev", 
                "Python & Data Science", 
                "Systems & Linux", 
                "Reasoning & Science", 
                "Creative & Writing", 
                "Math & Logic", 
                "Business & Communication", 
                "General Queries"
            ],
            command=self._on_filter_changed,
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            corner_radius=SHAPES["button_radius"]
        )
        self.cat_filter.pack(side="left", padx=5, pady=12)
        
        lbl_tool_flt = ctk.CTkLabel(self.filter_bar, text="Leader Tool:", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        lbl_tool_flt.pack(side="left", padx=(15, 5), pady=12)
        
        self.tool_filter = ctk.CTkOptionMenu(
            self.filter_bar,
            values=["All Tools", "ChatGPT", "Claude", "Gemini", "Llama"],
            command=self._on_filter_changed,
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            corner_radius=SHAPES["button_radius"]
        )
        self.tool_filter.pack(side="left", padx=5, pady=12)
        
        self.search_entry = ctk.CTkEntry(
            self.filter_bar,
            placeholder_text="🔍 Search prompts...",
            font=FONTS["body"],
            width=240
        )
        self.search_entry.pack(side="right", padx=15, pady=12)
        self.search_entry.bind("<KeyRelease>", lambda e: self._on_filter_changed(None))
        
        # 4. Board Categories Container
        self.board_container = ctk.CTkFrame(self, fg_color="transparent")
        self.board_container.grid(row=4, column=0, sticky="nsew", padx=10)
        self.board_container.grid_columnconfigure(0, weight=1)
        
        self.category_widgets = []
        
    def on_visible(self):
        """Calculates navigation data and renders board cards."""
        self.refresh_board()
        
    def refresh_board(self):
        """Loads dataset records and builds category cards."""
        df_rec = self.state.df_records
        if df_rec is None or df_rec.empty:
            return
            
        self.board_data = get_category_navigation_board(df_rec)
        self.render_board()
        
    def _on_filter_changed(self, val):
        self.render_board()
        
    def render_board(self):
        """Clears and re-renders filtered category cards."""
        for w in self.category_widgets:
            w.destroy()
        self.category_widgets.clear()
        
        if not self.board_data or "categories" not in self.board_data:
            return
            
        cat_sel = self.cat_filter.get()
        tool_sel = self.tool_filter.get()
        query = self.search_entry.get().strip().lower()
        
        for cat_info in self.board_data["categories"]:
            cat_name = cat_info["category"]
            best_model = cat_info["best_model"]
            
            # Apply filters
            if cat_sel != "All Categories" and cat_name != cat_sel:
                continue
            if tool_sel != "All Tools" and best_model != tool_sel:
                continue
                
            # Default active model tab for this category
            if cat_name not in self.active_model_tabs:
                self.active_model_tabs[cat_name] = "Top Overall"
                
            active_tab = self.active_model_tabs[cat_name]
            
            # Get prompts for selected model tab
            model_prompts_dict = cat_info.get("model_prompts", {})
            top_prompts = model_prompts_dict.get(active_tab, model_prompts_dict.get("Top Overall", []))
            
            # Filter prompts by search query if typed
            if query:
                top_prompts = [
                    p for p in top_prompts 
                    if query in p["prompt"].lower() or query in p["winner"].lower() or query in cat_name.lower()
                ]
                if not top_prompts:
                    continue
                    
            # 1. Main Category Card Frame
            cat_card = ctk.CTkFrame(self.board_container, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
            cat_card.pack(fill="x", pady=10)
            self.category_widgets.append(cat_card)
            
            # Header Row (Category title + prompt count)
            header_frame = ctk.CTkFrame(cat_card, fg_color="transparent")
            header_frame.pack(fill="x", padx=20, pady=(15, 5))
            
            lbl_cat = ctk.CTkLabel(
                header_frame,
                text=cat_name.upper(),
                font=("Segoe UI", 14, "bold"),
                text_color=COLORS["primary"][1]
            )
            lbl_cat.pack(side="left")
            
            lbl_count = ctk.CTkLabel(
                header_frame,
                text=f"{cat_info['total_prompts']} Prompts Evaluated",
                font=FONTS["caption"],
                text_color=COLORS["text_secondary"]
            )
            lbl_count.pack(side="right")
            
            # 2. Multi-Model Comparison Win-Rate Bar
            comp_bar_frame = ctk.CTkFrame(cat_card, fg_color=COLORS["bg"], corner_radius=8)
            comp_bar_frame.pack(fill="x", padx=20, pady=(5, 10))
            
            lbl_comp_hdr = ctk.CTkLabel(
                comp_bar_frame,
                text="Model Win Comparison:",
                font=FONTS["caption_bold"],
                text_color=COLORS["text_secondary"]
            )
            lbl_comp_hdr.pack(side="left", padx=(12, 10), pady=6)
            
            # Add colored badges for each model
            mb = cat_info["model_breakdown"]
            for m_name in ["ChatGPT", "Claude", "Gemini", "Llama", "Tie"]:
                m_stats = mb.get(m_name, {"wins": 0, "win_rate": 0.0})
                w_count = m_stats["wins"]
                w_rate = m_stats["win_rate"]
                
                b_color = MODEL_COLORS.get(m_name, COLORS["primary"])[0]
                
                badge = ctk.CTkFrame(comp_bar_frame, fg_color="transparent")
                badge.pack(side="left", padx=6, pady=6)
                
                lbl_b = ctk.CTkLabel(
                    badge,
                    text=f"● {m_name}: {w_rate}% ({w_count})",
                    font=("Segoe UI", 10, "bold"),
                    text_color=b_color
                )
                lbl_b.pack()
                
            # 3. Model Selector Tabs Row
            tabs_frame = ctk.CTkFrame(cat_card, fg_color="transparent")
            tabs_frame.pack(anchor="w", padx=20, pady=(4, 8))
            
            lbl_tab_prompt = ctk.CTkLabel(
                tabs_frame,
                text="Show Top Prompts Won By:",
                font=FONTS["caption_bold"],
                text_color=COLORS["text_secondary"]
            )
            lbl_tab_prompt.pack(side="left", padx=(0, 10))
            
            tab_options = ["Top Overall", "ChatGPT", "Claude", "Gemini", "Llama"]
            for tab_name in tab_options:
                is_active = (active_tab == tab_name)
                btn_tab = ctk.CTkButton(
                    tabs_frame,
                    text=tab_name,
                    font=("Segoe UI", 10, "bold" if is_active else "normal"),
                    width=90,
                    height=24,
                    corner_radius=6,
                    fg_color=COLORS["primary"] if is_active else COLORS["bg"],
                    text_color="#FFFFFF" if is_active else COLORS["text_primary"],
                    hover_color=COLORS["hover"]
                )
                # Command closure
                btn_tab.configure(command=lambda c=cat_name, t=tab_name: self._select_model_tab(c, t))
                btn_tab.pack(side="left", padx=3)
                
            # 4. Top Prompts List Frame
            prompts_container = ctk.CTkFrame(cat_card, fg_color="transparent")
            prompts_container.pack(fill="x", padx=20, pady=(2, 10))
            
            for idx, p_item in enumerate(top_prompts, start=1):
                p_box = ctk.CTkFrame(prompts_container, fg_color=COLORS["bg"], corner_radius=8)
                p_box.pack(fill="x", pady=4)
                
                p_hdr = ctk.CTkFrame(p_box, fg_color="transparent")
                p_hdr.pack(fill="x", padx=12, pady=(8, 2))
                
                lbl_rank = ctk.CTkLabel(
                    p_hdr,
                    text=f"Prompt #{idx}  ({active_tab})",
                    font=("Segoe UI", 11, "bold"),
                    text_color=COLORS["text_primary"]
                )
                lbl_rank.pack(side="left")
                
                winner_name = p_item['winner']
                w_color = MODEL_COLORS.get(winner_name, COLORS["primary"])[0]
                lbl_winner_tag = ctk.CTkLabel(
                    p_hdr,
                    text=f"🏆 Winner: {winner_name}",
                    font=("Segoe UI", 11, "bold"),
                    text_color=w_color
                )
                lbl_winner_tag.pack(side="right")
                
                # Prompt Text Box
                txt_prompt = ctk.CTkTextbox(
                    p_box,
                    height=55,
                    font=("Segoe UI", 11),
                    fg_color=COLORS["card"],
                    text_color=COLORS["text_primary"],
                    wrap="word"
                )
                txt_prompt.pack(fill="x", padx=12, pady=4)
                txt_prompt.insert("1.0", p_item["prompt"])
                txt_prompt.configure(state="disabled")
                
                # Footer actions (Word count + Copy Button)
                ftr = ctk.CTkFrame(p_box, fg_color="transparent")
                ftr.pack(fill="x", padx=12, pady=(2, 8))
                
                lbl_words = ctk.CTkLabel(
                    ftr,
                    text=f"Length: {p_item['word_count']} words",
                    font=FONTS["caption"],
                    text_color=COLORS["text_secondary"]
                )
                lbl_words.pack(side="left")
                
                prompt_text_to_copy = p_item["prompt"]
                btn_copy = ctk.CTkButton(
                    ftr,
                    text="📋 Copy Prompt",
                    font=FONTS["caption_bold"],
                    width=105,
                    height=24,
                    fg_color=COLORS["primary"],
                    hover_color=COLORS["hover"],
                    corner_radius=4
                )
                btn_copy.configure(command=lambda p=prompt_text_to_copy, b=btn_copy: self._copy_prompt_to_clipboard(p, b))
                btn_copy.pack(side="right")
                
            ctk.CTkFrame(cat_card, height=6, fg_color="transparent").pack()
            
    def _select_model_tab(self, cat_name, tab_name):
        """Switches active model tab for a category and re-renders board."""
        self.active_model_tabs[cat_name] = tab_name
        self.render_board()
        
    def _copy_prompt_to_clipboard(self, prompt_text, button_widget):
        """Copies prompt text to system clipboard and provides feedback."""
        try:
            self.clipboard_clear()
            self.clipboard_append(prompt_text)
            self.update()
            button_widget.configure(text="✔ Copied!")
            self.after(2000, lambda: button_widget.configure(text="📋 Copy Prompt"))
        except Exception as e:
            logger.error(f"Failed to copy prompt: {e}")
