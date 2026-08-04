"""
About Page for GenAI Prompt Intelligence & Analytics System.
Displays project objectives, B.Tech microproject metadata, tech stacks,
and a visual 5-step methodology stepper (Parse -> Clean -> Mine -> Model -> Report).
"""
import customtkinter as ctk
from gui.theme import COLORS, FONTS, SHAPES

class AboutPage(ctk.CTkFrame):
    """
    Project description and informational stepper page.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = app_controller.app_state
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1) # Main area scrollable
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="About Project & Methodology",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 15), sticky="w")
        
        # Main scrollable panel
        self.main_scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.main_scroll.grid(row=1, column=0, sticky="nsew", padx=10)
        self.main_scroll.grid_columnconfigure(0, weight=1)
        
        # 1. Project Info Card
        self.info_card = ctk.CTkFrame(self.main_scroll, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.info_card.pack(fill="x", pady=10)
        
        lbl_head = ctk.CTkLabel(self.info_card, text="Generative AI Prompt Intelligence & Analytics System", font=FONTS["header"], text_color=COLORS["primary"][1])
        lbl_head.pack(anchor="w", padx=20, pady=(15, 5))
        
        lbl_desc = ctk.CTkLabel(
            self.info_card,
            text="This desktop application is developed as a B.Tech Data Mining & Business Intelligence (DMBI) microproject. "
                 "It serves as a comprehensive offline analytics system that processes, structures, and models text prompts, model responses, "
                 "and user feedback from LLM interaction comparisons.\n\n"
                 "The entire workspace processes logic 100% offline using traditional statistics, machine learning, and natural language "
                 "processing libraries, without calling external web APIs at runtime.",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            wraplength=1000,
            justify="left"
        )
        lbl_desc.pack(anchor="w", padx=20, pady=(5, 15))
        
        # 2. Tech Stack Badges
        self.tech_card = ctk.CTkFrame(self.main_scroll, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.tech_card.pack(fill="x", pady=10)
        
        lbl_tech_hdr = ctk.CTkLabel(self.tech_card, text="SYSTEM TECHNOLOGY STACK", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        lbl_tech_hdr.pack(anchor="w", padx=20, pady=(15, 8))
        
        self.badges_frame = ctk.CTkFrame(self.tech_card, fg_color="transparent")
        self.badges_frame.pack(fill="x", padx=20, pady=(0, 15))
        
        techs = [
            ("Python 3.10+", COLORS["primary"]),
            ("CustomTkinter UI", COLORS["primary"]),
            ("Pandas & NumPy Dataframes", COLORS["primary"]),
            ("Scikit-Learn ML Engines", COLORS["primary"]),
            ("NLTK NLP Suite", COLORS["primary"]),
            ("Mlxtend Apriori Rules", COLORS["primary"]),
            ("Matplotlib Charts", COLORS["primary"]),
            ("ReportLab PDF Publisher", COLORS["primary"]),
            ("Pillow Icon Rendering", COLORS["primary"])
        ]
        
        for name, col_set in techs:
            badge = ctk.CTkFrame(self.badges_frame, fg_color=COLORS["bg"], corner_radius=6, border_width=1, border_color=COLORS["border"])
            badge.pack(side="left", padx=5, pady=2)
            lbl = ctk.CTkLabel(badge, text=name, font=("Segoe UI", 11, "bold"), text_color=COLORS["text_primary"])
            lbl.pack(padx=8, pady=3)
            
        # 3. Methodology Stepper (Stepper Layout)
        self.step_card = ctk.CTkFrame(self.main_scroll, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.step_card.pack(fill="x", pady=10)
        
        lbl_step_hdr = ctk.CTkLabel(self.step_card, text="CORE PROCESSING METHODOLOGY (5-STAGE LIFECYCLE)", font=FONTS["caption_bold"], text_color=COLORS["text_secondary"])
        lbl_step_hdr.pack(anchor="w", padx=20, pady=(15, 10))
        
        steps = [
            ("1. PARSE", "Regex Block Extractor", "Extracts structured prompt comparisons, response sets, winner tags, and user reviews from block-formatted data/dataset.txt files using regular expressions."),
            ("2. CLEAN", "Natural Language Preprocessing", "Transforms raw text payloads into normalized word lists by running lowercasing, punctuation filtering, stopword masking, and WordNet lemmatization."),
            ("3. MINE", "Feature Weight Discovery", "Builds mathematical representations using TF-IDF vectors, unigram/bigram/trigram vocabularies, and association rules mined with the Apriori frequent itemsets algorithm."),
            ("4. MODEL", "Semantic Machine Learning", "Runs unsupervised latent themes categorizer (LDA), K-Means spatial coordinate clustering (reduced with PCA), and predictive model classifiers (NB and Random Forest)."),
            ("5. REPORT", "Insights & Exports Output", "Publishes multi-page analytical summaries with ReportLab PDFs, exports relational grids to CSV files, and saves figures to the Visualization Center gallery.")
        ]
        
        for num_label, title, desc in steps:
            step_row = ctk.CTkFrame(self.step_card, fg_color=COLORS["bg"], corner_radius=SHAPES["button_radius"])
            step_row.pack(fill="x", padx=20, pady=5)
            
            # Left Tag
            lbl_num = ctk.CTkLabel(
                step_row,
                text=num_label,
                font=("Segoe UI", 11, "bold"),
                text_color="#F5F6FA",
                fg_color=COLORS["primary"][1], # lavender background
                corner_radius=4,
                width=80,
                height=22
            )
            lbl_num.pack(side="left", padx=15, pady=10)
            
            # Text layout
            txt_layout = ctk.CTkFrame(step_row, fg_color="transparent")
            txt_layout.pack(side="left", fill="both", expand=True, padx=10, pady=5)
            
            lbl_title = ctk.CTkLabel(txt_layout, text=title, font=FONTS["body_bold"], text_color=COLORS["text_primary"], anchor="w")
            lbl_title.pack(anchor="nw")
            
            lbl_desc = ctk.CTkLabel(txt_layout, text=desc, font=FONTS["caption"], text_color=COLORS["text_secondary"], wraplength=700, justify="left", anchor="w")
            lbl_desc.pack(anchor="nw")
            
        # 4. Project Meta details
        self.meta_panel = ctk.CTkFrame(self.main_scroll, fg_color="transparent")
        self.meta_panel.pack(fill="x", pady=(15, 30))
        
        lbl_v = ctk.CTkLabel(
            self.meta_panel,
            text="System Version: v1.0.0 (Release Build)  |  B.Tech Data Mining & Business Intelligence Microproject Suite",
            font=FONTS["caption"],
            text_color=COLORS["text_secondary"],
            justify="center"
        )
        lbl_v.pack(fill="x")
