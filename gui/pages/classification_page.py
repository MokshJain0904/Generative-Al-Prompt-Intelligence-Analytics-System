"""
Prompt Classification Page for GenAI Prompt Intelligence & Analytics System.
Trains Multinomial Naive Bayes and Random Forest classifiers to predict Winners or Categories.
Renders confusion matrix heatmaps, feature importance charts, and model comparison metrics.
"""
import threading
import customtkinter as ctk
import pandas as pd
import numpy as np
from gui.theme import COLORS, FONTS, SHAPES, CHART_COLOR_SEQUENCE
from gui.widgets.stat_card import StatCard
from gui.widgets.chart_frame import ChartFrame
from gui.widgets.table_frame import TableFrame
from gui.widgets.loading_overlay import LoadingOverlay
from utils.state import AppState
from utils.logger import get_logger
from core.classification import train_and_evaluate_classifiers

logger = get_logger()

class ClassificationPage(ctk.CTkScrollableFrame):
    """
    Classifier training page displaying confusion matrices and model benchmarks.
    """
    def __init__(self, master, app_controller, **kwargs):
        super().__init__(master=master, fg_color="transparent", **kwargs)
        self.app = app_controller
        self.state = AppState()
        
        # Grid layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1) # Main workspace takes weight
        
        # Title
        self.lbl_title = ctk.CTkLabel(
            master=self,
            text="Predictive Winner Engine (Naive Bayes & Random Forest)",
            font=FONTS["title"],
            text_color=COLORS["text_primary"],
            anchor="w"
        )
        self.lbl_title.grid(row=0, column=0, padx=10, pady=(0, 10), sticky="w")

        # Plain-English Explanation Card
        self.explanation_card = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.explanation_card.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_exp = ctk.CTkLabel(
            self.explanation_card,
            text="💡 Plain-English Concept: Supervised machine learning algorithms (Naive Bayes and Random Forest) train on past prompt comparisons to automatically predict which LLM (ChatGPT, Claude, Gemini, or Llama) is most likely to win for any new user prompt.",
            font=FONTS["body"],
            text_color=COLORS["text_primary"],
            justify="left",
            wraplength=1000
        )
        self.lbl_exp.pack(padx=15, pady=12, anchor="w")
        
        # 1. Selection Controls Frame
        self.controls_panel = ctk.CTkFrame(self, fg_color=COLORS["card"], corner_radius=SHAPES["card_radius"])
        self.controls_panel.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 15))
        
        self.lbl_target = ctk.CTkLabel(
            self.controls_panel, 
            text="Classification Target Label:", 
            font=FONTS["caption_bold"], 
            text_color=COLORS["text_secondary"]
        )
        self.lbl_target.pack(side="left", padx=(20, 10), pady=12)
        
        self.target_filter = ctk.CTkOptionMenu(
            self.controls_panel,
            values=["Winner", "Category"],
            command=self._on_target_changed,
            corner_radius=SHAPES["button_radius"],
            fg_color=COLORS["primary"],
            button_color=COLORS["primary"],
            button_hover_color=COLORS["hover"]
        )
        self.target_filter.pack(side="left", padx=5, pady=12)
        
        self.btn_train = ctk.CTkButton(
            self.controls_panel,
            text="Train Classifiers",
            font=FONTS["caption_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["hover"],
            corner_radius=SHAPES["button_radius"],
            command=self.trigger_training
        )
        self.btn_train.pack(side="left", padx=20, pady=12)
        
        # 2. Main Workspace tabview: MNB / RF / Compare Models
        self.tabs_container = ctk.CTkTabview(
            self,
            fg_color=COLORS["card"],
            segmented_button_selected_color=COLORS["primary"],
            segmented_button_selected_hover_color=COLORS["hover"]
        )
        self.tabs_container.grid(row=3, column=0, sticky="nsew", padx=10, pady=(0, 15))
        
        self.tab_nb = self.tabs_container.add("Naive Bayes Classifier")
        self.tab_rf = self.tabs_container.add("Random Forest Classifier")
        self.tab_comp = self.tabs_container.add("Compare Models")
        
        # Build individual tab layouts
        self.build_nb_tab_layout()
        self.build_rf_tab_layout()
        self.build_comp_tab_layout()
        
        # 3. Bottom Row: Sample predictions table
        self.bottom_panel = ctk.CTkFrame(self, fg_color="transparent")
        self.bottom_panel.grid(row=4, column=0, sticky="ew", padx=10)
        self.bottom_panel.grid_columnconfigure(0, weight=1)
        
        self.table_samples = TableFrame(
            master=self.bottom_panel,
            headers=["Test ID", "Prompt Snippet Context", "Actual Target", "Naive Bayes Pred", "Random Forest Pred"],
            rows_per_page=4
        )
        self.table_samples.pack(fill="both", expand=True)
        
        self.loading = LoadingOverlay(self, message="Splitting corpus and training models...")
        
    def build_nb_tab_layout(self):
        """MNB sub-tab UI."""
        self.tab_nb.grid_columnconfigure(0, weight=1)
        self.tab_nb.grid_columnconfigure(1, weight=1)
        self.tab_nb.grid_rowconfigure(1, weight=1)
        
        # KPI Row
        self.nb_kpis = ctk.CTkFrame(self.tab_nb, fg_color="transparent")
        self.nb_kpis.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        for i in range(4):
            self.nb_kpis.grid_columnconfigure(i, weight=1)
            
        self.nb_card_acc = StatCard(self.nb_kpis, "Accuracy", "0.0%")
        self.nb_card_acc.grid(row=0, column=0, padx=2, pady=2, sticky="nsew")
        
        self.nb_card_prec = StatCard(self.nb_kpis, "Precision (Wtd)", "0.0%")
        self.nb_card_prec.grid(row=0, column=1, padx=2, pady=2, sticky="nsew")
        
        self.nb_card_rec = StatCard(self.nb_kpis, "Recall (Wtd)", "0.0%")
        self.nb_card_rec.grid(row=0, column=2, padx=2, pady=2, sticky="nsew")
        
        self.nb_card_f1 = StatCard(self.nb_kpis, "F1-Score (Wtd)", "0.0%")
        self.nb_card_f1.grid(row=0, column=3, padx=2, pady=2, sticky="nsew")
        
        # Confusion matrix frame
        self.nb_chart = ChartFrame(self.tab_nb, title="Confusion Matrix Heatmap")
        self.nb_chart.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")
        
        # Per-class breakdown report
        self.nb_table_report = TableFrame(
            master=self.tab_nb,
            headers=["Class Label", "Precision", "Recall", "F1-Score", "Support Count"],
            rows_per_page=5
        )
        self.nb_table_report.grid(row=1, column=1, padx=5, pady=5, sticky="nsew")
        
    def build_rf_tab_layout(self):
        """Random Forest sub-tab UI."""
        self.tab_rf.grid_columnconfigure(0, weight=1)
        self.tab_rf.grid_rowconfigure(1, weight=3)
        self.tab_rf.grid_rowconfigure(2, weight=1)
        
        # KPI Row
        self.rf_kpis = ctk.CTkFrame(self.tab_rf, fg_color="transparent")
        self.rf_kpis.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        for i in range(4):
            self.rf_kpis.grid_columnconfigure(i, weight=1)
            
        self.rf_card_acc = StatCard(self.rf_kpis, "Accuracy", "0.0%")
        self.rf_card_acc.grid(row=0, column=0, padx=2, pady=2, sticky="nsew")
        
        self.rf_card_prec = StatCard(self.rf_kpis, "Precision (Wtd)", "0.0%")
        self.rf_card_prec.grid(row=0, column=1, padx=2, pady=2, sticky="nsew")
        
        self.rf_card_rec = StatCard(self.rf_kpis, "Recall (Wtd)", "0.0%")
        self.rf_card_rec.grid(row=0, column=2, padx=2, pady=2, sticky="nsew")
        
        self.rf_card_f1 = StatCard(self.rf_kpis, "F1-Score (Wtd)", "0.0%")
        self.rf_card_f1.grid(row=0, column=3, padx=2, pady=2, sticky="nsew")
        
        # Split layout: Left CM, Right Feature Importances
        self.rf_visuals = ctk.CTkFrame(self.tab_rf, fg_color="transparent")
        self.rf_visuals.grid(row=1, column=0, sticky="nsew")
        self.rf_visuals.grid_columnconfigure(0, weight=1)
        self.rf_visuals.grid_columnconfigure(1, weight=1)
        self.rf_visuals.grid_rowconfigure(0, weight=1)
        
        self.rf_chart_cm = ChartFrame(self.rf_visuals, title="Confusion Matrix Heatmap")
        self.rf_chart_cm.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
        self.rf_chart_feat = ChartFrame(self.rf_visuals, title="Top Feature Importances (RF weights)")
        self.rf_chart_feat.grid(row=0, column=1, padx=5, pady=5, sticky="nsew")
        
        # Per-class breakdown report
        self.rf_table_report = TableFrame(
            master=self.tab_rf,
            headers=["Class Label", "Precision", "Recall", "F1-Score", "Support Count"],
            rows_per_page=5
        )
        self.rf_table_report.grid(row=2, column=0, padx=5, pady=5, sticky="nsew")
        
    def build_comp_tab_layout(self):
        """Benchmark tab layout."""
        self.tab_comp.grid_columnconfigure(0, weight=1)
        self.tab_comp.grid_rowconfigure(0, weight=1)
        
        self.chart_compare = ChartFrame(self.tab_comp, title="Model Benchmarks Comparison")
        self.chart_compare.grid(row=0, column=0, padx=5, pady=5, sticky="nsew")
        
    def on_visible(self):
        """Preloads classification from cache."""
        target = self.target_filter.get()
        cache_key = f"classification_{target}"
        
        if cache_key in self.state.cache:
            self.load_results()
        else:
            self.trigger_training()
            
    def _on_target_changed(self, choice):
        self.trigger_training()
        
    def trigger_training(self):
        """Asynchronously runs model training on background thread."""
        self.loading.show()
        threading.Thread(target=self.run_model_train, daemon=True).start()
        
    def run_model_train(self):
        """Worker thread."""
        try:
            df_cl = self.state.df_clean
            if df_cl is None or df_cl.empty:
                self.after(0, self.loading.hide)
                return
                
            target = self.target_filter.get()
            # Custom stopwords from setting if any
            custom_stops = self.state.custom_stopwords
            
            res = train_and_evaluate_classifiers(df_cl, target_col=target, custom_stopwords=custom_stops)
            
            # Cache results
            self.state.cache[f"classification_{target}"] = res
            
            self.after(0, self.load_results)
        except Exception as e:
            logger.error(f"Error training classifiers: {e}", exc_info=True)
        finally:
            self.after(0, self.loading.hide)
            
    def load_results(self):
        """Updates components."""
        target = self.target_filter.get()
        res = self.state.cache.get(f"classification_{target}")
        
        if not res or "error" in res:
            logger.warning("Classification returned empty or error state.")
            # Clear cells
            return
            
        nb_data = res["nb"]
        rf_data = res["rf"]
        labels = res["labels"]
        samples = res["samples"]
        
        # 1. Update Naive Bayes Tab
        self.nb_card_acc.update_value(f"{nb_data['accuracy']*100:.1f}%")
        self.nb_card_prec.update_value(f"{nb_data['precision']*100:.1f}%")
        self.nb_card_rec.update_value(f"{nb_data['recall']*100:.1f}%")
        self.nb_card_f1.update_value(f"{nb_data['f1']*100:.1f}%")
        
        nb_report = nb_data.get("classification_report", {})
        nb_rows = []
        for key, val in nb_report.items():
            if key in ["accuracy", "macro avg", "weighted avg"]:
                continue
            nb_rows.append([
                key,
                f"{val['precision']*100:.1f}%",
                f"{val['recall']*100:.1f}%",
                f"{val['f1-score']*100:.1f}%",
                int(val['support'])
            ])
        self.nb_table_report.set_data(nb_rows)
        
        def plot_nb_cm(fig, ax):
            self._draw_confusion_heatmap(ax, np.array(nb_data["confusion_matrix"]), labels, "Naive Bayes")
        self.nb_chart.draw_chart(plot_nb_cm, save_filename="Classification_MNB_chart.png")
        
        # 2. Update Random Forest Tab
        self.rf_card_acc.update_value(f"{rf_data['accuracy']*100:.1f}%")
        self.rf_card_prec.update_value(f"{rf_data['precision']*100:.1f}%")
        self.rf_card_rec.update_value(f"{rf_data['recall']*100:.1f}%")
        self.rf_card_f1.update_value(f"{rf_data['f1']*100:.1f}%")
        
        rf_report = rf_data.get("classification_report", {})
        rf_rows = []
        for key, val in rf_report.items():
            if key in ["accuracy", "macro avg", "weighted avg"]:
                continue
            rf_rows.append([
                key,
                f"{val['precision']*100:.1f}%",
                f"{val['recall']*100:.1f}%",
                f"{val['f1-score']*100:.1f}%",
                int(val['support'])
            ])
        self.rf_table_report.set_data(rf_rows)
        
        def plot_rf_cm(fig, ax):
            self._draw_confusion_heatmap(ax, np.array(rf_data["confusion_matrix"]), labels, "Random Forest")
        self.rf_chart_cm.draw_chart(plot_rf_cm, save_filename="Classification_RF_chart.png")
        
        def plot_rf_feat(fig, ax):
            feats = rf_data["feature_importances"]
            words = [f["feature"] for f in feats]
            importances = [f["importance"] for f in feats]
            
            ax.barh(words[::-1], importances[::-1], color=CHART_COLOR_SEQUENCE[2])
            ax.set_xlabel("Relative Gini Importance")
            
        self.rf_chart_feat.draw_chart(plot_rf_feat, save_filename="Classification_Feat_chart.png")
        
        # 3. Update Model comparison chart
        def plot_comparison(fig, ax):
            x = np.arange(4)
            width = 0.35
            
            nb_vals = [nb_data["accuracy"], nb_data["precision"], nb_data["recall"], nb_data["f1"]]
            rf_vals = [rf_data["accuracy"], rf_data["precision"], rf_data["recall"], rf_data["f1"]]
            
            ax.bar(x - width/2, nb_vals, width, label="Naive Bayes", color=CHART_COLOR_SEQUENCE[0])
            ax.bar(x + width/2, rf_vals, width, label="Random Forest", color=CHART_COLOR_SEQUENCE[1])
            
            ax.set_xticks(x)
            ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score"])
            ax.set_ylabel("Score (0.0 to 1.0)")
            ax.set_ylim(0, 1.1)
            ax.legend()
            
        self.chart_compare.draw_chart(plot_comparison, save_filename="Classification_Comp_chart.png")
        
        # 4. Update Samples predictions table
        sample_rows = []
        for idx, row in enumerate(samples):
            sample_rows.append([
                f"Test #{idx+1}",
                row["Prompt"],
                row["Actual"],
                row["NB_Predicted"],
                row["RF_Predicted"]
            ])
        self.table_samples.set_data(sample_rows)
        
    def _draw_confusion_heatmap(self, ax, cm, labels, model_name):
        """Draws confusion matrix."""
        im = ax.imshow(cm, cmap="Purples" if self.state.theme == "dark" else "Blues", interpolation="nearest")
        
        # Add labels
        tick_marks = np.arange(len(labels))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        
        # Inside labels
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black"
                )
                
        ax.set_ylabel("Actual Label")
        ax.set_xlabel("Predicted Label")
