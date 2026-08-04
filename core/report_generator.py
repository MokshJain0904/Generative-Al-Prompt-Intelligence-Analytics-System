"""
Report Generator Module for GenAI Prompt Intelligence & Analytics System.
Generates TXT, CSV, and full multi-page PDF reports (via ReportLab).
"""
import os
import csv
import datetime
import zipfile
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.colors import HexColor

# Setup export paths
EXPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)

def generate_txt_summary(state, selected_modules, filepath=None):
    """
    Generates a plain-text summary of the analysis findings.
    """
    if filepath is None:
        filepath = os.path.join(EXPORT_DIR, "summary_report.txt")
        
    lines = []
    lines.append("=" * 60)
    lines.append("GENERATIVE AI PROMPT INTELLIGENCE & ANALYTICS REPORT")
    lines.append(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 60)
    lines.append("")
    
    # Dataset Stats
    if state.df_records is not None:
        total = len(state.df_records)
        comps = len(state.df_records[state.df_records["Type"] == "comparison"])
        revs = len(state.df_records[state.df_records["Type"] == "review"])
        lines.append(f"DATASET METRICS:")
        lines.append(f" - Total Block Records: {total}")
        lines.append(f" - Prompt Comparisons: {comps}")
        lines.append(f" - User Sentiment Reviews: {revs}")
        lines.append("")
        
    from core.insight_generator import (
        generate_battle_insights, 
        generate_sentiment_insights, 
        generate_topic_insights, 
        generate_association_insights
    )
    
    # Selected Modules Detailed Writing
    if "Dashboard" in selected_modules:
        lines.append("--- DASHBOARD SUMMARY ---")
        lines.append("Analysis pipeline pre-computation cache details are active.")
        lines.append("")
        
    if "Model Battle" in selected_modules and "battle" in state.cache:
        lines.append("--- MODEL BATTLE ANALYTICS ---")
        battle_res = state.cache["battle"]
        insight = generate_battle_insights(battle_res)
        lines.append(insight.replace("**", "").replace("*", ""))
        lines.append("\nWin Frequencies:")
        for k, v in battle_res["win_counts"].items():
            lines.append(f"  {k}: {v} wins")
        lines.append("")
        
    if "Sentiment" in selected_modules and "sentiment" in state.cache:
        lines.append("--- SENTIMENT ANALYSIS ---")
        sentiment_res = state.cache["sentiment"]
        insight = generate_sentiment_insights(sentiment_res)
        lines.append(insight.replace("**", "").replace("*", ""))
        lines.append("")
        
    if "Topics" in selected_modules and "lda" in state.cache:
        lines.append("--- TOPIC INTELLIGENCE (LDA) ---")
        lda_res = state.cache["lda"]
        insight = generate_topic_insights(lda_res)
        lines.append(insight.replace("**", "").replace("*", ""))
        lines.append("")
        
    if "Association" in selected_modules and "association" in state.cache:
        lines.append("--- WORD ASSOCIATION RULES ---")
        assoc_res = state.cache["association"]
        insight = generate_association_insights(assoc_res)
        lines.append(insight.replace("**", "").replace("*", ""))
        lines.append("")
        
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        
    return filepath

def export_csv_data(state, filepath=None):
    """
    Exports key tabular results to a zip file containing CSVs.
    """
    if filepath is None:
        filepath = os.path.join(EXPORT_DIR, "analytics_tables_export.zip")
        
    temp_files = []
    
    # 1. Dataset table
    if state.df_records is not None:
        csv_p = os.path.join(EXPORT_DIR, "raw_dataset.csv")
        state.df_records.to_csv(csv_p, index=False)
        temp_files.append(("raw_dataset.csv", csv_p))
        
    # 2. Keywords table
    if "keywords" in state.cache:
        _, _, df_k = state.cache["keywords"]
        csv_p = os.path.join(EXPORT_DIR, "keyword_frequencies.csv")
        df_k.to_csv(csv_p, index=False)
        temp_files.append(("keyword_frequencies.csv", csv_p))
        
    # 3. LDA topics
    if "lda" in state.cache:
        df_dt = state.cache["lda"]["doc_topic_df"]
        csv_p = os.path.join(EXPORT_DIR, "dominant_topics.csv")
        df_dt.to_csv(csv_p, index=False)
        temp_files.append(("dominant_topics.csv", csv_p))
        
    # 4. Clustering results
    if "clustering" in state.cache:
        labels = state.cache["clustering"]["labels"]
        csv_p = os.path.join(EXPORT_DIR, "clustering_assignments.csv")
        # Save indices alongside cluster labels
        pd.DataFrame({"Doc_ID": range(len(labels)), "Cluster": labels}).to_csv(csv_p, index=False)
        temp_files.append(("clustering_assignments.csv", csv_p))
        
    # 5. Association Rules
    if "association" in state.cache:
        df_r = state.cache["association"]["rules"]
        csv_p = os.path.join(EXPORT_DIR, "association_rules.csv")
        df_r.to_csv(csv_p, index=False)
        temp_files.append(("association_rules.csv", csv_p))
        
    # Zip them up
    with zipfile.ZipFile(filepath, "w") as zipf:
        for arcname, fullpath in temp_files:
            zipf.write(fullpath, arcname)
            # Remove temp files
            try:
                os.remove(fullpath)
            except Exception:
                pass
                
    return filepath

def generate_pdf_report(state, selected_modules, chart_images_dict=None, filepath=None):
    """
    Creates a publication-quality multi-page PDF report.
    
    Args:
        state: AppState singleton.
        selected_modules (list): List of sections to include.
        chart_images_dict (dict): Map of module names to PNG filepaths of pre-saved charts.
        filepath (str, optional): Target PDF output filepath.
    """
    if filepath is None:
        filepath = os.path.join(EXPORT_DIR, "GenAI_Analytics_Report.pdf")
        
    doc = SimpleDocTemplate(
        filepath,
        pagesize=letter,
        rightMargin=54, leftMargin=54,
        topMargin=54, bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Custom Theme styles (matching accent colors #6C5CE7)
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=HexColor("#6C5CE7"),
        spaceAfter=15,
        alignment=1 # Centered
    )
    
    subtitle_style = ParagraphStyle(
        "CoverSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=13,
        leading=16,
        textColor=HexColor("#5B4FE0"),
        spaceAfter=30,
        alignment=1
    )
    
    h1_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=HexColor("#1E1F26"),
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=HexColor("#33353F"),
        spaceAfter=10
    )
    
    meta_style = ParagraphStyle(
        "MetadataText",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=12,
        textColor=HexColor("#6B7280"),
        alignment=1
    )
    
    story = []
    
    # ------------------ COVER PAGE ------------------
    story.append(Spacer(1, 100))
    story.append(Paragraph("Generative AI Prompt Intelligence<br/>& Analytics System", title_style))
    story.append(Paragraph("B.Tech Data Mining & Business Intelligence Microproject", subtitle_style))
    
    # Decorative Accent Line
    line_data = [[""]]
    line_table = Table(line_data, colWidths=[500], rowHeights=[4])
    line_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), HexColor("#6C5CE7")),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(line_table)
    story.append(Spacer(1, 40))
    
    # Dataset Stats table on cover
    if state.df_records is not None:
        total = len(state.df_records)
        comps = len(state.df_records[state.df_records["Type"] == "comparison"])
        revs = len(state.df_records[state.df_records["Type"] == "review"])
        
        stat_data = [
            [Paragraph("<b>Metric</b>", body_style), Paragraph("<b>Value</b>", body_style)],
            [Paragraph("Total Dataset Blocks", body_style), Paragraph(str(total), body_style)],
            [Paragraph("Model Battles (Comparisons)", body_style), Paragraph(str(comps), body_style)],
            [Paragraph("Sentiment Reviews", body_style), Paragraph(str(revs), body_style)],
        ]
        stat_table = Table(stat_data, colWidths=[200, 100], hAlign='CENTER')
        stat_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), HexColor("#E5E7EB")),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('GRID', (0,0), (-1,-1), 0.5, HexColor("#D1D5DB")),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('TOPPADDING', (0,0), (-1,-1), 6),
        ]))
        story.append(stat_table)
        
    story.append(Spacer(1, 100))
    story.append(Paragraph(f"Report Generated: {datetime.date.today().strftime('%B %d, %Y')}<br/>Offline Analytics Core Engine v1.0", meta_style))
    story.append(PageBreak())
    
    # ------------------ DETAILED SECTIONS ------------------
    from core.insight_generator import (
        generate_battle_insights, 
        generate_sentiment_insights, 
        generate_topic_insights, 
        generate_association_insights
    )
    
    for mod in selected_modules:
        if mod == "Model Battle" and "battle" in state.cache:
            story.append(Paragraph("1. Model Battle (Winner Analytics)", h1_style))
            battle_res = state.cache["battle"]
            insight = generate_battle_insights(battle_res)
            story.append(Paragraph(insight, body_style))
            
            # Embed image if available
            if chart_images_dict and chart_images_dict.get("Model Battle"):
                img_path = chart_images_dict["Model Battle"]
                if os.path.exists(img_path):
                    story.append(Spacer(1, 10))
                    story.append(Image(img_path, width=4.5*inch, height=3*inch, hAlign='CENTER'))
                    story.append(Spacer(1, 10))
                    
            # Insert Win Summary table
            win_data = [[Paragraph("<b>Model Name</b>", body_style), Paragraph("<b>Win Count</b>", body_style)]]
            for k, v in battle_res["win_counts"].items():
                win_data.append([Paragraph(k, body_style), Paragraph(str(v), body_style)])
            win_table = Table(win_data, colWidths=[150, 100], hAlign='LEFT')
            win_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), HexColor("#F3F4F6")),
                ('GRID', (0,0), (-1,-1), 0.5, HexColor("#E5E7EB")),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ('TOPPADDING', (0,0), (-1,-1), 4),
            ]))
            story.append(Paragraph("<b>Wins Summary:</b>", body_style))
            story.append(win_table)
            story.append(PageBreak())
            
        elif mod == "Sentiment" and "sentiment" in state.cache:
            story.append(Paragraph("2. Sentiment Analysis (Review Analytics)", h1_style))
            sentiment_res = state.cache["sentiment"]
            insight = generate_sentiment_insights(sentiment_res)
            story.append(Paragraph(insight, body_style))
            
            if chart_images_dict and chart_images_dict.get("Sentiment"):
                img_path = chart_images_dict["Sentiment"]
                if os.path.exists(img_path):
                    story.append(Spacer(1, 10))
                    story.append(Image(img_path, width=4.5*inch, height=3*inch, hAlign='CENTER'))
                    story.append(Spacer(1, 10))
                    
            # Sentiment scores table
            sent_data = [
                [Paragraph("<b>Sentiment Category</b>", body_style), Paragraph("<b>Percentage</b>", body_style)],
                [Paragraph("Positive Reviews", body_style), Paragraph(f"{sentiment_res['pos_pct']}%", body_style)],
                [Paragraph("Neutral Reviews", body_style), Paragraph(f"{sentiment_res['neu_pct']}%", body_style)],
                [Paragraph("Negative Reviews", body_style), Paragraph(f"{sentiment_res['neg_pct']}%", body_style)],
            ]
            sent_table = Table(sent_data, colWidths=[150, 100], hAlign='LEFT')
            sent_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), HexColor("#F3F4F6")),
                ('GRID', (0,0), (-1,-1), 0.5, HexColor("#E5E7EB")),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ('TOPPADDING', (0,0), (-1,-1), 4),
            ]))
            story.append(Paragraph("<b>Sentiment Distribution:</b>", body_style))
            story.append(sent_table)
            story.append(PageBreak())
            
        elif mod == "Topics" and "lda" in state.cache:
            story.append(Paragraph("3. Topic Intelligence (LDA)", h1_style))
            lda_res = state.cache["lda"]
            insight = generate_topic_insights(lda_res)
            story.append(Paragraph(insight, body_style))
            
            if chart_images_dict and chart_images_dict.get("Topics"):
                img_path = chart_images_dict["Topics"]
                if os.path.exists(img_path):
                    story.append(Spacer(1, 10))
                    story.append(Image(img_path, width=4.5*inch, height=3*inch, hAlign='CENTER'))
                    story.append(Spacer(1, 10))
                    
            # Topics keywords list
            topic_data = [[Paragraph("<b>Topic</b>", body_style), Paragraph("<b>Top Keywords (Normalized Weights)</b>", body_style)]]
            for t in lda_res["topics"]:
                kw_str = ", ".join([f"{w[0]} ({round(w[1], 2)})" for w in t["keywords"][:4]])
                topic_data.append([
                    Paragraph(f"Topic #{t['topic_id'] + 1}", body_style),
                    Paragraph(kw_str, body_style)
                ])
            topic_table = Table(topic_data, colWidths=[80, 380], hAlign='LEFT')
            topic_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), HexColor("#F3F4F6")),
                ('GRID', (0,0), (-1,-1), 0.5, HexColor("#E5E7EB")),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ('TOPPADDING', (0,0), (-1,-1), 4),
            ]))
            story.append(Paragraph("<b>Discovered Topics:</b>", body_style))
            story.append(topic_table)
            story.append(PageBreak())
            
        elif mod == "Association" and "association" in state.cache:
            story.append(Paragraph("4. Word Association Rules", h1_style))
            assoc_res = state.cache["association"]
            insight = generate_association_insights(assoc_res)
            story.append(Paragraph(insight, body_style))
            
            if chart_images_dict and chart_images_dict.get("Association"):
                img_path = chart_images_dict["Association"]
                if os.path.exists(img_path):
                    story.append(Spacer(1, 10))
                    story.append(Image(img_path, width=4.5*inch, height=3*inch, hAlign='CENTER'))
                    story.append(Spacer(1, 10))
                    
            # Rules Table
            rules_df = assoc_res["rules"]
            rules_data = [[
                Paragraph("<b>Antecedent</b>", body_style), 
                Paragraph("<b>Consequent</b>", body_style), 
                Paragraph("<b>Conf</b>", body_style), 
                Paragraph("<b>Lift</b>", body_style)
            ]]
            # Add top 5 rules
            for idx, r in rules_df.head(5).iterrows():
                rules_data.append([
                    Paragraph(r["antecedents"], body_style),
                    Paragraph(r["consequents"], body_style),
                    Paragraph(str(r["confidence"]), body_style),
                    Paragraph(str(r["lift"]), body_style),
                ])
            rules_table = Table(rules_data, colWidths=[150, 150, 80, 80], hAlign='LEFT')
            rules_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), HexColor("#F3F4F6")),
                ('GRID', (0,0), (-1,-1), 0.5, HexColor("#E5E7EB")),
                ('BOTTOMPADDING', (0,0), (-1,-1), 4),
                ('TOPPADDING', (0,0), (-1,-1), 4),
            ]))
            story.append(Paragraph("<b>Top Discovered Association Rules:</b>", body_style))
            story.append(rules_table)
            story.append(PageBreak())
            
    # ------------------ CONCLUSION PAGE ------------------
    story.append(Paragraph("Conclusion & Key Business Takeaways", h1_style))
    takeaways = (
        "1. **Language Models Comparison**: Head-to-head battle win rates highlight which LLM has "
        "stronger conversational alignment in various prompt domains (e.g. Coding vs Creative prompts).\n\n"
        "2. **User Preferences**: Review sentiments identify clear user friction points. Negative reviews "
        "generally focus on formatting issues, whereas positive ones reflect appreciation of well-documented code.\n\n"
        "3. **Topic Clustering**: LDA topics and KMeans clustering indicate that code generation and technical "
        "explanations represent the largest share of transactional interaction, confirming highly utility-driven usage."
    )
    for t in takeaways.split("\n\n"):
        story.append(Paragraph(t.replace("**", ""), body_style))
        story.append(Spacer(1, 5))
        
    story.append(Spacer(1, 50))
    story.append(Paragraph("<b>Verified By:</b> B.Tech Microproject Analytical Engine", body_style))
    story.append(Paragraph("Generative AI Prompt Intelligence & Analytics System (Offline Suite)", meta_style))
    
    doc.build(story)
    return filepath
