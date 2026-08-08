"""
Programmatic Icon Generator for GenAI Prompt Intelligence & Analytics System.
Generates flat-line PNG icons using Pillow so that the application has standard UI assets offline.
"""
import os
from PIL import Image, ImageDraw

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
ICONS_DIR = os.path.join(ASSETS_DIR, "icons")

def ensure_icons_exist():
    """Generates all application icons if they are not already present."""
    os.makedirs(ICONS_DIR, exist_ok=True)
    
    # List of icons to generate
    icon_specs = {
        "dashboard": draw_dashboard,
        "dataset": draw_dataset,
        "preprocessing": draw_preprocessing,
        "keyword": draw_keyword,
        "ngram": draw_ngram,
        "topic": draw_topic,
        "clustering": draw_clustering,
        "classification": draw_classification,
        "similarity": draw_similarity,
        "association": draw_association,
        "sentiment": draw_sentiment,
        "battle": draw_battle,
        "visualization": draw_visualization,
        "reports": draw_reports,
        "board": draw_board,
        "settings": draw_settings,
        "about": draw_about,
        "hamburger": draw_hamburger,
        "logo": draw_logo # Also generate a main logo
    }
    
    for name, draw_func in icon_specs.items():
        if name == "logo":
            filepath = os.path.join(ASSETS_DIR, "logo.png")
            size = (64, 64)
        else:
            filepath = os.path.join(ICONS_DIR, f"{name}.png")
            size = (24, 24)
            
        if not os.path.exists(filepath):
            img = Image.new("RGBA", size, (255, 255, 255, 0))
            draw = ImageDraw.Draw(img)
            draw_func(draw, size)
            img.save(filepath, "PNG")

def draw_dashboard(draw, size):
    # Grid of squares
    draw.rectangle([2, 2, 10, 10], outline="#9298A9", width=2)
    draw.rectangle([13, 2, 21, 10], outline="#9298A9", width=2)
    draw.rectangle([2, 13, 10, 21], outline="#9298A9", width=2)
    draw.rectangle([13, 13, 21, 21], fill="#6C5CE7")

def draw_dataset(draw, size):
    # Cylinders (DB Stack)
    draw.ellipse([4, 2, 20, 7], outline="#9298A9", width=2)
    draw.line([4, 5, 4, 11], fill="#9298A9", width=2)
    draw.line([20, 5, 20, 11], fill="#9298A9", width=2)
    draw.ellipse([4, 8, 20, 13], outline="#9298A9", width=2)
    
    draw.line([4, 11, 4, 18], fill="#9298A9", width=2)
    draw.line([20, 11, 20, 18], fill="#9298A9", width=2)
    draw.ellipse([4, 15, 20, 20], fill="#6C5CE7")

def draw_preprocessing(draw, size):
    # Funnel or Wrench
    draw.line([3, 3, 21, 3], fill="#9298A9", width=2)
    draw.line([3, 3, 9, 12], fill="#9298A9", width=2)
    draw.line([21, 3, 15, 12], fill="#9298A9", width=2)
    draw.rectangle([9, 12, 15, 21], outline="#6C5CE7", width=2)

def draw_keyword(draw, size):
    # Price tag shape
    draw.polygon([(12, 2), (20, 10), (20, 20), (10, 20), (2, 12)], outline="#9298A9", width=2)
    draw.ellipse([10, 8, 14, 12], fill="#6C5CE7")

def draw_ngram(draw, size):
    # Connected tokens
    draw.ellipse([2, 10, 8, 16], fill="#9298A9")
    draw.ellipse([14, 10, 20, 16], fill="#6C5CE7")
    draw.line([8, 13, 14, 13], fill="#9298A9", width=2)

def draw_topic(draw, size):
    # Book or overlapping topics
    draw.rectangle([4, 4, 20, 20], outline="#9298A9", width=2)
    draw.line([7, 8, 17, 8], fill="#9298A9", width=2)
    draw.line([7, 12, 17, 12], fill="#6C5CE7", width=2)
    draw.line([7, 16, 13, 16], fill="#9298A9", width=2)

def draw_clustering(draw, size):
    # Scattered nodes
    draw.ellipse([3, 4, 7, 8], fill="#9298A9")
    draw.ellipse([16, 5, 20, 9], fill="#9298A9")
    draw.ellipse([10, 15, 14, 19], fill="#6C5CE7")
    draw.ellipse([6, 11, 10, 15], fill="#00C2A8")

def draw_classification(draw, size):
    # Target concentric circles
    draw.ellipse([2, 2, 22, 22], outline="#9298A9", width=2)
    draw.ellipse([7, 7, 17, 17], outline="#00C2A8", width=2)
    draw.ellipse([11, 11, 13, 13], fill="#FF6B6B")

def draw_similarity(draw, size):
    # Two overlapping ellipses (Venn)
    draw.ellipse([3, 6, 15, 18], outline="#9298A9", width=2)
    draw.ellipse([9, 6, 21, 18], outline="#6C5CE7", width=2)

def draw_association(draw, size):
    # Overlapping link circles
    draw.ellipse([4, 8, 14, 16], outline="#9298A9", width=2)
    draw.ellipse([10, 8, 20, 16], outline="#6C5CE7", width=2)

def draw_sentiment(draw, size):
    # Smiley face
    draw.ellipse([3, 3, 21, 21], outline="#9298A9", width=2)
    draw.ellipse([7, 8, 9, 10], fill="#9298A9")
    draw.ellipse([15, 8, 17, 10], fill="#9298A9")
    draw.arc([7, 11, 17, 17], 0, 180, fill="#6C5CE7", width=2)

def draw_battle(draw, size):
    # Swords crossing
    draw.line([3, 21, 21, 3], fill="#9298A9", width=2)
    draw.line([21, 21, 3, 3], fill="#6C5CE7", width=2)
    # Hilt guards
    draw.line([6, 15, 9, 18], fill="#9298A9", width=2)
    draw.line([18, 15, 15, 18], fill="#6C5CE7", width=2)

def draw_visualization(draw, size):
    # Bar chart thumbnail
    draw.rectangle([4, 14, 8, 20], fill="#9298A9")
    draw.rectangle([10, 8, 14, 20], fill="#6C5CE7")
    draw.rectangle([16, 11, 20, 20], fill="#00C2A8")

def draw_reports(draw, size):
    # Clipboard or list page
    draw.rectangle([5, 3, 19, 21], outline="#9298A9", width=2)
    draw.line([8, 8, 16, 8], fill="#9298A9", width=2)
    draw.line([8, 12, 16, 12], fill="#6C5CE7", width=2)
    draw.line([8, 16, 14, 16], fill="#9298A9", width=2)

def draw_settings(draw, size):
    # Gear outline
    draw.ellipse([6, 6, 18, 18], outline="#9298A9", width=3)
    draw.ellipse([10, 10, 14, 14], fill="#6C5CE7")
    # teeth
    teeth = [(12, 3), (12, 21), (3, 12), (21, 12), (6, 6), (18, 18), (6, 18), (18, 6)]
    for pt in teeth:
        draw.line([12, 12, pt[0], pt[1]], fill="#9298A9", width=2)
    draw.ellipse([8, 8, 16, 16], fill=(0,0,0,0), outline="#9298A9", width=2)

def draw_about(draw, size):
    # Info circle
    draw.ellipse([3, 3, 21, 21], outline="#9298A9", width=2)
    draw.line([12, 7, 12, 9], fill="#6C5CE7", width=2)
    draw.line([12, 11, 12, 17], fill="#9298A9", width=2)

def draw_hamburger(draw, size):
    # 3 lines
    draw.line([4, 6, 20, 6], fill="#9298A9", width=2)
    draw.line([4, 12, 20, 12], fill="#9298A9", width=2)
    draw.line([4, 18, 20, 18], fill="#9298A9", width=2)

def draw_logo(draw, size):
    # App Logo (Large)
    draw.ellipse([8, 8, 56, 56], fill="#6C5CE7")
    draw.ellipse([18, 18, 46, 46], fill="#1E1F26")
    draw.ellipse([26, 26, 38, 38], fill="#00C2A8")

def draw_board(draw, size):
    # Kanban / Navigation board icon
    draw.rectangle([3, 3, 21, 21], outline="#9298A9", width=2)
    draw.line([9, 3, 9, 21], fill="#9298A9", width=2)
    draw.line([15, 3, 15, 21], fill="#9298A9", width=2)
    draw.rectangle([4, 5, 8, 9], fill="#6C5CE7")
    draw.rectangle([10, 5, 14, 14], fill="#00C2A8")
    draw.rectangle([16, 5, 20, 11], fill="#9298A9")
