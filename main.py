"""
Main entry point for the Generative AI Prompt Intelligence & Analytics System.
"""
import os
import sys

# Safeguard to disable NLTK import security hook on systems with restrictive CWD rules
os.environ["NLTK_DISABLE_IMPORT_SECURITY"] = "1"

from utils.logger import get_logger
from utils.icon_generator import ensure_icons_exist
from gui.app import GenAIApp

logger = get_logger()

def main():
    logger.info("------------------------------------------------------------------")
    logger.info("Initializing Generative AI Prompt Intelligence & Analytics System...")
    logger.info("------------------------------------------------------------------")
    
    # 1. Programmatically generate visual UI assets if missing
    try:
        ensure_icons_exist()
        logger.info("Visual assets directory checked and validated.")
    except Exception as e:
        logger.error(f"Failed to generate icons: {e}")
        
    # 2. Launch Main CustomTkinter Event loop
    try:
        app = GenAIApp()
        app.mainloop()
    except Exception as e:
        logger.critical(f"System encountered a critical runtime failure: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
