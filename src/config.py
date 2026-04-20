import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    # LLM Settings
    DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "gemini/gemini-1.5-pro")
    JUDGE_LLM_MODEL = os.getenv("JUDGE_LLM_MODEL", "gemini/gemini-1.5-pro")
    
    # Paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / os.getenv("DATA_DIR", "data")
    OUTPUT_DIR = BASE_DIR / os.getenv("OUTPUT_DIR", "output")
    
    # Dataset
    NUM_QUERIES = 1000 # Configurable limit for testing
    
    @classmethod
    def setup_dirs(cls):
        """Create necessary directories if they don't exist."""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Initialize directories on import
Config.setup_dirs()
