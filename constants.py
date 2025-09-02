from pathlib import Path

# Hugging Face dataset name
DATASET = "tweets_100k.csv"

# Directory to save trained models
MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
