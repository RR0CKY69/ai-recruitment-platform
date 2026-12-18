
import sys
from pathlib import Path

# Add the project's src directory to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIRECTORY = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIRECTORY))

# Import the existing FastAPI application. ``__all__`` marks it as an
# intentional re-export so linters (F401) never remove the only top-level
# ``app`` binding Vercel's Python runtime looks for.
from ml_project.api.main import app

__all__ = ["app"]
