"""Operator-run semantic model provisioning.

This script is intentionally never called by the API or test suite.  Run it
from the repository root when the optional semantic dependency is installed.
"""

from __future__ import annotations

import os

from sentence_transformers import SentenceTransformer


def main() -> int:
    model_name = os.environ.get(
        "SEMANTIC_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    print(f"Downloading semantic model weights into the Hugging Face cache: {model_name}")
    SentenceTransformer(model_name)
    print("Semantic model provisioning complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
