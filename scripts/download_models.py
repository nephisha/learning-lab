#!/usr/bin/env python3
"""
Helper script to download recommended embedding models
"""

import subprocess
import sys
from config import EMBEDDING_MODEL_INFO


def download_model(model_name):
    """Download a model using ollama"""
    print(f"📥 Downloading {model_name}...")
    try:
        result = subprocess.run(
            ["ollama", "pull", model_name], capture_output=True, text=True, check=True
        )
        print(f"✅ Successfully downloaded {model_name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to download {model_name}: {e}")
        return False
    except FileNotFoundError:
        print("❌ Ollama not found. Please install Ollama first.")
        return False


def main():
    print("🚀 RAG Learning Playground - Model Downloader")
    print("=" * 50)

    # Get recommended models
    recommended_models = [
        model
        for model, info in EMBEDDING_MODEL_INFO.items()
        if info.get("recommended", False)
    ]

    print(f"📋 Recommended models to download: {', '.join(recommended_models)}")
    print()

    # Ask user for confirmation
    response = input("Download all recommended models? (y/N): ").strip().lower()
    if response not in ["y", "yes"]:
        print("❌ Download cancelled")
        return

    # Download each model
    success_count = 0
    for model in recommended_models:
        if download_model(model):
            success_count += 1
        print()

    print("=" * 50)
    print(
        f"✅ Downloaded {success_count}/{len(recommended_models)} models successfully"
    )

    if success_count == len(recommended_models):
        print("🎉 All recommended models are ready!")
        print("You can now run: uv run streamlit run app.py")
    else:
        print("⚠️  Some models failed to download. Check the errors above.")


if __name__ == "__main__":
    main()
