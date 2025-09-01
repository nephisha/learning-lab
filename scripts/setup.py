#!/usr/bin/env python3
"""
Setup script for RAG Learning Playground using uv
"""

import subprocess
import sys
import shutil


def run_command(command):
    """Run a shell command and return success status"""
    try:
        result = subprocess.run(
            command, shell=True, check=True, capture_output=True, text=True
        )
        print(f"✅ {command}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {command}")
        print(f"Error: {e.stderr}")
        return False


def check_uv_installed():
    """Check if uv is installed"""
    return shutil.which("uv") is not None


def install_uv():
    """Install uv package manager"""
    print("📦 Installing uv package manager...")

    # Try different installation methods
    install_commands = [
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "pip install uv",
        "pipx install uv",
    ]

    for cmd in install_commands:
        print(f"Trying: {cmd}")
        if run_command(cmd):
            return True

    return False


def main():
    print("🧠 RAG Learning Playground Setup")
    print("=" * 40)

    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        sys.exit(1)

    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")

    # Check if uv is installed
    if not check_uv_installed():
        print("\n⚠️  uv not found. Installing uv...")
        if not install_uv():
            print("❌ Failed to install uv. Please install manually:")
            print("   curl -LsSf https://astral.sh/uv/install.sh | sh")
            print(
                "   or visit: https://docs.astral.sh/uv/getting-started/installation/"
            )
            sys.exit(1)

        # Reload PATH to find uv
        print("Please restart your terminal or run: source ~/.bashrc (or ~/.zshrc)")
        print("Then run this setup script again.")
        sys.exit(0)

    print("✅ uv package manager found")

    # Create virtual environment and install dependencies
    print("\n📦 Setting up virtual environment and installing dependencies...")
    commands = [
        "uv venv",
        "uv pip install -r requirements.txt",
    ]

    for cmd in commands:
        if not run_command(cmd):
            print(f"Failed to run: {cmd}")
            sys.exit(1)

    # Check if Ollama is installed
    print("\n🤖 Checking Ollama installation...")
    ollama_installed = run_command("ollama --version")

    if not ollama_installed:
        print("\n⚠️  Ollama not found. To use local LLMs, install Ollama:")
        print("   macOS: brew install ollama")
        print("   Linux: curl -fsSL https://ollama.ai/install.sh | sh")
        print("   Windows: Download from https://ollama.ai")
        print("\n   Then run: ollama pull llama2")
    else:
        print("✅ Ollama is installed")

        # Check for available models
        try:
            result = subprocess.run(
                "ollama list", shell=True, capture_output=True, text=True
            )
            if result.returncode == 0 and result.stdout.strip():
                print("✅ Ollama models found")
            else:
                print("⚠️  No Ollama models found. Run: ollama pull llama2")
        except subprocess.SubprocessError:
            print("⚠️  Could not check Ollama models")

    print("\n🚀 Setup complete!")
    print("\nTo activate the virtual environment and start the application:")
    print("   source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate")
    print("   streamlit run app.py")
    print("\nOr run directly with uv:")
    print("   uv run streamlit run app.py")
    print(
        "\nThen open your browser to the displayed URL (usually http://localhost:8501)"
    )


if __name__ == "__main__":
    main()
