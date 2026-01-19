"""
Setup script to verify the environment and dependencies.
"""

import sys
import subprocess
from pathlib import Path

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')


def check_python_version():
    """Check if Python version is 3.10 or higher."""
    if sys.version_info < (3, 10):
        print("❌ Python 3.10 or higher is required")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version.split()[0]}")
    return True


def check_ollama():
    """Check if Ollama is accessible."""
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print("✅ Ollama is installed and running")
            return True
        else:
            print("❌ Ollama is installed but not running")
            print("   Start Ollama and try again")
            return False
    except FileNotFoundError:
        print("❌ Ollama is not installed")
        print("   Download from: https://ollama.ai")
        return False
    except Exception as e:
        print(f"❌ Error checking Ollama: {e}")
        return False


def check_ollama_models():
    """Check if required Ollama models are downloaded."""
    required_models = ['mistral:7b-instruct', 'nomic-embed-text']
    missing_models = []

    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            output = result.stdout.lower()

            for model in required_models:
                model_name = model.split(':')[0]
                if model_name not in output:
                    missing_models.append(model)
                    print(f"❌ Model '{model}' not found")
                else:
                    print(f"✅ Model '{model}' is available")

            if missing_models:
                print("\nTo download missing models, run:")
                for model in missing_models:
                    print(f"  ollama pull {model}")
                return False

            return True
        else:
            print("❌ Could not check Ollama models")
            return False

    except Exception as e:
        print(f"❌ Error checking models: {e}")
        return False


def check_directories():
    """Check if required directories exist."""
    directories = ['data/uploads', 'data/chroma_db']
    all_exist = True

    for directory in directories:
        path = Path(directory)
        if path.exists():
            print(f"✅ Directory '{directory}' exists")
        else:
            print(f"⚠️  Directory '{directory}' does not exist - will be created on first run")

    return all_exist


def check_env_file():
    """Check if .env file exists."""
    env_path = Path('.env')
    env_example_path = Path('.env.example')

    if env_path.exists():
        print("✅ .env file exists")
        return True
    elif env_example_path.exists():
        print("⚠️  .env file not found")
        print("   Copy .env.example to .env:")
        print("   cp .env.example .env")
        return False
    else:
        print("⚠️  Neither .env nor .env.example found")
        return False


def main():
    """Run all checks."""
    print("=" * 60)
    print("RAG Research Assistant - Setup Verification")
    print("=" * 60)
    print()

    checks = [
        ("Python Version", check_python_version()),
        ("Ollama Installation", check_ollama()),
        ("Ollama Models", check_ollama_models()),
        ("Directories", check_directories()),
        ("Environment File", check_env_file()),
    ]

    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)

    all_passed = all(result for _, result in checks)

    if all_passed:
        print("✅ All checks passed! You're ready to run the application.")
        print("\nTo start the application, run:")
        print("  streamlit run ui/streamlit_app.py")
    else:
        print("⚠️  Some checks failed. Please fix the issues above.")
        print("\nFor installation instructions, see README.md")

    print()


if __name__ == "__main__":
    main()
