#!/usr/bin/env python
"""
RAVEN-MAX Setup Script
This script sets up the environment and downloads required NLTK data.
"""

import sys
import subprocess

def main():
    print("=" * 60)
    print("RAVEN-MAX Environment Setup")
    print("=" * 60)
    
    # Download NLTK data
    print("\n[1/3] Downloading NLTK data...")
    try:
        import nltk
        print("  - Downloading stopwords...")
        nltk.download('stopwords', quiet=True)
        print("  - Downloading wordnet...")
        nltk.download('wordnet', quiet=True)
        print("  - Downloading punkt tokenizer...")
        nltk.download('punkt', quiet=True)
        print("  ✓ NLTK data downloaded successfully")
    except Exception as e:
        print(f"  ✗ Error downloading NLTK data: {e}")
        return 1
    
    # Verify TensorFlow installation
    print("\n[2/3] Verifying TensorFlow installation...")
    try:
        import tensorflow as tf
        print(f"  ✓ TensorFlow version: {tf.__version__}")
        
        # Check GPU availability
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  ✓ Found {len(gpus)} GPU(s):")
            for i, gpu in enumerate(gpus):
                print(f"    [{i}] {gpu}")
        else:
            print("  ⚠ No GPU detected - will run on CPU")
    except Exception as e:
        print(f"  ✗ Error verifying TensorFlow: {e}")
        return 1
    
    # Verify other dependencies
    print("\n[3/3] Verifying other dependencies...")
    dependencies = [
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'scikit-learn'),
        ('sentence_transformers', 'sentence-transformers'),
    ]
    
    all_ok = True
    for module, name in dependencies:
        try:
            __import__(module)
            print(f"  ✓ {name} installed")
        except ImportError:
            print(f"  ✗ {name} not found")
            all_ok = False
    
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ Setup completed successfully!")
        print("\nYou can now run the model with:")
        print("  python run.py -p")
    else:
        print("✗ Some dependencies are missing.")
        print("\nPlease install missing packages:")
        print("  conda env create -f environment.yml")
        print("  or")
        print("  pip install -r requirements.txt")
        return 1
    print("=" * 60)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
