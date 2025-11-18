"""
Installation Test Script
Verifies that all dependencies are installed correctly
"""

import sys
import importlib

def test_import(module_name, package_name=None):
    """Test if a module can be imported"""
    try:
        importlib.import_module(module_name)
        print(f"✓ {package_name or module_name}")
        return True
    except ImportError as e:
        print(f"✗ {package_name or module_name}: {e}")
        return False

def main():
    print("=" * 60)
    print("Testing Installation - Audio Threat Detection System")
    print("=" * 60)
    print()
    
    # Core dependencies
    print("Core Dependencies:")
    print("-" * 60)
    
    modules = [
        ("numpy", "NumPy"),
        ("tensorflow", "TensorFlow"),
        ("keras", "Keras"),
        ("torch", "PyTorch"),
        ("librosa", "Librosa"),
        ("soundfile", "SoundFile"),
        ("scipy", "SciPy"),
        ("sklearn", "Scikit-learn"),
        ("yaml", "PyYAML"),
        ("pandas", "Pandas"),
        ("matplotlib", "Matplotlib"),
        ("tqdm", "tqdm"),
    ]
    
    results = []
    for module, name in modules:
        results.append(test_import(module, name))
    
    print()
    print("Audio Processing:")
    print("-" * 60)
    
    audio_modules = [
        ("audiomentations", "Audiomentations"),
        ("speech_recognition", "SpeechRecognition"),
        ("vosk", "Vosk"),
    ]
    
    for module, name in audio_modules:
        results.append(test_import(module, name))
    
    print()
    print("API and Utilities:")
    print("-" * 60)
    
    util_modules = [
        ("requests", "Requests"),
        ("flask", "Flask"),
        ("dotenv", "python-dotenv"),
    ]
    
    for module, name in util_modules:
        results.append(test_import(module, name))
    
    print()
    print("=" * 60)
    
    # Summary
    total = len(results)
    passed = sum(results)
    failed = total - passed
    
    print(f"Results: {passed}/{total} packages installed successfully")
    
    if failed > 0:
        print(f"⚠ {failed} package(s) failed to import")
        print("\nTo install missing packages, run:")
        print("  pip install -r requirements.txt")
        return 1
    else:
        print("✓ All packages installed successfully!")
        print("\nYou can now:")
        print("  1. Run example_usage.py to see demonstrations")
        print("  2. Prepare your dataset in data/ directory")
        print("  3. Train models with training/train_non_speech.py")
        print("  4. Start real-time detection with inference/realtime_detector.py")
        return 0
    
    print("=" * 60)

if __name__ == '__main__':
    sys.exit(main())

