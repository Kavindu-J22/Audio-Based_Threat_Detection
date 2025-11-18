"""
Example Usage of Smart School Audio Threat Detection System
Demonstrates how to use both models for threat detection
"""

import os
import yaml
import numpy as np
from models.non_speech_detector import NonSpeechThreatDetector
from models.speech_detector import SpeechThreatDetector
from utils.feature_extraction import AudioFeatureExtractor
from utils.audio_preprocessing import AudioPreprocessor
from utils.noise_profiling import AdaptiveNoiseProfiler
from api.alert_service import AlertService


def example_non_speech_detection():
    """Example: Non-speech threat detection"""
    print("\n=== Non-Speech Threat Detection Example ===\n")
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize components
    feature_extractor = AudioFeatureExtractor(config['audio'])
    audio_preprocessor = AudioPreprocessor(config['audio'])
    
    # Initialize model
    detector = NonSpeechThreatDetector(config['non_speech_model'])
    
    # Build model (for demonstration)
    detector.build_model()
    print(detector.get_model_summary())
    
    # Example: Process an audio file
    # audio_file = 'path/to/audio.wav'
    # audio = audio_preprocessor.load_audio(audio_file)
    # audio = audio_preprocessor.normalize_audio(audio)
    
    # Generate dummy audio for demonstration
    audio = np.random.randn(16000 * 3)  # 3 seconds of audio
    
    # Extract features
    mfcc = feature_extractor.extract_mfcc(audio)
    target_length = config['non_speech_model']['input_shape'][1]
    mfcc = feature_extractor.pad_or_truncate(mfcc, target_length)
    
    print(f"MFCC shape: {mfcc.shape}")
    
    # Note: For actual prediction, you need to load a trained model
    # detector.load_model('models/saved/non_speech_detector.h5')
    # result = detector.predict_single(mfcc)
    # print(f"Prediction: {result}")


def example_speech_detection():
    """Example: Speech threat detection"""
    print("\n=== Speech Threat Detection Example ===\n")
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize speech detector
    detector = SpeechThreatDetector(config['speech_model'])
    
    # Example: Analyze text directly
    test_texts = [
        "Hello, how are you?",
        "I will hurt you!",
        "This is a normal conversation",
        "I have a weapon"
    ]
    
    for text in test_texts:
        # Simulate transcription result
        result = detector.detect_threats(text, language='en')
        print(f"\nText: '{text}'")
        print(f"Is Threat: {result['is_threat']}")
        print(f"Severity: {result['severity']}")
        if result['matched_keywords']:
            print(f"Matched Keywords: {result['matched_keywords']}")


def example_alert_service():
    """Example: Alert service integration"""
    print("\n=== Alert Service Example ===\n")
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize alert service
    alert_service = AlertService(config['alerts'])
    
    # Example alert data
    alert_data = {
        'timestamp': '2024-01-15T10:30:00',
        'threat_type': 'non_speech',
        'confidence': 0.95,
        'location': 'Classroom A',
        'device_id': 'device_001',
        'details': {
            'class': 'screaming',
            'all_probabilities': {
                'crying': 0.05,
                'shouting': 0.10,
                'screaming': 0.95,
                'banging': 0.02,
                'glass_breaking': 0.03,
                'normal': 0.01
            }
        }
    }
    
    # Send alert (will fail if Laravel API is not running)
    # success = alert_service.send_alert(alert_data)
    # print(f"Alert sent: {success}")
    
    print(f"Alert would be sent to: {alert_service.api_endpoint}")
    print(f"Alert data: {alert_data}")


def example_complete_pipeline():
    """Example: Complete detection pipeline"""
    print("\n=== Complete Detection Pipeline Example ===\n")
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize all components
    feature_extractor = AudioFeatureExtractor(config['audio'])
    audio_preprocessor = AudioPreprocessor(config['audio'])
    noise_profiler = AdaptiveNoiseProfiler({
        **config['audio'],
        **config['noise_profiling']
    })
    
    # Generate dummy audio
    audio = np.random.randn(16000 * 3)
    
    # Step 1: Preprocess
    audio = audio_preprocessor.normalize_audio(audio)
    print("✓ Audio normalized")
    
    # Step 2: Noise reduction
    audio_clean = noise_profiler.reduce_noise(audio)
    print("✓ Noise reduction applied")
    
    # Step 3: Feature extraction
    features = feature_extractor.extract_all_features(audio_clean)
    print(f"✓ Features extracted: {list(features.keys())}")
    
    # Step 4: Detection (would use trained models)
    print("✓ Ready for threat detection")
    
    print("\nPipeline completed successfully!")


if __name__ == '__main__':
    print("=" * 60)
    print("Smart School Audio-Based Threat Detection System")
    print("Example Usage Demonstrations")
    print("=" * 60)
    
    # Run examples
    example_non_speech_detection()
    example_speech_detection()
    example_alert_service()
    example_complete_pipeline()
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)

