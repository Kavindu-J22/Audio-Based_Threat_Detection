"""
Real-time Audio Threat Detection System
Integrates both non-speech and speech threat detection models
Processes audio with <3s latency requirement
"""

import os
import sys
import yaml
import numpy as np
import pyaudio
import threading
import queue
import time
from datetime import datetime
from typing import Dict, Optional
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.non_speech_detector import NonSpeechThreatDetector
from models.speech_detector import SpeechThreatDetector
from utils.feature_extraction import AudioFeatureExtractor
from utils.audio_preprocessing import AudioPreprocessor
from utils.noise_profiling import AdaptiveNoiseProfiler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealtimeThreatDetector:
    """Real-time audio threat detection system"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize real-time detector
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.audio_config = self.config['audio']
        self.performance_config = self.config['performance']
        self.privacy_config = self.config['privacy']
        
        # Initialize components
        self.feature_extractor = AudioFeatureExtractor(self.audio_config)
        self.audio_preprocessor = AudioPreprocessor(self.audio_config)
        self.noise_profiler = AdaptiveNoiseProfiler({
            **self.audio_config,
            **self.config['noise_profiling']
        })
        
        # Initialize models
        self.non_speech_detector = None
        self.speech_detector = None
        
        # Audio streaming
        self.sample_rate = self.audio_config['sample_rate']
        self.chunk_duration = self.audio_config['chunk_duration']
        self.chunk_size = int(self.chunk_duration * self.sample_rate)
        
        self.audio_queue = queue.Queue()
        self.result_queue = queue.Queue()
        
        self.is_running = False
        self.processing_thread = None
        
        # Performance tracking
        self.latency_history = []
        
        logger.info("Initialized RealtimeThreatDetector")
    
    def load_models(self, non_speech_model_path: str, 
                   speech_model_config: Optional[Dict] = None):
        """
        Load trained models
        
        Args:
            non_speech_model_path: Path to non-speech model
            speech_model_config: Configuration for speech detector
        """
        # Load non-speech detector
        logger.info(f"Loading non-speech model from {non_speech_model_path}")
        self.non_speech_detector = NonSpeechThreatDetector(
            self.config['non_speech_model']
        )
        self.non_speech_detector.load_model(non_speech_model_path)
        
        # Initialize speech detector
        logger.info("Initializing speech detector")
        speech_config = speech_model_config or self.config['speech_model']
        self.speech_detector = SpeechThreatDetector(speech_config)
        
        logger.info("Models loaded successfully")
    
    def audio_callback(self, in_data, frame_count, time_info, status):
        """
        Callback for audio stream
        
        Args:
            in_data: Input audio data
            frame_count: Number of frames
            time_info: Time information
            status: Status flags
            
        Returns:
            Tuple of (None, pyaudio.paContinue)
        """
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        # Convert bytes to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        
        # Add to queue for processing
        self.audio_queue.put({
            'audio': audio_data,
            'timestamp': datetime.now()
        })
        
        return (None, pyaudio.paContinue)
    
    def process_audio_chunk(self, audio_data: np.ndarray, timestamp: datetime) -> Dict:
        """
        Process a single audio chunk
        
        Args:
            audio_data: Audio signal array
            timestamp: Timestamp of audio capture
            
        Returns:
            Detection results
        """
        start_time = time.time()
        
        results = {
            'timestamp': timestamp,
            'non_speech_threat': None,
            'speech_threat': None,
            'is_threat': False,
            'latency': 0.0
        }
        
        try:
            # Apply noise reduction
            if self.config['noise_profiling']['enabled']:
                audio_data = self.noise_profiler.reduce_noise(audio_data)
            
            # Extract features
            mfcc = self.feature_extractor.extract_mfcc(audio_data)
            target_length = self.config['non_speech_model']['input_shape'][1]
            mfcc = self.feature_extractor.pad_or_truncate(mfcc, target_length)
            
            # Non-speech threat detection
            if self.non_speech_detector:
                non_speech_result = self.non_speech_detector.predict_single(mfcc)
                results['non_speech_threat'] = non_speech_result
                
                if non_speech_result['is_threat']:
                    results['is_threat'] = True
                    logger.warning(f"Non-speech threat detected: {non_speech_result['class']}")

            # Speech threat detection (only if speech is detected)
            if self.speech_detector and self.noise_profiler.is_speech_present(audio_data):
                speech_result = self.speech_detector.analyze_audio(
                    audio_data, self.sample_rate
                )
                results['speech_threat'] = speech_result

                if speech_result['threat_analysis']['is_threat']:
                    results['is_threat'] = True
                    logger.warning(f"Speech threat detected: {speech_result['threat_analysis']}")

            # Privacy: Discard raw audio if configured
            if self.privacy_config['discard_raw_audio']:
                audio_data = None

            # Calculate latency
            latency = time.time() - start_time
            results['latency'] = latency
            self.latency_history.append(latency)

            # Check latency requirement
            if latency > self.performance_config['max_latency']:
                logger.warning(f"Latency exceeded: {latency:.3f}s > {self.performance_config['max_latency']}s")

        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}")

        return results

    def processing_worker(self):
        """Worker thread for processing audio chunks"""
        logger.info("Processing worker started")

        while self.is_running:
            try:
                # Get audio chunk from queue (with timeout)
                audio_item = self.audio_queue.get(timeout=1.0)

                # Process chunk
                results = self.process_audio_chunk(
                    audio_item['audio'],
                    audio_item['timestamp']
                )

                # Put results in output queue
                self.result_queue.put(results)

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in processing worker: {e}")

        logger.info("Processing worker stopped")

    def start_detection(self):
        """Start real-time detection"""
        if self.is_running:
            logger.warning("Detection already running")
            return

        if self.non_speech_detector is None:
            logger.error("Models not loaded. Call load_models() first.")
            return

        logger.info("Starting real-time detection...")

        # Start processing thread
        self.is_running = True
        self.processing_thread = threading.Thread(target=self.processing_worker)
        self.processing_thread.start()

        # Initialize PyAudio
        p = pyaudio.PyAudio()

        # Open audio stream
        stream = p.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self.audio_callback
        )

        logger.info("Audio stream started. Press Ctrl+C to stop.")
        stream.start_stream()

        try:
            # Monitor results
            while stream.is_active() and self.is_running:
                try:
                    result = self.result_queue.get(timeout=0.1)

                    if result['is_threat']:
                        self.handle_threat_detection(result)

                    # Log performance
                    if len(self.latency_history) % 100 == 0:
                        avg_latency = np.mean(self.latency_history[-100:])
                        logger.info(f"Average latency (last 100): {avg_latency:.3f}s")

                except queue.Empty:
                    continue

        except KeyboardInterrupt:
            logger.info("Stopping detection...")

        finally:
            # Cleanup
            self.is_running = False
            stream.stop_stream()
            stream.close()
            p.terminate()

            if self.processing_thread:
                self.processing_thread.join()

            logger.info("Detection stopped")

    def handle_threat_detection(self, result: Dict):
        """
        Handle detected threat

        Args:
            result: Detection result dictionary
        """
        logger.warning(f"THREAT DETECTED at {result['timestamp']}")

        # Send alert (will be implemented in alert service)
        alert_data = {
            'timestamp': result['timestamp'].isoformat(),
            'threat_type': None,
            'confidence': 0.0,
            'details': {}
        }

        if result['non_speech_threat'] and result['non_speech_threat']['is_threat']:
            alert_data['threat_type'] = 'non_speech'
            alert_data['confidence'] = result['non_speech_threat']['confidence']
            alert_data['details'] = result['non_speech_threat']

        if result['speech_threat'] and result['speech_threat']['threat_analysis']['is_threat']:
            alert_data['threat_type'] = 'speech'
            alert_data['confidence'] = result['speech_threat']['confidence']
            alert_data['details'] = result['speech_threat']

        # TODO: Send to alert service
        logger.info(f"Alert data: {alert_data}")

    def get_performance_stats(self) -> Dict:
        """
        Get performance statistics

        Returns:
            Dictionary with performance metrics
        """
        if not self.latency_history:
            return {}

        return {
            'avg_latency': np.mean(self.latency_history),
            'max_latency': np.max(self.latency_history),
            'min_latency': np.min(self.latency_history),
            'latency_std': np.std(self.latency_history),
            'total_processed': len(self.latency_history)
        }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Real-time Audio Threat Detection')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--non_speech_model', type=str,
                       default='./models/saved/non_speech_detector.h5',
                       help='Path to non-speech detection model')

    args = parser.parse_args()

    # Initialize detector
    detector = RealtimeThreatDetector(args.config)

    # Load models
    detector.load_models(args.non_speech_model)

    # Start detection
    detector.start_detection()

    # Print performance stats
    stats = detector.get_performance_stats()
    print("\n=== Performance Statistics ===")
    for key, value in stats.items():
        print(f"{key}: {value}")

