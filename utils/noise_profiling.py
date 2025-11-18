"""
Adaptive Noise Profiling Module
Maintains accuracy across varying acoustic environments
"""

import numpy as np
import librosa
from scipy import signal
from typing import Optional, Dict
import logging
import pickle
import os
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdaptiveNoiseProfiler:
    """Adaptive noise profiling for robust threat detection"""
    
    def __init__(self, config: Dict):
        """
        Initialize noise profiler
        
        Args:
            config: Dictionary containing noise profiling parameters
        """
        self.sample_rate = config.get('sample_rate', 16000)
        self.profile_duration = config.get('profile_duration', 10.0)
        self.update_interval = config.get('update_interval', 300)
        self.noise_reduction_strength = config.get('noise_reduction_strength', 0.5)
        
        self.noise_profile = None
        self.last_update = None
        self.noise_samples = []
        
        logger.info(f"Initialized AdaptiveNoiseProfiler with update_interval={self.update_interval}s")
    
    def create_noise_profile(self, audio: np.ndarray) -> np.ndarray:
        """
        Create noise profile from audio sample
        
        Args:
            audio: Audio signal representing background noise
            
        Returns:
            Noise profile (power spectral density)
        """
        try:
            # Compute power spectral density
            frequencies, psd = signal.welch(
                audio,
                fs=self.sample_rate,
                nperseg=1024
            )
            
            logger.info(f"Created noise profile with {len(frequencies)} frequency bins")
            return psd
        except Exception as e:
            logger.error(f"Error creating noise profile: {e}")
            raise
    
    def update_noise_profile(self, audio: np.ndarray):
        """
        Update noise profile with new audio sample
        
        Args:
            audio: Audio signal representing current background noise
        """
        current_time = datetime.now()
        
        # Check if update is needed
        if self.last_update is None or \
           (current_time - self.last_update).seconds >= self.update_interval:
            
            new_profile = self.create_noise_profile(audio)
            
            if self.noise_profile is None:
                self.noise_profile = new_profile
            else:
                # Exponential moving average
                alpha = 0.3
                self.noise_profile = alpha * new_profile + (1 - alpha) * self.noise_profile
            
            self.last_update = current_time
            logger.info("Noise profile updated")
    
    def reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply noise reduction using spectral subtraction
        
        Args:
            audio: Audio signal to denoise
            
        Returns:
            Denoised audio signal
        """
        if self.noise_profile is None:
            logger.warning("No noise profile available, returning original audio")
            return audio
        
        try:
            # Compute STFT
            stft = librosa.stft(audio, n_fft=2048, hop_length=512)
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            
            # Estimate noise magnitude from profile
            noise_magnitude = np.sqrt(self.noise_profile)
            noise_magnitude = np.expand_dims(noise_magnitude[:magnitude.shape[0]], axis=1)
            noise_magnitude = np.repeat(noise_magnitude, magnitude.shape[1], axis=1)
            
            # Spectral subtraction
            clean_magnitude = magnitude - self.noise_reduction_strength * noise_magnitude
            clean_magnitude = np.maximum(clean_magnitude, 0.1 * magnitude)  # Floor to avoid artifacts
            
            # Reconstruct signal
            clean_stft = clean_magnitude * np.exp(1j * phase)
            clean_audio = librosa.istft(clean_stft, hop_length=512)
            
            return clean_audio
        except Exception as e:
            logger.error(f"Error reducing noise: {e}")
            return audio
    
    def save_profile(self, filepath: str):
        """
        Save noise profile to file
        
        Args:
            filepath: Path to save the profile
        """
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'noise_profile': self.noise_profile,
                    'last_update': self.last_update,
                    'sample_rate': self.sample_rate
                }, f)
            logger.info(f"Noise profile saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving noise profile: {e}")
    
    def load_profile(self, filepath: str):
        """
        Load noise profile from file
        
        Args:
            filepath: Path to load the profile from
        """
        try:
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    self.noise_profile = data['noise_profile']
                    self.last_update = data['last_update']
                logger.info(f"Noise profile loaded from {filepath}")
            else:
                logger.warning(f"Profile file not found: {filepath}")
        except Exception as e:
            logger.error(f"Error loading noise profile: {e}")
    
    def is_speech_present(self, audio: np.ndarray) -> bool:
        """
        Detect if speech is present in audio using energy and spectral features
        
        Args:
            audio: Audio signal
            
        Returns:
            True if speech is likely present
        """
        try:
            # Compute zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            
            # Compute energy
            energy = np.sum(audio ** 2) / len(audio)
            
            # Compute spectral centroid
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(
                y=audio, sr=self.sample_rate
            ))
            
            # Simple heuristic for speech detection
            # Speech typically has moderate ZCR, higher energy, and centroid in speech range
            speech_detected = (
                np.mean(zcr) > 0.1 and
                energy > 0.01 and
                1000 < spectral_centroid < 4000
            )
            
            return speech_detected
        except Exception as e:
            logger.error(f"Error detecting speech: {e}")
            return False

