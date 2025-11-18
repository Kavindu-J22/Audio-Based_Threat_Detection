"""
Data Augmentation for Audio Threat Detection
Applies various augmentation techniques to increase dataset diversity
"""

import numpy as np
import librosa
from audiomentations import (
    Compose, AddGaussianNoise, TimeStretch, PitchShift,
    Shift, Gain, PolarityInversion
)
from typing import List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioAugmenter:
    """Audio data augmentation for training"""
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize audio augmenter
        
        Args:
            sample_rate: Sample rate of audio
        """
        self.sample_rate = sample_rate
        
        # Define augmentation pipeline
        self.augment = Compose([
            AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
            TimeStretch(min_rate=0.8, max_rate=1.25, p=0.5),
            PitchShift(min_semitones=-4, max_semitones=4, p=0.5),
            Shift(min_fraction=-0.5, max_fraction=0.5, p=0.5),
            Gain(min_gain_in_db=-12, max_gain_in_db=12, p=0.3),
        ])
        
        logger.info("Initialized AudioAugmenter")
    
    def apply_augmentation(self, audio: np.ndarray) -> np.ndarray:
        """
        Apply augmentation to audio
        
        Args:
            audio: Audio signal array
            
        Returns:
            Augmented audio
        """
        try:
            augmented = self.augment(samples=audio, sample_rate=self.sample_rate)
            return augmented
        except Exception as e:
            logger.error(f"Error applying augmentation: {e}")
            return audio
    
    def add_background_noise(self, audio: np.ndarray, 
                            noise: np.ndarray, 
                            snr_db: float = 10.0) -> np.ndarray:
        """
        Add background noise to audio at specified SNR
        
        Args:
            audio: Clean audio signal
            noise: Noise signal
            snr_db: Signal-to-noise ratio in dB
            
        Returns:
            Audio with added noise
        """
        # Calculate signal and noise power
        signal_power = np.mean(audio ** 2)
        noise_power = np.mean(noise ** 2)
        
        # Calculate required noise scaling
        snr_linear = 10 ** (snr_db / 10)
        noise_scaling = np.sqrt(signal_power / (snr_linear * noise_power))
        
        # Ensure noise is same length as audio
        if len(noise) < len(audio):
            noise = np.tile(noise, int(np.ceil(len(audio) / len(noise))))
        noise = noise[:len(audio)]
        
        # Add scaled noise
        noisy_audio = audio + noise_scaling * noise
        
        return noisy_audio
    
    def time_shift(self, audio: np.ndarray, shift_max: float = 0.2) -> np.ndarray:
        """
        Randomly shift audio in time
        
        Args:
            audio: Audio signal
            shift_max: Maximum shift as fraction of length
            
        Returns:
            Time-shifted audio
        """
        shift = int(np.random.uniform(-shift_max, shift_max) * len(audio))
        return np.roll(audio, shift)
    
    def change_speed(self, audio: np.ndarray, speed_factor: float) -> np.ndarray:
        """
        Change audio speed
        
        Args:
            audio: Audio signal
            speed_factor: Speed multiplication factor
            
        Returns:
            Speed-changed audio
        """
        return librosa.effects.time_stretch(audio, rate=speed_factor)
    
    def change_pitch(self, audio: np.ndarray, n_steps: float) -> np.ndarray:
        """
        Change audio pitch
        
        Args:
            audio: Audio signal
            n_steps: Number of semitones to shift
            
        Returns:
            Pitch-shifted audio
        """
        return librosa.effects.pitch_shift(
            audio, sr=self.sample_rate, n_steps=n_steps
        )
    
    def augment_batch(self, audio_batch: List[np.ndarray], 
                     n_augmentations: int = 2) -> List[np.ndarray]:
        """
        Augment a batch of audio samples
        
        Args:
            audio_batch: List of audio signals
            n_augmentations: Number of augmented versions per sample
            
        Returns:
            List of original and augmented audio samples
        """
        augmented_batch = []
        
        for audio in audio_batch:
            # Add original
            augmented_batch.append(audio)
            
            # Add augmented versions
            for _ in range(n_augmentations):
                augmented = self.apply_augmentation(audio)
                augmented_batch.append(augmented)
        
        logger.info(f"Augmented batch: {len(audio_batch)} -> {len(augmented_batch)} samples")
        return augmented_batch

