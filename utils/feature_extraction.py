"""
Feature Extraction Module for Audio Threat Detection
Extracts MFCC and spectral features from audio signals
"""

import numpy as np
import librosa
import librosa.display
from scipy import signal
from typing import Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioFeatureExtractor:
    """Extract audio features for threat detection models"""
    
    def __init__(self, config: Dict):
        """
        Initialize feature extractor with configuration
        
        Args:
            config: Dictionary containing audio processing parameters
        """
        self.sample_rate = config.get('sample_rate', 16000)
        self.n_mfcc = config.get('n_mfcc', 40)
        self.n_fft = config.get('n_fft', 2048)
        self.hop_length = config.get('hop_length', 512)
        self.n_mels = config.get('n_mels', 128)
        
        logger.info(f"Initialized AudioFeatureExtractor with sr={self.sample_rate}, "
                   f"n_mfcc={self.n_mfcc}, n_fft={self.n_fft}")
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Mel-Frequency Cepstral Coefficients
        
        Args:
            audio: Audio signal array
            
        Returns:
            MFCC features of shape (n_mfcc, time_steps)
        """
        try:
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=self.sample_rate,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Normalize MFCC
            mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)
            
            return mfcc
        except Exception as e:
            logger.error(f"Error extracting MFCC: {e}")
            raise
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract spectral features including centroid, rolloff, contrast
        
        Args:
            audio: Audio signal array
            
        Returns:
            Dictionary of spectral features
        """
        try:
            features = {}
            
            # Spectral centroid
            features['spectral_centroid'] = librosa.feature.spectral_centroid(
                y=audio, sr=self.sample_rate, n_fft=self.n_fft, 
                hop_length=self.hop_length
            )[0]
            
            # Spectral rolloff
            features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
                y=audio, sr=self.sample_rate, n_fft=self.n_fft,
                hop_length=self.hop_length
            )[0]
            
            # Spectral contrast
            features['spectral_contrast'] = librosa.feature.spectral_contrast(
                y=audio, sr=self.sample_rate, n_fft=self.n_fft,
                hop_length=self.hop_length
            )
            
            # Zero crossing rate
            features['zero_crossing_rate'] = librosa.feature.zero_crossing_rate(
                y=audio, hop_length=self.hop_length
            )[0]
            
            # RMS Energy
            features['rms'] = librosa.feature.rms(
                y=audio, hop_length=self.hop_length
            )[0]
            
            return features
        except Exception as e:
            logger.error(f"Error extracting spectral features: {e}")
            raise
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Mel spectrogram
        
        Args:
            audio: Audio signal array
            
        Returns:
            Mel spectrogram of shape (n_mels, time_steps)
        """
        try:
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels
            )
            
            # Convert to log scale (dB)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            return mel_spec_db
        except Exception as e:
            logger.error(f"Error extracting mel spectrogram: {e}")
            raise
    
    def extract_all_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all features for comprehensive analysis
        
        Args:
            audio: Audio signal array
            
        Returns:
            Dictionary containing all extracted features
        """
        features = {
            'mfcc': self.extract_mfcc(audio),
            'mel_spectrogram': self.extract_mel_spectrogram(audio),
            **self.extract_spectral_features(audio)
        }
        
        return features
    
    def pad_or_truncate(self, features: np.ndarray, target_length: int) -> np.ndarray:
        """
        Pad or truncate features to target length
        
        Args:
            features: Feature array of shape (n_features, time_steps)
            target_length: Target time steps
            
        Returns:
            Padded or truncated features
        """
        current_length = features.shape[1]
        
        if current_length < target_length:
            # Pad with zeros
            pad_width = target_length - current_length
            features = np.pad(features, ((0, 0), (0, pad_width)), mode='constant')
        elif current_length > target_length:
            # Truncate
            features = features[:, :target_length]
        
        return features

