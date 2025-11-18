"""
Audio Preprocessing Utilities
Handles audio loading, resampling, and chunking
"""

import numpy as np
import librosa
import soundfile as sf
from typing import List, Tuple, Optional, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """Preprocess audio for threat detection"""
    
    def __init__(self, config: Dict):
        """
        Initialize audio preprocessor
        
        Args:
            config: Dictionary containing audio parameters
        """
        self.sample_rate = config.get('sample_rate', 16000)
        self.chunk_duration = config.get('chunk_duration', 3.0)
        self.overlap = config.get('overlap', 0.5)
        
        self.chunk_samples = int(self.chunk_duration * self.sample_rate)
        self.overlap_samples = int(self.overlap * self.sample_rate)
        self.hop_samples = self.chunk_samples - self.overlap_samples
        
        logger.info(f"Initialized AudioPreprocessor: chunk={self.chunk_duration}s, "
                   f"overlap={self.overlap}s, sr={self.sample_rate}Hz")
    
    def load_audio(self, filepath: str, offset: float = 0.0, 
                   duration: Optional[float] = None) -> np.ndarray:
        """
        Load audio file and resample to target sample rate
        
        Args:
            filepath: Path to audio file
            offset: Start reading after this time (in seconds)
            duration: Only load up to this duration (in seconds)
            
        Returns:
            Audio signal array
        """
        try:
            audio, sr = librosa.load(
                filepath,
                sr=self.sample_rate,
                offset=offset,
                duration=duration,
                mono=True
            )
            logger.info(f"Loaded audio: {filepath}, duration={len(audio)/sr:.2f}s")
            return audio
        except Exception as e:
            logger.error(f"Error loading audio file {filepath}: {e}")
            raise
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range
        
        Args:
            audio: Audio signal array
            
        Returns:
            Normalized audio
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio
    
    def chunk_audio(self, audio: np.ndarray) -> List[np.ndarray]:
        """
        Split audio into overlapping chunks
        
        Args:
            audio: Audio signal array
            
        Returns:
            List of audio chunks
        """
        chunks = []
        start = 0
        
        while start + self.chunk_samples <= len(audio):
            chunk = audio[start:start + self.chunk_samples]
            chunks.append(chunk)
            start += self.hop_samples
        
        # Handle remaining audio
        if start < len(audio):
            remaining = audio[start:]
            # Pad to chunk size
            padded = np.pad(remaining, (0, self.chunk_samples - len(remaining)), 
                          mode='constant')
            chunks.append(padded)
        
        logger.info(f"Created {len(chunks)} chunks from audio")
        return chunks
    
    def apply_pre_emphasis(self, audio: np.ndarray, coef: float = 0.97) -> np.ndarray:
        """
        Apply pre-emphasis filter to enhance high frequencies
        
        Args:
            audio: Audio signal array
            coef: Pre-emphasis coefficient
            
        Returns:
            Pre-emphasized audio
        """
        return np.append(audio[0], audio[1:] - coef * audio[:-1])
    
    def remove_silence(self, audio: np.ndarray, 
                       top_db: int = 30) -> np.ndarray:
        """
        Remove silent portions from audio
        
        Args:
            audio: Audio signal array
            top_db: Threshold in dB below reference to consider as silence
            
        Returns:
            Audio with silence removed
        """
        try:
            intervals = librosa.effects.split(audio, top_db=top_db)
            
            if len(intervals) == 0:
                return audio
            
            # Concatenate non-silent intervals
            non_silent = np.concatenate([audio[start:end] for start, end in intervals])
            
            logger.info(f"Removed silence: {len(audio)} -> {len(non_silent)} samples")
            return non_silent
        except Exception as e:
            logger.error(f"Error removing silence: {e}")
            return audio
    
    def resample(self, audio: np.ndarray, orig_sr: int, 
                 target_sr: int) -> np.ndarray:
        """
        Resample audio to target sample rate
        
        Args:
            audio: Audio signal array
            orig_sr: Original sample rate
            target_sr: Target sample rate
            
        Returns:
            Resampled audio
        """
        if orig_sr == target_sr:
            return audio
        
        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    
    def save_audio(self, audio: np.ndarray, filepath: str):
        """
        Save audio to file
        
        Args:
            audio: Audio signal array
            filepath: Output file path
        """
        try:
            sf.write(filepath, audio, self.sample_rate)
            logger.info(f"Saved audio to {filepath}")
        except Exception as e:
            logger.error(f"Error saving audio: {e}")
            raise

