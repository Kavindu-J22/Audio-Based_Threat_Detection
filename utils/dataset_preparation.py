"""
Dataset Preparation Utilities
Helper functions for organizing and preparing audio datasets
"""

import os
import shutil
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
from typing import List, Dict
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetPreparator:
    """Prepare and organize audio datasets for training"""
    
    def __init__(self, target_sr: int = 16000):
        """
        Initialize dataset preparator
        
        Args:
            target_sr: Target sample rate for all audio files
        """
        self.target_sr = target_sr
        logger.info(f"Initialized DatasetPreparator with target_sr={target_sr}")
    
    def create_directory_structure(self, base_dir: str, classes: List[str]):
        """
        Create directory structure for dataset
        
        Args:
            base_dir: Base directory for dataset
            classes: List of class names
        """
        base_path = Path(base_dir)
        base_path.mkdir(parents=True, exist_ok=True)
        
        for class_name in classes:
            class_path = base_path / class_name
            class_path.mkdir(exist_ok=True)
            logger.info(f"Created directory: {class_path}")
    
    def convert_and_resample(self, input_file: str, output_file: str,
                            target_sr: int = None) -> bool:
        """
        Convert audio file to WAV and resample
        
        Args:
            input_file: Input audio file path
            output_file: Output WAV file path
            target_sr: Target sample rate (uses default if None)
            
        Returns:
            True if successful
        """
        try:
            sr = target_sr or self.target_sr
            
            # Load audio
            audio, orig_sr = librosa.load(input_file, sr=sr, mono=True)
            
            # Save as WAV
            sf.write(output_file, audio, sr)
            
            return True
        except Exception as e:
            logger.error(f"Error converting {input_file}: {e}")
            return False
    
    def process_directory(self, input_dir: str, output_dir: str,
                         class_name: str = None):
        """
        Process all audio files in a directory
        
        Args:
            input_dir: Input directory containing audio files
            output_dir: Output directory for processed files
            class_name: Class name (if None, uses input directory name)
        """
        input_path = Path(input_dir)
        
        if class_name is None:
            class_name = input_path.name
        
        output_path = Path(output_dir) / class_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all audio files
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(input_path.glob(f'*{ext}'))
            audio_files.extend(input_path.glob(f'*{ext.upper()}'))
        
        logger.info(f"Processing {len(audio_files)} files from {input_dir}")
        
        successful = 0
        for audio_file in tqdm(audio_files, desc=f"Processing {class_name}"):
            output_file = output_path / f"{audio_file.stem}.wav"
            
            if self.convert_and_resample(str(audio_file), str(output_file)):
                successful += 1
        
        logger.info(f"Successfully processed {successful}/{len(audio_files)} files")
    
    def split_long_audio(self, input_file: str, output_dir: str,
                        segment_duration: float = 3.0,
                        overlap: float = 0.5) -> List[str]:
        """
        Split long audio file into segments
        
        Args:
            input_file: Input audio file
            output_dir: Output directory for segments
            segment_duration: Duration of each segment in seconds
            overlap: Overlap between segments in seconds
            
        Returns:
            List of output file paths
        """
        try:
            # Load audio
            audio, sr = librosa.load(input_file, sr=self.target_sr, mono=True)
            
            segment_samples = int(segment_duration * sr)
            overlap_samples = int(overlap * sr)
            hop_samples = segment_samples - overlap_samples
            
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            base_name = Path(input_file).stem
            output_files = []
            
            start = 0
            segment_idx = 0
            
            while start + segment_samples <= len(audio):
                segment = audio[start:start + segment_samples]
                
                output_file = output_path / f"{base_name}_seg{segment_idx:03d}.wav"
                sf.write(output_file, segment, sr)
                
                output_files.append(str(output_file))
                
                start += hop_samples
                segment_idx += 1
            
            logger.info(f"Split {input_file} into {len(output_files)} segments")
            return output_files
            
        except Exception as e:
            logger.error(f"Error splitting audio: {e}")
            return []
    
    def validate_dataset(self, dataset_dir: str, classes: List[str]) -> Dict:
        """
        Validate dataset structure and contents
        
        Args:
            dataset_dir: Dataset directory
            classes: Expected class names
            
        Returns:
            Dictionary with validation results
        """
        results = {
            'valid': True,
            'classes': {},
            'total_files': 0,
            'issues': []
        }
        
        dataset_path = Path(dataset_dir)
        
        if not dataset_path.exists():
            results['valid'] = False
            results['issues'].append(f"Dataset directory not found: {dataset_dir}")
            return results
        
        for class_name in classes:
            class_path = dataset_path / class_name
            
            if not class_path.exists():
                results['issues'].append(f"Class directory not found: {class_name}")
                results['classes'][class_name] = 0
                continue
            
            # Count audio files
            audio_files = list(class_path.glob('*.wav'))
            file_count = len(audio_files)
            
            results['classes'][class_name] = file_count
            results['total_files'] += file_count
            
            if file_count < 10:
                results['issues'].append(
                    f"Class '{class_name}' has only {file_count} samples (recommend 100+)"
                )
        
        if results['total_files'] == 0:
            results['valid'] = False
            results['issues'].append("No audio files found in dataset")
        
        return results

