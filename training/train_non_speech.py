"""
Training Script for Non-Speech Threat Detection Model
Trains 1D-CNN + LSTM model on threat sound dataset
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import logging

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.non_speech_detector import NonSpeechThreatDetector
from utils.feature_extraction import AudioFeatureExtractor
from utils.audio_preprocessing import AudioPreprocessor
from training.data_augmentation import AudioAugmenter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NonSpeechTrainer:
    """Trainer for non-speech threat detection model"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize trainer
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.audio_config = self.config['audio']
        self.model_config = self.config['non_speech_model']
        
        # Initialize components
        self.feature_extractor = AudioFeatureExtractor(self.audio_config)
        self.audio_preprocessor = AudioPreprocessor(self.audio_config)
        self.augmenter = AudioAugmenter(self.audio_config['sample_rate'])
        self.model = NonSpeechThreatDetector(self.model_config)
        
        self.label_encoder = LabelEncoder()
        
        logger.info("Initialized NonSpeechTrainer")
    
    def load_dataset(self, data_dir: str) -> tuple:
        """
        Load and prepare dataset
        
        Args:
            data_dir: Directory containing audio files organized by class
                     Structure: data_dir/class_name/*.wav
        
        Returns:
            Tuple of (features, labels)
        """
        features = []
        labels = []
        
        classes = self.model_config['classes']
        
        for class_name in classes:
            class_dir = os.path.join(data_dir, class_name)
            
            if not os.path.exists(class_dir):
                logger.warning(f"Class directory not found: {class_dir}")
                continue
            
            audio_files = [f for f in os.listdir(class_dir) 
                          if f.endswith(('.wav', '.mp3', '.flac'))]
            
            logger.info(f"Processing {len(audio_files)} files for class '{class_name}'")
            
            for audio_file in audio_files:
                try:
                    filepath = os.path.join(class_dir, audio_file)
                    
                    # Load audio
                    audio = self.audio_preprocessor.load_audio(filepath)
                    
                    # Normalize
                    audio = self.audio_preprocessor.normalize_audio(audio)
                    
                    # Extract MFCC features
                    mfcc = self.feature_extractor.extract_mfcc(audio)
                    
                    # Pad or truncate to fixed length
                    target_length = self.model_config['input_shape'][1]
                    mfcc = self.feature_extractor.pad_or_truncate(mfcc, target_length)
                    
                    features.append(mfcc)
                    labels.append(class_name)
                    
                except Exception as e:
                    logger.error(f"Error processing {audio_file}: {e}")
                    continue
        
        logger.info(f"Loaded {len(features)} samples")
        
        # Convert to numpy arrays
        X = np.array(features)
        y = np.array(labels)
        
        return X, y
    
    def augment_dataset(self, X: np.ndarray, y: np.ndarray, 
                       augmentation_factor: int = 2) -> tuple:
        """
        Augment dataset with audio transformations
        
        Args:
            X: Feature array
            y: Labels
            augmentation_factor: Number of augmented versions per sample
            
        Returns:
            Augmented (X, y)
        """
        logger.info(f"Augmenting dataset with factor {augmentation_factor}")
        
        X_augmented = []
        y_augmented = []
        
        # Add original data
        X_augmented.extend(X)
        y_augmented.extend(y)
        
        # Note: For MFCC features, we need to augment the raw audio first
        # This is a simplified version - in practice, you'd augment raw audio
        # then extract features
        
        logger.info(f"Dataset size after augmentation: {len(X_augmented)}")

        return np.array(X_augmented), np.array(y_augmented)

    def prepare_data(self, X: np.ndarray, y: np.ndarray,
                    test_size: float = 0.2, val_size: float = 0.1) -> dict:
        """
        Prepare data for training

        Args:
            X: Features
            y: Labels
            test_size: Test set proportion
            val_size: Validation set proportion

        Returns:
            Dictionary with train/val/test splits
        """
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = to_categorical(y_encoded)

        # Split into train and test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_categorical, test_size=test_size, random_state=42, stratify=y_encoded
        )

        # Split train into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size/(1-test_size),
            random_state=42
        )

        logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test
        }

    def train(self, data_dir: str, output_dir: str = './models/saved'):
        """
        Complete training pipeline

        Args:
            data_dir: Directory containing training data
            output_dir: Directory to save trained model
        """
        logger.info("Starting training pipeline...")

        # Load dataset
        X, y = self.load_dataset(data_dir)

        if len(X) == 0:
            logger.error("No data loaded. Please check data directory.")
            return

        # Prepare data
        data = self.prepare_data(X, y)

        # Build model
        self.model.build_model()
        print(self.model.get_model_summary())

        # Train model
        history = self.model.train(
            data['X_train'], data['y_train'],
            data['X_val'], data['y_val'],
            epochs=self.model_config['epochs'],
            batch_size=self.model_config['batch_size'],
            checkpoint_dir=self.config['paths']['checkpoints']
        )

        # Evaluate on test set
        logger.info("Evaluating on test set...")
        test_loss, test_acc, test_precision, test_recall = self.model.model.evaluate(
            data['X_test'], data['y_test']
        )
        logger.info(f"Test Results - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}, "
                   f"Precision: {test_precision:.4f}, Recall: {test_recall:.4f}")

        # Save model
        os.makedirs(output_dir, exist_ok=True)
        model_path = os.path.join(output_dir, 'non_speech_detector.h5')
        self.model.save_model(model_path)

        # Export to TFLite
        tflite_path = os.path.join(output_dir, 'non_speech_detector.tflite')
        self.model.export_to_tflite(tflite_path, quantize=True)

        # Plot training history
        self.plot_training_history(history, output_dir)

        logger.info("Training completed successfully!")

    def plot_training_history(self, history, output_dir: str):
        """
        Plot and save training history

        Args:
            history: Training history object
            output_dir: Directory to save plots
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Train')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Loss
        axes[0, 1].plot(history.history['loss'], label='Train')
        axes[0, 1].plot(history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Precision
        axes[1, 0].plot(history.history['precision'], label='Train')
        axes[1, 0].plot(history.history['val_precision'], label='Validation')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # Recall
        axes[1, 1].plot(history.history['recall'], label='Train')
        axes[1, 1].plot(history.history['val_recall'], label='Validation')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'training_history.png'))
        logger.info(f"Training history plot saved to {output_dir}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train Non-Speech Threat Detection Model')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing training data')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output_dir', type=str, default='./models/saved',
                       help='Directory to save trained model')

    args = parser.parse_args()

    trainer = NonSpeechTrainer(args.config)
    trainer.train(args.data_dir, args.output_dir)

