"""
Non-Speech Threat Detection Model
1D-CNN + LSTM architecture for detecting threat-related sounds
Detects: crying, shouting, screaming, banging, glass breaking
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NonSpeechThreatDetector:
    """1D-CNN + LSTM model for non-speech threat detection"""
    
    def __init__(self, config: Dict):
        """
        Initialize non-speech threat detector
        
        Args:
            config: Dictionary containing model configuration
        """
        self.config = config
        self.classes = config.get('classes', [
            'crying', 'shouting', 'screaming', 'banging', 'glass_breaking', 'normal'
        ])
        self.num_classes = len(self.classes)
        self.input_shape = tuple(config.get('input_shape', [40, 259]))
        
        self.cnn_filters = config.get('cnn_filters', [64, 128, 256])
        self.cnn_kernel_size = config.get('cnn_kernel_size', 3)
        self.lstm_units = config.get('lstm_units', [128, 64])
        self.dropout_rate = config.get('dropout_rate', 0.3)
        self.learning_rate = config.get('learning_rate', 0.001)
        
        self.model = None
        
        logger.info(f"Initialized NonSpeechThreatDetector with {self.num_classes} classes")
    
    def build_model(self) -> keras.Model:
        """
        Build 1D-CNN + LSTM architecture
        
        Returns:
            Compiled Keras model
        """
        # Input layer
        inputs = layers.Input(shape=self.input_shape, name='mfcc_input')
        
        # Reshape for 1D convolution (n_mfcc, time_steps) -> (time_steps, n_mfcc)
        x = layers.Permute((2, 1))(inputs)
        
        # 1D Convolutional blocks
        for i, filters in enumerate(self.cnn_filters):
            x = layers.Conv1D(
                filters=filters,
                kernel_size=self.cnn_kernel_size,
                padding='same',
                activation='relu',
                name=f'conv1d_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'bn_conv_{i+1}')(x)
            x = layers.MaxPooling1D(pool_size=2, name=f'maxpool_{i+1}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'dropout_conv_{i+1}')(x)
        
        # LSTM layers
        for i, units in enumerate(self.lstm_units):
            return_sequences = i < len(self.lstm_units) - 1
            x = layers.LSTM(
                units=units,
                return_sequences=return_sequences,
                name=f'lstm_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'bn_lstm_{i+1}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'dropout_lstm_{i+1}')(x)
        
        # Dense layers
        x = layers.Dense(128, activation='relu', name='dense_1')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout_dense')(x)
        x = layers.Dense(64, activation='relu', name='dense_2')(x)
        
        # Output layer
        outputs = layers.Dense(
            self.num_classes,
            activation='softmax',
            name='output'
        )(x)
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs, name='NonSpeechThreatDetector')
        
        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        self.model = model
        logger.info("Model built successfully")
        logger.info(f"Total parameters: {model.count_params():,}")
        
        return model
    
    def get_model_summary(self) -> str:
        """Get model architecture summary"""
        if self.model is None:
            self.build_model()
        
        from io import StringIO
        stream = StringIO()
        self.model.summary(print_fn=lambda x: stream.write(x + '\n'))
        return stream.getvalue()
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32,
              checkpoint_dir: str = './checkpoints') -> keras.callbacks.History:
        """
        Train the model
        
        Args:
            X_train: Training features of shape (n_samples, n_mfcc, time_steps)
            y_train: Training labels (one-hot encoded)
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            checkpoint_dir: Directory to save checkpoints
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Callbacks
        callback_list = [
            callbacks.ModelCheckpoint(
                filepath=os.path.join(checkpoint_dir, 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks.TensorBoard(
                log_dir=os.path.join(checkpoint_dir, 'logs'),
                histogram_freq=1
            )
        ]

        logger.info(f"Starting training for {epochs} epochs...")

        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=1
        )

        logger.info("Training completed")
        return history

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on input features

        Args:
            X: Input features of shape (n_samples, n_mfcc, time_steps)
            threshold: Confidence threshold for predictions

        Returns:
            Tuple of (predicted_classes, confidence_scores)
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")

        predictions = self.model.predict(X)
        predicted_classes = np.argmax(predictions, axis=1)
        confidence_scores = np.max(predictions, axis=1)

        # Apply threshold
        low_confidence_mask = confidence_scores < threshold
        predicted_classes[low_confidence_mask] = self.classes.index('normal')

        return predicted_classes, confidence_scores

    def predict_single(self, features: np.ndarray, threshold: float = 0.5) -> Dict:
        """
        Predict threat for a single audio sample

        Args:
            features: MFCC features of shape (n_mfcc, time_steps)
            threshold: Confidence threshold

        Returns:
            Dictionary with prediction results
        """
        # Add batch dimension
        X = np.expand_dims(features, axis=0)

        predictions = self.model.predict(X, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx]

        result = {
            'class': self.classes[class_idx] if confidence >= threshold else 'normal',
            'confidence': float(confidence),
            'all_probabilities': {
                self.classes[i]: float(predictions[0][i])
                for i in range(self.num_classes)
            },
            'is_threat': self.classes[class_idx] != 'normal' and confidence >= threshold
        }

        return result

    def save_model(self, filepath: str):
        """
        Save model to file

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """
        Load model from file

        Args:
            filepath: Path to load the model from
        """
        self.model = keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")

    def export_to_tflite(self, output_path: str, quantize: bool = True):
        """
        Export model to TensorFlow Lite for edge deployment

        Args:
            output_path: Path to save TFLite model
            quantize: Whether to apply quantization for optimization
        """
        if self.model is None:
            raise ValueError("No model to export")

        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            logger.info("Applying quantization for edge optimization")

        tflite_model = converter.convert()

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)

        logger.info(f"TFLite model exported to {output_path}")
        logger.info(f"Model size: {len(tflite_model) / 1024:.2f} KB")

