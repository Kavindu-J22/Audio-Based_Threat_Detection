# Smart School Audio-Based Threat Detection System

## Overview
A real-time audio threat detection system designed to enhance school safety by identifying threat-related sounds using deep learning models optimized for edge deployment.

## Features

### Non-Speech Threat Detection
- Detects: crying, shouting, screaming, banging, glass breaking
- 1D-CNN + LSTM architecture
- MFCC and spectral feature extraction

### Speech Threat Detection
- Speech-to-text with threat keyword detection
- Supports English and Sinhala languages
- Profanity detection

### Key Capabilities
- Real-time processing with <3s latency
- Adaptive noise profiling
- Privacy-preserving (raw audio discarded after feature extraction)
- Edge device optimization
- Web dashboard integration (Laravel)

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
.
├── models/                 
│   ├── non_speech_detector.py  # Model architectures
│   └── speech_detector.py
├── utils/                  # Utility modules
│   ├── feature_extraction.py
│   ├── noise_profiling.py
│   └── audio_preprocessing.py
├── training/              # Training scripts
│   ├── train_non_speech.py
│   └── train_speech.py
├── inference/             # Real-time inference
│   └── realtime_detector.py
├── api/                   # API integration
│   └── alert_service.py
├── data/                  # Dataset directory
├── models/                # Saved models
├── config.yaml           # Configuration
└── requirements.txt      # Dependencies
```

## Usage

### Training Models
```bash
python training/train_non_speech.py
python training/train_speech.py
```

### Real-time Detection
```bash
python inference/realtime_detector.py
```

## Configuration
Edit `config.yaml` to customize model parameters, alert settings, and performance requirements.

## License
MIT License

