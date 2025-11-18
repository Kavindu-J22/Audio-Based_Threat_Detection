# Quick Start Guide

## Get Started in 5 Minutes

### Step 1: Install Dependencies (2 minutes)
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### Step 2: Test the System (1 minute)
```bash
# Run example demonstrations
python example_usage.py
```

This will show you:
- ✓ Non-speech threat detection model architecture
- ✓ Speech threat detection with keyword matching
- ✓ Alert service integration
- ✓ Complete detection pipeline

### Step 3: Prepare Your Data (varies)

#### Option A: Use Sample Data
Download sample datasets:
- **ESC-50**: https://github.com/karolpiczak/ESC-50
- **UrbanSound8K**: https://urbansounddataset.weebly.com/urbansound8k.html

#### Option B: Organize Your Own Data
```
data/
└── non_speech/
    ├── crying/
    ├── shouting/
    ├── screaming/
    ├── banging/
    ├── glass_breaking/
    └── normal/
```

Place audio files (WAV, MP3, FLAC) in respective folders.

### Step 4: Train Models (30-60 minutes)
```bash
# Train non-speech threat detector
python training/train_non_speech.py --data_dir ./data/non_speech

# Monitor training progress
tensorboard --logdir ./checkpoints/logs
```

### Step 5: Run Real-time Detection (ongoing)
```bash
# Start real-time detection
python inference/realtime_detector.py --non_speech_model ./models/saved/non_speech_detector.h5
```

## What You Get

### 1. Non-Speech Threat Detection Model
- **Architecture**: 1D-CNN + LSTM
- **Detects**: Crying, shouting, screaming, banging, glass breaking
- **Input**: MFCC features (40 coefficients)
- **Output**: Threat class + confidence score

### 2. Speech Threat Detection Model
- **Architecture**: Speech-to-Text + Keyword Detection
- **Languages**: English and Sinhala
- **Detects**: Threatening keywords, profanity
- **Output**: Transcription + threat analysis

### 3. Real-time Processing Pipeline
- Audio capture → Noise reduction → Feature extraction → Detection → Alert
- **Latency**: <3 seconds (optimized for edge devices)
- **Privacy**: Raw audio discarded after processing

### 4. Alert System
- REST API integration with Laravel dashboard
- Configurable severity levels
- Retry logic for failed alerts
- Cooldown periods to prevent spam

## Key Features

✅ **Edge-Optimized**: Runs on Raspberry Pi 4  
✅ **Privacy-Preserving**: No raw audio storage  
✅ **Real-time**: <3s detection latency  
✅ **Adaptive**: Noise profiling for varying environments  
✅ **Bilingual**: English and Sinhala support  
✅ **Scalable**: Easy deployment to multiple devices  

## Configuration

Edit `config.yaml` to customize:

```yaml
# Audio settings
audio:
  sample_rate: 16000
  chunk_duration: 3.0
  n_mfcc: 40

# Model settings
non_speech_model:
  classes: [crying, shouting, screaming, banging, glass_breaking, normal]
  confidence_threshold: 0.7

# Alert settings
alerts:
  api_endpoint: "http://localhost:8000/api/threats"
  alert_cooldown: 10
```

## Testing Individual Components

### Test Feature Extraction
```python
from utils.feature_extraction import AudioFeatureExtractor
import numpy as np

extractor = AudioFeatureExtractor({'sample_rate': 16000, 'n_mfcc': 40})
audio = np.random.randn(16000 * 3)  # 3 seconds
mfcc = extractor.extract_mfcc(audio)
print(f"MFCC shape: {mfcc.shape}")
```

### Test Speech Detection
```python
from models.speech_detector import SpeechThreatDetector

detector = SpeechThreatDetector({
    'languages': ['en'],
    'threat_keywords': {'english': ['kill', 'hurt', 'weapon']}
})

result = detector.detect_threats("I will hurt you", language='en')
print(result)
```

### Test Noise Profiling
```python
from utils.noise_profiling import AdaptiveNoiseProfiler
import numpy as np

profiler = AdaptiveNoiseProfiler({'sample_rate': 16000})
noise = np.random.randn(16000 * 10)  # 10 seconds of noise
profiler.update_noise_profile(noise)

audio = np.random.randn(16000 * 3)
clean_audio = profiler.reduce_noise(audio)
```

## Next Steps

1. **Collect Training Data**: Gather audio samples for each threat class
2. **Train Models**: Run training scripts with your data
3. **Evaluate Performance**: Test accuracy on validation set
4. **Deploy to Edge**: Transfer to Raspberry Pi or edge device
5. **Integrate Dashboard**: Connect to Laravel backend
6. **Monitor & Improve**: Collect feedback and retrain

## Troubleshooting

### "No module named 'tensorflow'"
```bash
pip install tensorflow==2.15.0
```

### "Audio device not found"
```bash
# List available devices
python -c "import pyaudio; p = pyaudio.PyAudio(); [print(i, p.get_device_info_by_index(i)['name']) for i in range(p.get_device_count())]"
```

### "Model file not found"
Make sure you've trained the model first:
```bash
python training/train_non_speech.py --data_dir ./data/non_speech
```

## Support

For detailed documentation, see:
- `README.md` - Project overview
- `SETUP_GUIDE.md` - Complete setup instructions
- `config.yaml` - Configuration reference

## Architecture Overview

```
Audio Input → Preprocessing → Feature Extraction → Models → Alert System
                ↓                    ↓                ↓           ↓
           Noise Reduction        MFCC          Non-Speech   Laravel API
                                Spectral         Speech
                                Features        Detection
```

Happy detecting! 🎯

