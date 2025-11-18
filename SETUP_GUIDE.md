# Smart School Audio-Based Threat Detection System - Setup Guide

## Overview
This guide will help you set up and deploy the audio threat detection system.

## Prerequisites

### Hardware Requirements
- **Edge Device**: Raspberry Pi 4 (4GB RAM) or similar
- **Microphone**: USB microphone or I2S MEMS microphone
- **Storage**: Minimum 8GB SD card
- **Network**: WiFi or Ethernet connection

### Software Requirements
- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

## Installation Steps

### 1. Clone Repository
```bash
cd /path/to/workspace
# Repository already exists at: f:\UD Researchs\Audio-Based_Threat_Detection
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory:
```bash
API_KEY=your_laravel_api_key_here
API_ENDPOINT=http://your-laravel-server.com/api/threats
```

### 5. Configure System
Edit `config.yaml` to match your requirements:
- Audio settings (sample rate, chunk duration)
- Model parameters
- Alert endpoints
- Performance requirements

## Data Preparation

### Non-Speech Threat Detection Dataset

Organize your audio dataset in the following structure:
```
data/
├── non_speech/
│   ├── crying/
│   │   ├── sample1.wav
│   │   ├── sample2.wav
│   │   └── ...
│   ├── shouting/
│   │   └── ...
│   ├── screaming/
│   │   └── ...
│   ├── banging/
│   │   └── ...
│   ├── glass_breaking/
│   │   └── ...
│   └── normal/
│       └── ...
```

### Recommended Datasets
1. **ESC-50**: Environmental Sound Classification
2. **UrbanSound8K**: Urban sound events
3. **AudioSet**: Google's large-scale audio dataset
4. **FSD50K**: Freesound Dataset 50K

### Data Requirements
- **Format**: WAV, MP3, or FLAC
- **Sample Rate**: 16kHz (will be resampled automatically)
- **Duration**: 1-10 seconds per sample
- **Minimum Samples**: 100+ per class (more is better)

## Training Models

### Train Non-Speech Detector
```bash
python training/train_non_speech.py --data_dir ./data/non_speech --output_dir ./models/saved
```

### Monitor Training
```bash
tensorboard --logdir ./checkpoints/logs
```

## Testing

### Test with Example Script
```bash
python example_usage.py
```

### Test Real-time Detection
```bash
python inference/realtime_detector.py --non_speech_model ./models/saved/non_speech_detector.h5
```

## Laravel Dashboard Integration

### 1. Set Up Laravel Backend

Create API endpoint in Laravel:
```php
// routes/api.php
Route::middleware('auth:sanctum')->group(function () {
    Route::post('/threats', [ThreatController::class, 'store']);
    Route::get('/threats', [ThreatController::class, 'index']);
});
```

### 2. Create Threat Model
```bash
php artisan make:model Threat -m
```

### 3. Database Migration
```php
// database/migrations/xxxx_create_threats_table.php
Schema::create('threats', function (Blueprint $table) {
    $table->id();
    $table->timestamp('detected_at');
    $table->string('threat_type');
    $table->float('confidence');
    $table->string('severity');
    $table->string('location')->nullable();
    $table->string('device_id');
    $table->json('details')->nullable();
    $table->timestamps();
});
```

### 4. Run Migration
```bash
php artisan migrate
```

## Edge Deployment

### Optimize Models for Edge
```python
from models.non_speech_detector import NonSpeechThreatDetector

detector = NonSpeechThreatDetector(config)
detector.load_model('models/saved/non_speech_detector.h5')
detector.export_to_tflite('models/saved/non_speech_detector.tflite', quantize=True)
```

### Deploy to Raspberry Pi
```bash
# Copy files to Raspberry Pi
scp -r . pi@raspberrypi.local:/home/pi/threat_detection/

# SSH into Raspberry Pi
ssh pi@raspberrypi.local

# Install dependencies
cd /home/pi/threat_detection
pip3 install -r requirements.txt

# Run detection
python3 inference/realtime_detector.py
```

### Auto-start on Boot
Create systemd service:
```bash
sudo nano /etc/systemd/system/threat-detection.service
```

Add:
```ini
[Unit]
Description=Audio Threat Detection Service
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/threat_detection
ExecStart=/usr/bin/python3 /home/pi/threat_detection/inference/realtime_detector.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable service:
```bash
sudo systemctl enable threat-detection.service
sudo systemctl start threat-detection.service
```

## Troubleshooting

### Audio Input Issues
```bash
# List audio devices
python -c "import pyaudio; p = pyaudio.PyAudio(); [print(p.get_device_info_by_index(i)) for i in range(p.get_device_count())]"
```

### Model Loading Errors
- Ensure TensorFlow version matches training environment
- Check model file paths in config.yaml

### API Connection Issues
- Verify Laravel server is running
- Check API_KEY in .env file
- Test endpoint with curl:
```bash
curl -X POST http://your-server.com/api/threats \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"threat_type":"test","confidence":0.9}'
```

## Performance Optimization

### Reduce Latency
1. Use TFLite quantized models
2. Reduce chunk duration (trade-off with accuracy)
3. Use edge TPU if available
4. Optimize feature extraction

### Improve Accuracy
1. Collect more training data
2. Apply data augmentation
3. Fine-tune model hyperparameters
4. Use ensemble methods

## Next Steps
1. Collect and prepare training data
2. Train both models
3. Test in controlled environment
4. Deploy to edge devices
5. Integrate with Laravel dashboard
6. Monitor and iterate

