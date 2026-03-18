# Violence Detection System

A real-time violence detection system using deep learning (VideoMAE) with video processing and SMS alert capabilities.

## 📋 Project Structure

```
Violence-Detection/
├── Backend/
│   ├── detector.py           # Hugging Face VideoMAE-based violence detector
│   ├── sms_alert.py          # Twilio SMS alert module
│   ├── video_processing.py   # OpenCV video frame processor
│   ├── test_detector.py      # CLI test script
│   └── model/                # (Empty - model auto-downloaded from HF)
├── Frontend/
│   └── app.py                # Streamlit web dashboard
├── Videos/                   # Sample test videos
└── requirements.txt          # Python dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Twilio (for SMS alerts)

Set environment variables:
```bash
export TWILIO_ACCOUNT_SID="your_account_sid"
export TWILIO_AUTH_TOKEN="your_auth_token"
export TWILIO_PHONE_NUMBER="+1234567890"
export TEST_PHONE_NUMBER="+1987654321"  # Recipient number

### Requirements
- **Disk Space**: ~2GB for model download
- **GPU (optional)**: CUDA 11.8+ for faster processing
- **Bandwidth**: Initial model download (one-time)
- **Python**: 3.8 or higher
```

### 3. Model Setup

The system uses the **VideoMAE crime detector** model from Hugging Face:
- **Model**: `Nikeytas/videomae-crime-detector-ultra-v1`
- **Auto-download**: On first run, the model (~2GB) is automatically downloaded
- **Cached**: Subsequent runs use the cached version for faster startup
- **No configuration needed!**

### 4. Run Tests

**CLI Test:**
```bash
cd Backend
python test_detector.py ../Videos/test_video.mp4
```

**Streamlit Web Dashboard:**
```bash
cd Frontend
streamlit run app.py
```

## 📦 Module Documentation

### Backend/detector.py
- **ViolenceDetector**: Main detection class
- `preprocess_frames()`: Resizes frames to 224x224 and normalizes to [0,1]
- `predict_violence()`: Predicts violence score for 16-frame sequence
- Model expects input: `(batch=1, frames=16, height=224, width=224, channels=3)`

### Backend/sms_alert.py
- **SMSAlertManager**: Manages SMS alerts via Twilio
- `send_sms()`: Sends alert message (only once per session)
- Message: "⚠ Violence detected in CCTV feed!"
- Credentials from environment variables

### Backend/video_processing.py
- **VideoProcessor**: Handles video I/O and frame management
- `process_video()`: Generator yielding (frame, score) tuples
- Maintains sliding window of 16 frames
- Calls prediction function only when ready

### Backend/test_detector.py
- Validates entire pipeline
- Displays video with score overlay (Red: >0.75, Green: ≤0.75)
- Prints frame statistics and detection summary
- Press 'q' to exit

### Frontend/app.py
- Streamlit-based web dashboard
- Video upload and real-time processing
- Interactive Plotly graph of violence scores
- Dynamic alerts and SMS integration
- Configuration panel for threshold and playback speed

## ⚙️ Configuration

### Detection Threshold
- Default: 0.75
- Score > 0.75 triggers alerts
- Adjustable in Streamlit app

### Sliding Window
- Frame window size: 16 frames
- Predictions made after 16 frames collected
- Windows slide by 1 frame each iteration

## 📊 Output Metrics

- **Frame Index**: Sequential frame number
- **Violence Score**: Float (0.0 to 1.0)
- **Detection Status**: VIOLENCE DETECTED when score > 0.75
- **Summary Statistics**: Total frames, violence count, max/avg scores

## 🔔 Alert System

### SMS Alerts
- Triggered when violence score > 0.75
- Sent only once per session
- Requires Twilio credentials

### Visual Alerts
- Streamlit web app displays alert messages
- Red frame overlay when violence detected
- Real-time score updates

## 🛠️ Development Notes

### Model Integration
The `ViolenceDetector` class expects a TensorFlow .h5 model. Ensure:
1. Model accepts 5D tensor input `(1, 16, 224, 224, 3)`
2. Model outputs single float between 0-1
3. Model is compatible with TensorFlow 2.14.0

### Sliding Window Logic
- Frames are collected in a deque with maxlen=16
- When deque fills (16 frames), prediction is triggered
- Window slides by 1 frame as new frames are read
- Early frames (0-15) won't trigger predictions

### Error Handling
- Missing model file: Warning logged, requests return 0.0 score
- Missing SMS credentials: SMS disabled with warning
- Video read errors: Caught and reported per frame
- Graceful degradation for all failures

## 📝 Example Usage

### CLI Test
```python
from detector import initialize_detector, predict_violence
from video_processing import process_video
from sms_alert import initialize_sms, send_sms

# Initialize
initialize_detector()
initialize_sms()

# Process video
for frame, score in process_video("video.mp4", predict_violence):
    if score > 0.75:
        print(f"Violence detected! Score: {score}")
        send_sms("+1234567890")
```

### Web App
```bash
streamlit run Frontend/app.py
```
Then open browser and:
1. Upload a video file
2. Configure detection threshold
3. Enter phone number (optional)
4. Click "Start Detection"

## 🐛 Troubleshooting

### Model Not Loading
- Check internet connection (needed for first download)
- Verify disk space (~2GB available)
- Check Hugging Face authentication (usually not needed for public models)
- Try deleting cache: `rm -rf ~/.cache/huggingface/hub/`
- Check PyTorch/transformers installation: `python -c "import torch, transformers; print('OK')"`

### GPU Not Being Used
- Install CUDA-enabled PyTorch: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`
- Verify GPU access: `python -c "import torch; print(torch.cuda.is_available())"`

### SMS Not Sending
- Verify Twilio credentials are set
- Check phone numbers include country code (+1, +44, etc.)
- Ensure account has credits

### Video Processing Issues
- Check video format is supported (.mp4, .avi, .mov, .mkv)
- Verify video file permissions
- Check sufficient disk space for temporary files

## 📄 Requirements

- **Python 3.8+**
- **TensorFlow 2.14.0**: Deep learning framework
- **OpenCV 4.8.1**: Video processing
- **Streamlit 1.28.0**: Web dashboard
- **Plotly 5.17.0**: Interactive graphs
- **Twilio 8.10.0**: SMS alerts
- **NumPy 1.24.3**: Numerical operations

## 📜 License

Specify your license here.

## 👥 Support

For issues or questions, please create an issue or contact the development team.
