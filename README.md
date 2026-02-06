<<<<<<< HEAD
# 🚗 Smart Parking Spot Detection System

A state-of-the-art AI-powered parking spot detection system that uses multi-angle detection and advanced deduplication to provide accurate parking space analysis.

## ✨ Features

### 🔍 **Multi-Angle Detection**
- Detects parking spots from 4 different angles (0°, 90°, 180°, 270°)
- Combines results from all angles for maximum coverage
- Automatically removes duplicate detections using industry-standard NMS

### 📊 **Comprehensive Statistics**
- **Real-time counts**: Empty spaces, occupied spaces, total detections
- **Per-angle breakdown**: See how many spots were detected at each angle
- **Confidence scores**: Average confidence for each angle
- **Detection method tracking**: Shows whether single or multi-angle detection was used

### 🎨 **Professional UI**
- **Modern design**: Beautiful gradient backgrounds and smooth animations
- **Color-coded results**: Green boxes for empty spaces, red for occupied
- **Interactive controls**: Adjustable confidence threshold
- **Voice feedback**: Audio announcements of results
- **Responsive design**: Works on desktop and mobile devices

### 💾 **Export Capabilities**
- **CSV download**: Summary statistics in spreadsheet format
- **JSON download**: Complete detection data for further analysis
- **Image export**: High-quality annotated images

### ⚡ **Performance Optimizations**
- **Increased detection limits**: Up to 10,000 spots per image (vs. default 100)
- **Smart deduplication**: Removes overlapping detections
- **Image size warnings**: Alerts for large images that may slow processing
- **Error handling**: Robust error messages and recovery

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run the Application
```bash
python app.py
```

### Access the Web Interface
Open your browser and go to: `http://127.0.0.1:5000`

## 📖 How to Use

### 1. **Upload an Image**
- Drag and drop your parking lot image onto the upload zone
- Or click "Choose Image" to browse files
- Supported formats: JPG, PNG, BMP, etc.

### 2. **Configure Detection**
- **Confidence Threshold**: Adjust from 0.1 to 1.0 (default: 0.5)
  - Higher values = fewer but more confident detections
  - Lower values = more detections but may include false positives
- **Multi-Angle Detection**: Toggle on/off (recommended: ON)
  - ON: Detects from 4 angles for better coverage
  - OFF: Single angle detection (faster but less comprehensive)

### 3. **View Results**
- **Main Statistics**: Empty spaces, occupied spaces, total detections
- **Per-Angle Breakdown**: See detection counts for each rotation angle
- **Annotated Image**: Color-coded boxes showing detected spots
- **Detection Method**: Shows whether multi-angle detection was used

### 4. **Export Results**
- **Download CSV**: Summary statistics in spreadsheet format
- **Download JSON**: Complete detection data including coordinates and confidence scores

## 🔧 Technical Details

### Model Architecture
- **Base Model**: Faster R-CNN with ResNet-50 FPN v2 backbone
- **Custom Head**: Modified for parking spot classification (empty/occupied)
- **Detection Limits**: Increased to 10,000 spots per image
- **Deduplication**: Uses torchvision.ops.nms for robust duplicate removal

### Multi-Angle Processing
1. **Image Rotation**: Rotates image to 0°, 90°, 180°, 270°
2. **Detection**: Runs model on each rotated version
3. **Coordinate Transformation**: Maps detections back to original orientation
4. **Deduplication**: Removes overlapping detections across angles
5. **Visualization**: Shows final deduplicated results

### Performance Considerations
- **Image Size**: Large images (>2000px) may slow processing
- **Memory Usage**: Multi-angle detection uses more memory
- **Processing Time**: 4x longer than single-angle detection
- **Accuracy**: Significantly improved coverage and reliability

## 📊 Understanding Results

### Color Coding
- **🟢 Green Boxes**: Empty parking spaces
- **🔴 Red Boxes**: Occupied parking spaces
- **📝 Labels**: Confidence scores shown for empty spaces

### Statistics Explained
- **Empty Spaces**: Number of available parking spots
- **Occupied Spaces**: Number of occupied parking spots
- **Total Detections**: Combined count after deduplication
- **Per-Angle Stats**: Breakdown of detections from each rotation

### Confidence Scores
- **Range**: 0.0 to 1.0 (higher = more confident)
- **Threshold**: Minimum confidence for detection (adjustable)
- **Recommendation**: Start with 0.5, adjust based on results

## 🛠️ Configuration

### Model Settings
```python
MAX_DETECTIONS = 10000  # Maximum detections per image
NUM_CLASSES = 3         # Background + Empty + Occupied
DEVICE = 'cpu'          # Use 'cuda' for GPU acceleration
```

### Detection Parameters
- **IoU Threshold**: 0.5 (for deduplication)
- **Confidence Threshold**: 0.5 (adjustable in UI)
- **Multi-Angle**: Enabled by default

## 🐛 Troubleshooting

### Common Issues

**"Model not loaded" Error**
- Ensure `models/best_parking_detector.pth` exists
- Check that the model file is not corrupted
- Verify PyTorch and torchvision are installed

**Slow Processing**
- Reduce image size before uploading
- Lower confidence threshold for faster detection
- Disable multi-angle detection for speed

**No Detections**
- Lower confidence threshold
- Enable multi-angle detection
- Check image quality and lighting

**Memory Errors**
- Use smaller images
- Disable multi-angle detection
- Close other applications to free memory

### Performance Tips
1. **Image Size**: Keep images under 2000x2000 pixels
2. **Confidence**: Start with 0.5, adjust as needed
3. **Multi-Angle**: Enable for better accuracy, disable for speed
4. **Browser**: Use modern browsers (Chrome, Firefox, Safari)

## 📈 Advanced Usage

### API Endpoints
- `GET /config`: Get current model configuration
- `POST /predict`: Upload image and get detection results

### Customization
- Modify `MAX_DETECTIONS` for different detection limits
- Adjust IoU threshold in deduplication function
- Change confidence threshold for different sensitivity levels

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **PKLot Dataset**: For training data
- **PyTorch**: For the deep learning framework
- **Torchvision**: For pre-trained models and NMS implementation
- **Flask**: For the web framework
- **Matplotlib**: For visualization

---

**Made with ❤️ for smart parking solutions** 
=======
# Parking-Slots-detection-from-Arial-Footage-using-Deep-Learning
>>>>>>> 7f0f6fe2fd6391d916c8f8f41fdfdd350aec228e
