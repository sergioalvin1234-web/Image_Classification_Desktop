# Image Classification - AI Powered Desktop Application

A modern desktop application for real-time image classification using deep learning. Built with CustomTkinter, TensorFlow, and MobileNetV2 for a sleek, professional interface.

## Features

✨ **Core Features**
- 🎯 Real-time image classification with high accuracy
- 🔍 Multiple prediction results with confidence scores
- 📊 Top 5 predictions display with visual indicators
- 🖼️ Beautiful image preview with metadata
- 🎨 Modern dark-themed GUI with CustomTkinter
- ⚡ Transfer learning with MobileNetV2 for optimal performance

✅ **Supported Image Formats**
- JPG / JPEG
- PNG
- BMP
- WebP

## Technology Stack

| Component | Technology |
|-----------|-----------|
| **GUI** | CustomTkinter 5.2+ |
| **Deep Learning** | TensorFlow/Keras 2.13+ |
| **Image Processing** | OpenCV 4.8+ |
| **Data Processing** | NumPy 1.24+, Pillow 10+ |
| **Visualization** | Matplotlib 3.8+ |
| **Language** | Python 3.8+ |

## Project Structure

```
image-classification/
│
├── main.py                          # Application entry point
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
│
├── app/                             # Application package
│   ├── __init__.py                 # Package initialization
│   ├── gui.py                      # CustomTkinter GUI implementation
│   ├── classifier.py               # ImageClassifier class for predictions
│   └── image_utils.py              # Image processing utilities
│
├── model/                           # Machine learning models
│   ├── train_model.py              # Model training script
│   ├── image_classifier.keras      # Trained model (created after training)
│   └── class_names.json            # Class names mapping (created after training)
│
├── dataset/                         # Training and validation datasets
│   ├── train/                      # Training images organized by class
│   │   ├── class_1/
│   │   │   ├── image1.jpg
│   │   │   ├── image2.jpg
│   │   │   └── ...
│   │   ├── class_2/
│   │   └── ...
│   │
│   └── validation/                 # Validation images organized by class
│       ├── class_1/
│       ├── class_2/
│       └── ...
│
└── assets/                          # Application assets
    ├── icon.png
    └── logo.png
```

## Installation

### Prerequisites

- **Python 3.8 or higher**
- **pip** (Python package manager)
- **Virtual Environment** (recommended)

### Step 1: Clone/Download Project

```bash
cd image-classification
```

### Step 2: Create Virtual Environment (Recommended)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `tensorflow` - Deep learning framework
- `customtkinter` - Modern GUI framework
- `opencv-python` - Image processing
- `numpy` - Numerical computing
- `pillow` - Image manipulation
- `matplotlib` - Visualization

### Step 4: Verify Installation

```bash
python -c "import tensorflow, customtkinter, cv2; print('All dependencies installed successfully!')"
```

## Dataset Preparation

### Dataset Organization

Organize your dataset in the `dataset/` folder with the following structure:

```
dataset/
├── train/
│   ├── class_1/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   ├── image3.jpg
│   │   └── ...
│   ├── class_2/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── class_n/
│
└── validation/
    ├── class_1/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    ├── class_2/
    └── class_n/
```

### Dataset Guidelines

1. **Minimum Requirements:**
   - At least 50-100 images per class for decent results
   - At least 2 classes
   - 80% training, 20% validation split

2. **Image Quality:**
   - Images should be clear and well-lit
   - Minimum resolution: 224x224 pixels
   - Supported formats: JPG, JPEG, PNG, BMP, WebP

3. **Class Naming:**
   - Use descriptive folder names (e.g., `cat`, `dog`, `bird`)
   - Use lowercase with underscores for multiple words (e.g., `sports_car`)
   - Avoid special characters in folder names

4. **Balanced Dataset:**
   - Try to have roughly equal number of images per class
   - Imbalanced datasets may bias predictions

### Example Dataset Structure for Cats/Dogs Classification

```
dataset/
├── train/
│   ├── cat/
│   │   ├── 001.jpg
│   │   ├── 002.jpg
│   │   └── ... (100+ images)
│   └── dog/
│       ├── 001.jpg
│       ├── 002.jpg
│       └── ... (100+ images)
│
└── validation/
    ├── cat/
    │   ├── 001.jpg
    │   └── ... (20+ images)
    └── dog/
        ├── 001.jpg
        └── ... (20+ images)
```

## Model Training

### Training from Scratch

1. **Prepare Your Dataset**
   - Organize images in `dataset/train/` and `dataset/validation/`
   - Ensure dataset follows the structure above

2. **Run Training Script**

```bash
python model/train_model.py
```

3. **Monitor Training**
   - Training progress will be displayed in terminal
   - Console shows: epoch, loss, accuracy
   - Model checkpoints are automatically saved

4. **What Gets Created**
   - `model/image_classifier.keras` - Trained model file
   - `model/class_names.json` - Class names mapping

### Training Parameters

Edit `model/train_model.py` to customize:

```python
IMG_HEIGHT = 224          # Image height
IMG_WIDTH = 224           # Image width
BATCH_SIZE = 32           # Batch size for training
EPOCHS = 50               # Maximum training epochs
VALIDATION_SPLIT = 0.2    # Validation split ratio
```

### Training Tips

- **First Time:** First training run takes longer (model download + initial setup)
- **GPU Support:** Install CUDA/cuDNN for GPU acceleration (much faster)
- **Early Stopping:** Training stops if validation loss doesn't improve for 5 epochs
- **Learning Rate:** Automatically reduces if validation loss plateaus
- **Data Augmentation:** Applied to training data (rotation, flip, zoom)

### Expected Training Time

- **CPU:** 30 minutes to 2 hours (depending on dataset size)
- **GPU:** 5-15 minutes
- **First run:** Add 5-10 minutes for TensorFlow initialization

## Running the Application

### Start Application

```bash
python main.py
```

The application will launch with a modern dark-themed interface.

### Application Walkthrough

#### 1. **Home Page**
- Welcome screen with application overview
- "START CLASSIFICATION" button to begin

#### 2. **Classification Page** 🖼️
- **Browse Image:** Click to select an image from your computer
- **Image Preview:** See selected image with metadata (size, format)
- **Classify Button:** Run the classification model
- **Results:**
  - Main prediction with confidence score
  - Top 5 predictions with confidence percentages
  - Visual progress bars for each prediction

#### 3. **Model Info** 🧠
- Model architecture details
- Input size and framework information
- Number of classes and complete class list
- Model status and file locations

#### 4. **Training** 📊
- Instructions for training a new model
- Dataset structure guide
- Training command reference

#### 5. **About** ℹ️
- Application information
- Features and technologies
- Usage guide and troubleshooting

## Usage Guide

### Basic Classification Workflow

1. **Launch Application**
   ```bash
   python main.py
   ```

2. **Navigate to Classification**
   - Click "🖼 Classify Image" in sidebar

3. **Select Image**
   - Click "BROWSE IMAGE" button
   - Choose an image from your computer
   - Preview will display

4. **Run Classification**
   - Click "CLASSIFY IMAGE" button
   - Wait for analysis (progress bar shows status)
   - Results display with confidence scores

5. **View Results**
   - Main prediction at top
   - Top 5 predictions below
   - Visual confidence indicators

### Tips for Best Results

1. **Image Quality**
   - Use clear, well-lit images
   - Ensure subject fills most of frame
   - Avoid blurry images

2. **Supported Objects**
   - Classification works best for objects in training dataset
   - Unknown objects may have low confidence
   - Complex scenes may have mixed predictions

3. **Confidence Scores**
   - Above 90%: High confidence (reliable)
   - 70-90%: Medium confidence (usually correct)
   - Below 70%: Low confidence (uncertain)

## Troubleshooting

### Problem: "Model not loaded"

**Cause:** Model files don't exist
**Solution:**
1. Ensure `model/image_classifier.keras` exists
2. Ensure `model/class_names.json` exists
3. Train a model: `python model/train_model.py`

### Problem: "Unsupported image format"

**Cause:** Image format not supported
**Solution:** Convert to: JPG, JPEG, PNG, BMP, or WebP

### Problem: "Failed to load image"

**Cause:** Image file is corrupted or inaccessible
**Solution:**
1. Try with a different image
2. Verify image file is not corrupted
3. Check file permissions

### Problem: Application crashes on startup

**Cause:** Missing dependencies
**Solution:**
```bash
pip install -r requirements.txt
```

### Problem: Training fails

**Cause:** Dataset not found or incorrectly organized
**Solution:**
1. Check dataset exists at `dataset/train/`
2. Verify folder structure matches requirements
3. Ensure images are in supported formats

### Problem: Slow classification

**Cause:** Using CPU (TensorFlow is initializing)
**Solution:**
- First prediction is slowest (model loading)
- Subsequent predictions are faster
- Install GPU support (CUDA/cuDNN) for speed

### Problem: Poor prediction accuracy

**Cause:** Insufficient or poor quality training data
**Solution:**
1. Collect more images (100+ per class minimum)
2. Use clear, well-lit images
3. Ensure balanced dataset (similar count per class)
4. Retrain the model

## Modifying the Application

### Changing Classes

1. **Retrain with new dataset:**
   ```bash
   python model/train_model.py
   ```

2. **Restart application:**
   ```bash
   python main.py
   ```

### Customizing GUI

Edit `app/gui.py`:

```python
# Colors
ctk.set_appearance_mode("dark")      # Change to "light" for light theme
ctk.set_default_color_theme("blue")  # Change to "green", "red", etc.

# Window size
self.geometry("1100x700")            # Change to desired dimensions
```

### Changing Input Image Size

Edit `app/image_utils.py`:

```python
self.target_size = (224, 224)  # Change to different size
```

Also update `model/train_model.py`:

```python
IMG_HEIGHT = 224   # Match above
IMG_WIDTH = 224    # Match above
```

## Performance Optimization

### GPU Acceleration

Install CUDA and cuDNN for ~10-50x faster training and prediction:

```bash
# Install GPU support
pip install tensorflow[and-cuda]
```

### Batch Processing

Modify batch size in `model/train_model.py`:

```python
BATCH_SIZE = 64  # Increase for faster training (needs more RAM)
```

### Memory Usage

For low-RAM systems:

```python
BATCH_SIZE = 16  # Decrease batch size
IMG_HEIGHT = 192 # Reduce image size
IMG_WIDTH = 192
```

## Advanced Usage

### Transfer Learning Details

The application uses **MobileNetV2** pre-trained on ImageNet:

1. **Base Model:** MobileNetV2 (frozen weights)
2. **Custom Head:** 256 → 128 → num_classes layers
3. **Training:** Only custom head is trained
4. **Benefit:** Requires less data, trains faster, better accuracy

### Data Augmentation

Training includes automatic augmentation:
- Rotation (±20°)
- Horizontal flip
- Zoom (20%)
- Width/height shift (20%)
- Brightness adjustment

### Model Callbacks

1. **EarlyStopping:** Stops if validation loss doesn't improve
2. **ModelCheckpoint:** Saves best model
3. **ReduceLROnPlateau:** Reduces learning rate if loss plateaus

## API Reference

### ImageClassifier

```python
from app.classifier import ImageClassifier

# Initialize
classifier = ImageClassifier()
classifier.load_model("model/image_classifier.keras", "model/class_names.json")

# Predict
result = classifier.predict(image_array)  # result['class_name'], result['confidence']

# Get top predictions
top_5 = classifier.get_top_predictions(image_array, top_k=5)

# Model info
info = classifier.get_model_info()
```

### ImageProcessor

```python
from app.image_utils import ImageProcessor

# Initialize
processor = ImageProcessor(target_size=(224, 224))

# Process image
image = processor.load_image("path/to/image.jpg")
resized = processor.resize_image(image)
normalized = processor.normalize_image(resized)
model_input, original = processor.preprocess_for_model("path/to/image.jpg")

# Get info
info = processor.get_image_info("path/to/image.jpg")
```

## Common Workflows

### Workflow 1: Train on Custom Dataset

```bash
# 1. Organize dataset in dataset/train and dataset/validation
# 2. Run training
python model/train_model.py

# 3. Wait for completion (check terminal)
# 4. Launch application
python main.py

# 5. Application automatically loads trained model
```

### Workflow 2: Batch Classification

Create `batch_classify.py`:

```python
from app.classifier import ImageClassifier
from app.image_utils import ImageProcessor
import os

classifier = ImageClassifier()
classifier.load_model("model/image_classifier.keras", "model/class_names.json")
processor = ImageProcessor()

image_dir = "path/to/images"
for img_file in os.listdir(image_dir):
    img_path = os.path.join(image_dir, img_file)
    image_array, _ = processor.preprocess_for_model(img_path)
    result = classifier.predict(image_array)
    print(f"{img_file}: {result['class_name']} ({result['confidence_percent']:.2f}%)")
```

Run:
```bash
python batch_classify.py
```

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|------------|
| **CPU** | Dual-core 2GHz | Quad-core 3GHz+ |
| **RAM** | 4 GB | 8 GB+ |
| **Storage** | 2 GB | 10 GB+ |
| **GPU** | Optional | NVIDIA CUDA 11.8+ |
| **Python** | 3.8 | 3.9+ |

## Uninstall

```bash
# Deactivate virtual environment
deactivate

# Delete virtual environment folder
rmdir venv
```

## Support

### Common Issues

1. **Import Error:** Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Model not found:** Ensure training dataset is properly organized

3. **GUI not responsive:** Check that model is being loaded in background

## Version History

**v1.0.0** (2024)
- Initial release
- CustomTkinter GUI
- TensorFlow/Keras integration
- MobileNetV2 transfer learning
- Real-time classification
- Training interface

## Future Enhancements

- [ ] Real-time webcam classification
- [ ] Batch processing from folder
- [ ] Model fine-tuning interface
- [ ] Export predictions to CSV
- [ ] Multi-model comparison
- [ ] Lightweight quantization
- [ ] Android/iOS deployment

## License

This project is open-source and available for educational and commercial use.

## Author

Created with ❤️ for Image Classification

---

**Last Updated:** 2024
**Python Version:** 3.8+
**License:** Open Source

For updates and support, visit the project repository.
