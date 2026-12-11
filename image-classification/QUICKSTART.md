# Quick Start Guide - Image Classification Application

## ⚡ 60-Second Setup

### Windows

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Prepare your dataset in dataset/train and dataset/validation
#    Skip to step 4 if using example pre-trained model

# 4. Run application
python main.py
```

### macOS/Linux

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Prepare your dataset

# 4. Run application
python main.py
```

---

## 🎯 First Time Usage

1. **Launch the app:** `python main.py`
2. **Go to Classification tab:** Click "🖼 Classify Image"
3. **Select an image:** Click "BROWSE IMAGE"
4. **Classify:** Click "CLASSIFY IMAGE"
5. **View results:** See prediction and confidence score

---

## 📚 Training Your Own Model

### Step 1: Prepare Dataset

Create folder structure:
```
dataset/
├── train/
│   ├── class_1/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ... (100+ images)
│   └── class_2/
│       ├── image1.jpg
│       └── ... (100+ images)
└── validation/
    ├── class_1/
    │   ├── image1.jpg
    │   └── ... (20+ images)
    └── class_2/
        ├── image1.jpg
        └── ... (20+ images)
```

### Step 2: Train Model

```bash
python model/train_model.py
```

Wait for training to complete (see progress in terminal)

### Step 3: Use New Model

```bash
python main.py
```

Application automatically loads your trained model!

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| "Module not found" | Run: `pip install -r requirements.txt` |
| "Model not loaded" | Train a model: `python model/train_model.py` |
| "Unsupported format" | Use: JPG, JPEG, PNG, BMP, or WebP |
| Application slow | First run is slow. Restart for faster subsequent runs. |

---

## 📁 File Structure

```
image-classification/
├── main.py                    ← Start here!
├── requirements.txt           ← Dependencies
├── README.md                  ← Full documentation
├── app/
│   ├── gui.py                ← Application interface
│   ├── classifier.py         ← Prediction model
│   └── image_utils.py        ← Image processing
├── model/
│   └── train_model.py        ← Training script
└── dataset/                  ← Your datasets
    ├── train/
    └── validation/
```

---

## 💡 Tips

- **GPU Training:** Install CUDA for 10-50x faster training
- **More Data:** More images = better accuracy
- **Balanced Dataset:** Similar number of images per class
- **Quality Over Quantity:** Clear images matter more than count

---

## ❓ Need Help?

1. Check README.md for detailed documentation
2. See troubleshooting section in README
3. Check console output for error messages

---

## 🚀 Next Steps

1. ✅ Install dependencies (done in setup)
2. ✅ Run application
3. 📊 Prepare your dataset
4. 🧠 Train your model
5. 🎯 Classify images!

Good luck! 🎉
