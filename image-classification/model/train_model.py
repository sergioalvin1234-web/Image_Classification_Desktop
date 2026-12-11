"""Model training script using TensorFlow/Keras with transfer learning."""

import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# Configuration
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 50
VALIDATION_SPLIT = 0.2

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"
MODEL_DIR = Path(__file__).parent
MODEL_PATH = MODEL_DIR / "image_classifier.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


def get_class_names():
    """Extract class names from dataset directory structure."""
    if TRAIN_DIR.exists():
        classes = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])
        return classes
    elif VALIDATION_DIR.exists():
        classes = sorted([d.name for d in VALIDATION_DIR.iterdir() if d.is_dir()])
        return classes
    else:
        print("Error: No training or validation dataset found!")
        return []


def count_images(directory):
    """Count total images in a directory."""
    count = 0
    if not directory.exists():
        return count
    for class_dir in directory.iterdir():
        if class_dir.is_dir():
            count += len(list(class_dir.glob("*.*")))
    return count


def load_data():
    """Load and prepare training and validation data."""
    print("=" * 60)
    print("LOADING DATASET")
    print("=" * 60)
    
    # Get class names
    class_names = get_class_names()
    if not class_names:
        print("Error: No classes found in dataset!")
        return None, None, None
    
    num_classes = len(class_names)
    print(f"\nClasses found: {num_classes}")
    print(f"Class names: {class_names}")
    
    # Count images
    train_images = count_images(TRAIN_DIR)
    val_images = count_images(VALIDATION_DIR)
    
    print(f"\nTraining images: {train_images}")
    print(f"Validation images: {val_images}")
    print(f"Total images: {train_images + val_images}")
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest'
    )
    
    # Only rescaling for validation
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    
    # Load training data
    print("\nLoading training data...")
    if TRAIN_DIR.exists():
        train_generator = train_datagen.flow_from_directory(
            str(TRAIN_DIR),
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=True
        )
    else:
        print("Error: Training directory not found!")
        return None, None, None
    
    # Load validation data
    print("Loading validation data...")
    if VALIDATION_DIR.exists():
        val_generator = val_datagen.flow_from_directory(
            str(VALIDATION_DIR),
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
    else:
        print("Warning: Validation directory not found. Using training data for validation split.")
        val_generator = train_datagen.flow_from_directory(
            str(TRAIN_DIR),
            target_size=(IMG_HEIGHT, IMG_WIDTH),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
    
    return train_generator, val_generator, class_names


def create_model(num_classes):
    """Create model using transfer learning with MobileNetV2."""
    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)
    
    # Load pre-trained MobileNetV2
    print("\nLoading MobileNetV2 pre-trained model...")
    base_model = MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers
    print("Freezing base model layers...")
    base_model.trainable = False
    
    # Create new model
    print("Building classification head...")
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model, base_model


def compile_model(model):
    """Compile the model."""
    print("\nCompiling model...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("Model compiled successfully!")
    return model


def train_model(model, train_generator, val_generator, num_classes):
    """Train the model with callbacks."""
    print("\n" + "=" * 60)
    print("TRAINING MODEL")
    print("=" * 60)
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            str(MODEL_PATH),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )
    ]
    
    # Calculate steps
    steps_per_epoch = train_generator.samples // BATCH_SIZE
    validation_steps = val_generator.samples // BATCH_SIZE
    
    print(f"\nTraining Configuration:")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Steps per Epoch: {steps_per_epoch}")
    print(f"Validation Steps: {validation_steps}")
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=val_generator,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def save_class_names(class_names):
    """Save class names to JSON file."""
    print("\n" + "=" * 60)
    print("SAVING CLASS NAMES")
    print("=" * 60)
    
    class_names_dict = {str(i): name for i, name in enumerate(class_names)}
    
    with open(CLASS_NAMES_PATH, 'w') as f:
        json.dump(class_names, f, indent=2)
    
    print(f"Class names saved to: {CLASS_NAMES_PATH}")
    print(f"Total classes: {len(class_names)}")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")


def evaluate_model(model, val_generator):
    """Evaluate model on validation set."""
    print("\n" + "=" * 60)
    print("EVALUATING MODEL")
    print("=" * 60)
    
    print("\nEvaluating on validation set...")
    val_loss, val_accuracy = model.evaluate(val_generator)
    
    print(f"\nValidation Results:")
    print(f"Loss: {val_loss:.4f}")
    print(f"Accuracy: {val_accuracy * 100:.2f}%")
    
    return val_loss, val_accuracy


def main():
    """Main training function."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "IMAGE CLASSIFICATION - MODEL TRAINING".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "═" * 58 + "╝")
    print()
    
    # Check model directory
    if not MODEL_DIR.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_generator, val_generator, class_names = load_data()
    if train_generator is None:
        print("\nError: Failed to load data. Exiting.")
        return
    
    num_classes = len(class_names)
    
    # Create model
    model, base_model = create_model(num_classes)
    
    # Compile model
    model = compile_model(model)
    
    # Print model summary
    print("\nModel Architecture:")
    model.summary()
    
    # Train model
    history = train_model(model, train_generator, val_generator, num_classes)
    
    # Evaluate model
    val_loss, val_accuracy = evaluate_model(model, val_generator)
    
    # Save class names
    save_class_names(class_names)
    
    # Final summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Class names saved to: {CLASS_NAMES_PATH}")
    print(f"\nFinal Validation Accuracy: {val_accuracy * 100:.2f}%")
    print(f"Final Validation Loss: {val_loss:.4f}")
    print("\nYou can now use this model in the application!")
    print("Restart the application to load the new model.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
