"""Image classifier using TensorFlow/Keras model."""

import numpy as np
import json
import os
from pathlib import Path


class ImageClassifier:
    """Handle image classification using pre-trained TensorFlow model."""
    
    def __init__(self, model_path=None, class_names_path=None):
        """
        Initialize the image classifier.
        
        Args:
            model_path: Path to the saved model file (.keras)
            class_names_path: Path to the class names JSON file
        """
        self.model = None
        self.class_names = []
        self.is_model_loaded = False
        self.model_path = model_path
        self.class_names_path = class_names_path
        self.demo_mode = False
        
        if model_path and class_names_path:
            self.load_model(model_path, class_names_path)
    
    def load_model(self, model_path, class_names_path):
        """
        Load pre-trained model and class names.
        
        Args:
            model_path: Path to the saved model file
            class_names_path: Path to the class names JSON file
            
        Returns:
            Boolean indicating success
        """
        try:
            # Import TensorFlow here to avoid loading if not needed
            import tensorflow as tf
            
            if not os.path.exists(model_path) or not os.path.exists(class_names_path):
                print("Custom model files not found. Loading ImageNet demo model...")
                self.model = tf.keras.applications.MobileNetV2(
                    weights="imagenet"
                )
                self.model_path = "MobileNetV2 ImageNet demo"
                self.class_names_path = None
                self.class_names = []
                self.demo_mode = True
                self.is_model_loaded = True
                return True
            
            # Load model
            self.model = tf.keras.models.load_model(model_path)
            self.model_path = model_path
            
            # Load class names
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
            
            self.class_names_path = class_names_path
            self.demo_mode = False
            self.is_model_loaded = True
            print(f"Model loaded successfully from {model_path}")
            return True
            
        except ImportError:
            print("Error: TensorFlow is not installed")
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            self.is_model_loaded = False
            return False
    
    def predict(self, image_array):
        """
        Perform prediction on image.
        
        Args:
            image_array: Input image as numpy array (should be preprocessed 4D array)
            
        Returns:
            Dictionary with prediction results or None if failed
        """
        try:
            if not self.is_model_loaded:
                print("Model not loaded. Please load model first.")
                return None
            
            if image_array is None:
                print("Invalid image array")
                return None
            
            # Ensure input is 4D
            if len(image_array.shape) == 3:
                image_array = np.expand_dims(image_array, axis=0)
            
            # Make prediction
            predictions = self.model.predict(image_array, verbose=0)
            
            # Get top prediction
            top_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][top_idx])
            
            if self.demo_mode:
                from tensorflow.keras.applications.mobilenet_v2 import decode_predictions
                decoded = decode_predictions(predictions, top=1)[0][0]
                class_name = decoded[1].replace('_', ' ')
            else:
                class_name = self.class_names[top_idx]

            result = {
                'class_name': class_name,
                'confidence': confidence,
                'confidence_percent': confidence * 100,
                'all_predictions': predictions[0].tolist()
            }
            
            return result
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None
    
    def get_top_predictions(self, image_array, top_k=5):
        """
        Get top K predictions.
        
        Args:
            image_array: Input image as numpy array (preprocessed 4D array)
            top_k: Number of top predictions to return
            
        Returns:
            List of tuples (class_name, confidence) or None if failed
        """
        try:
            if not self.is_model_loaded:
                print("Model not loaded")
                return None
            
            # Ensure input is 4D
            if len(image_array.shape) == 3:
                image_array = np.expand_dims(image_array, axis=0)
            
            # Make prediction
            predictions = self.model.predict(image_array, verbose=0)
            pred_array = predictions[0]
            
            if self.demo_mode:
                from tensorflow.keras.applications.mobilenet_v2 import decode_predictions
                decoded = decode_predictions(predictions, top=top_k)[0]
                return [
                    {
                        'class_name': label.replace('_', ' '),
                        'confidence': float(score),
                        'confidence_percent': float(score) * 100
                    }
                    for _, label, score in decoded
                ]

            # Get top K indices
            top_indices = np.argsort(pred_array)[::-1][:top_k]
            
            # Create result list
            top_predictions = []
            for idx in top_indices:
                if idx < len(self.class_names):
                    class_name = self.class_names[idx]
                    confidence = float(pred_array[idx])
                    top_predictions.append({
                        'class_name': class_name,
                        'confidence': confidence,
                        'confidence_percent': confidence * 100
                    })
            
            return top_predictions
            
        except Exception as e:
            print(f"Error getting top predictions: {e}")
            return None
    
    def get_model_info(self):
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        info = {
            'is_loaded': self.is_model_loaded,
            'model_path': self.model_path,
            'class_names_path': self.class_names_path,
            'num_classes': len(self.class_names),
            'class_names': self.class_names
        }
        
        if self.is_model_loaded and self.model:
            try:
                info['input_shape'] = self.model.input_shape
                info['output_shape'] = self.model.output_shape
                info['total_params'] = self.model.count_params()
            except:
                pass
        
        return info
    
    def get_class_names(self):
        """Get list of class names."""
        return self.class_names.copy() if self.class_names else []
    
    def get_num_classes(self):
        """Get number of classes."""
        return len(self.class_names)
