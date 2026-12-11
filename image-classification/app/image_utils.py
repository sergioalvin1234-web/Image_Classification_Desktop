"""Image utility functions for preprocessing and handling images."""

import cv2
import numpy as np
from PIL import Image
import os


class ImageProcessor:
    """Handle image processing tasks including resizing, normalization, and format conversion."""
    
    def __init__(self, target_size=(224, 224)):
        """
        Initialize image processor.
        
        Args:
            target_size: Tuple of (height, width) for resizing images
        """
        self.target_size = target_size
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    def is_supported_format(self, file_path):
        """
        Check if file format is supported.
        
        Args:
            file_path: Path to the image file
            
        Returns:
            Boolean indicating if format is supported
        """
        _, ext = os.path.splitext(file_path)
        return ext.lower() in self.supported_formats
    
    def load_image(self, image_path):
        """
        Load image from file path.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Loaded image as numpy array or None if failed
        """
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
            
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        except Exception as e:
            print(f"Error loading image: {e}")
            return None
    
    def resize_image(self, image, size=None):
        """
        Resize image to target size.
        
        Args:
            image: Input image as numpy array
            size: Target size tuple (height, width), uses self.target_size if None
            
        Returns:
            Resized image
        """
        if size is None:
            size = self.target_size
        
        try:
            resized = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LANCZOS4)
            return resized
        except Exception as e:
            print(f"Error resizing image: {e}")
            return None
    
    def normalize_image(self, image):
        """
        Normalize image pixel values to [0, 1] range.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Normalized image
        """
        try:
            normalized = image.astype(np.float32) / 255.0
            return normalized
        except Exception as e:
            print(f"Error normalizing image: {e}")
            return None
    
    def preprocess_for_model(self, image_path):
        """
        Complete preprocessing pipeline for model inference.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image (4D array) and original image or (None, None) if failed
        """
        try:
            # Load original image
            original_image = self.load_image(image_path)
            if original_image is None:
                return None, None
            
            # Process image
            processed = self.resize_image(original_image)
            if processed is None:
                return None, original_image
            
            processed = self.normalize_image(processed)
            if processed is None:
                return None, original_image
            
            # Add batch dimension
            model_input = np.expand_dims(processed, axis=0)
            
            return model_input, original_image
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return None, None
    
    def get_image_info(self, image_path):
        """
        Get information about an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with image information
        """
        try:
            image = self.load_image(image_path)
            if image is None:
                return None
            
            height, width = image.shape[:2]
            file_size = os.path.getsize(image_path) / 1024  # KB
            
            return {
                'width': width,
                'height': height,
                'size_kb': round(file_size, 2),
                'format': os.path.splitext(image_path)[1].upper()
            }
        except Exception as e:
            print(f"Error getting image info: {e}")
            return None
    
    def convert_to_pil(self, image_array):
        """
        Convert numpy array to PIL Image.
        
        Args:
            image_array: Input image as numpy array
            
        Returns:
            PIL Image object
        """
        try:
            if image_array.dtype == np.float32 or image_array.dtype == np.float64:
                image_array = (image_array * 255).astype(np.uint8)
            
            pil_image = Image.fromarray(image_array.astype(np.uint8))
            return pil_image
        except Exception as e:
            print(f"Error converting to PIL: {e}")
            return None
    
    def apply_data_augmentation(self, image):
        """
        Apply data augmentation to image for training.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Augmented image
        """
        try:
            # Random rotation
            angle = np.random.randint(-15, 15)
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, matrix, (w, h))
            
            # Random horizontal flip
            if np.random.rand() > 0.5:
                image = cv2.flip(image, 1)
            
            # Random brightness adjustment
            brightness_factor = np.random.uniform(0.8, 1.2)
            image = np.uint8(cv2.convertScaleAbs(image, alpha=brightness_factor, beta=0))
            
            return image
        except Exception as e:
            print(f"Error applying augmentation: {e}")
            return image
