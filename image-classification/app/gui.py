"""GUI implementation using CustomTkinter for Image Classification application."""

import customtkinter as ctk
from customtkinter import CTkFrame, CTkLabel, CTkButton, CTkProgressBar, CTkScrollableFrame
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import os
from pathlib import Path

from app.classifier import ImageClassifier
from app.image_utils import ImageProcessor


class ImageClassificationApp(ctk.CTk):
    """Main application window using CustomTkinter."""
    
    def __init__(self):
        """Initialize the application."""
        super().__init__()
        
        # Configuration
        self.title("Image Classification - AI Powered")
        self.geometry("1180x760")
        self.minsize(980, 650)
        self.resizable(True, True)
        
        # Set theme
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # Initialize components
        self.classifier = ImageClassifier()
        self.image_processor = ImageProcessor()
        
        self.current_image_path = None
        self.current_image_array = None
        self.is_classifying = False
        
        # Get model path
        self.model_dir = Path(__file__).parent.parent / "model"
        self.model_path = self.model_dir / "image_classifier.keras"
        self.class_names_path = self.model_dir / "class_names.json"
        
        # Load the custom model when available, otherwise use the demo model.
        self.classifier.load_model(str(self.model_path), str(self.class_names_path))
        
        # Setup UI
        self.setup_ui()
        self.show_home_page()
    
    def setup_ui(self):
        """Setup the main UI structure with sidebar and main content area."""
        # Main container
        main_container = CTkFrame(self, fg_color="#121416", corner_radius=0)
        main_container.pack(fill="both", expand=True)
        
        # Sidebar
        self.sidebar = CTkFrame(main_container, width=224, fg_color="#0d0f10", corner_radius=0)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        
        # Sidebar title
        brand_label = CTkLabel(
            self.sidebar,
            text="VISION LAB",
            font=("Segoe UI", 20, "bold"),
            text_color="#55d36a"
        )
        brand_label.pack(pady=(30, 2), padx=22, anchor="w")

        brand_subtitle = CTkLabel(
            self.sidebar,
            text="IMAGE CLASSIFICATION",
            font=("Segoe UI", 10, "bold"),
            text_color="#69747b"
        )
        brand_subtitle.pack(padx=24, anchor="w")

        nav_label = CTkLabel(
            self.sidebar,
            text="WORKSPACE",
            font=("Segoe UI", 10, "bold"),
            text_color="#59636a"
        )
        nav_label.pack(pady=(54, 10), padx=24, anchor="w")
        
        # Sidebar buttons
        self.home_btn = CTkButton(
            self.sidebar,
            text="  Home",
            command=self.show_home_page,
            fg_color="#243329",
            hover_color="#304938",
            text_color="#e9f5eb",
            anchor="w",
            height=42,
            corner_radius=8
        )
        self.home_btn.pack(pady=5, padx=16, fill="x")
        
        self.classify_btn = CTkButton(
            self.sidebar,
            text="  Classify image",
            command=self.show_classify_page,
            fg_color="transparent",
            hover_color="#20282b",
            text_color="#c6d0d4",
            anchor="w",
            height=42,
            corner_radius=8
        )
        self.classify_btn.pack(pady=5, padx=16, fill="x")

        sidebar_footer = CTkFrame(self.sidebar, fg_color="#171b1d", corner_radius=8)
        sidebar_footer.pack(side="bottom", fill="x", padx=16, pady=20)
        CTkLabel(
            sidebar_footer,
            text="MODEL STATUS",
            font=("Segoe UI", 9, "bold"),
            text_color="#69747b"
        ).pack(anchor="w", padx=12, pady=(11, 2))
        self.model_status_label = CTkLabel(
            sidebar_footer,
            text="● Demo model ready" if self.classifier.demo_mode else "● Custom model ready",
            font=("Segoe UI", 11, "bold"),
            text_color="#e6c46a" if self.classifier.demo_mode else "#55d36a"
        )
        self.model_status_label.pack(anchor="w", padx=12, pady=(0, 11))
        
        # Main content area
        self.main_content = CTkFrame(main_container, fg_color="#121416", corner_radius=0)
        self.main_content.pack(side="right", fill="both", expand=True, padx=(28, 30), pady=(22, 26))

    def set_active_nav(self, active_button):
        """Update the selected sidebar item."""
        for button in (self.home_btn, self.classify_btn):
            button.configure(
                fg_color="#243329" if button is active_button else "transparent",
                text_color="#e9f5eb" if button is active_button else "#c6d0d4"
            )
    
    def clear_main_content(self):
        """Clear main content area."""
        for widget in self.main_content.winfo_children():
            widget.destroy()
    
    def show_home_page(self):
        """Display home page."""
        self.clear_main_content()
        self.set_active_nav(self.home_btn)
        
        # Title
        title = CTkLabel(
            self.main_content,
            text="Classify with confidence.",
            font=("Segoe UI", 34, "bold"),
            text_color="#eef3f0"
        )
        title.pack(pady=(72, 8))
        
        # Subtitle
        subtitle = CTkLabel(
            self.main_content,
            text="A focused workspace for identifying objects in your images.",
            font=("Segoe UI", 15),
            text_color="#89949a"
        )
        subtitle.pack(pady=(0, 34))
        
        # Description
        description = CTkLabel(
            self.main_content,
            text="Upload an image, review the top predictions, and see how confident the model is.\n"
                 "Powered by TensorFlow and MobileNetV2.",
            font=("Segoe UI", 13),
            text_color="#a8b1b5",
            justify="center"
        )
        description.pack(pady=(0, 28))
        
        # Start button
        start_btn = CTkButton(
            self.main_content,
            text="START CLASSIFICATION  →",
            command=self.show_classify_page,
            font=("Segoe UI", 13, "bold"),
            fg_color="#55b95b",
            hover_color="#469f4d",
            text_color="white",
            height=48,
            width=270,
            corner_radius=8
        )
        start_btn.pack(pady=(0, 46))
        
        # Info section
        info_frame = CTkFrame(self.main_content, fg_color="#1b2220", corner_radius=10)
        info_frame.pack(pady=0, padx=34, fill="x")
        
        info_text = CTkLabel(
            info_frame,
            text="WHAT YOU GET\n\n  Fast image analysis     •     Top 5 predictions     •     Confidence scores",
            font=("Segoe UI", 12),
            text_color="#c8d5cc",
            justify="left"
        )
        info_text.pack(pady=18, padx=22, anchor="w")
    
    def show_classify_page(self):
        """Display classification page."""
        self.clear_main_content()
        self.set_active_nav(self.classify_btn)
        
        # Title
        title = CTkLabel(
            self.main_content,
            text="Classify an image",
            font=("Segoe UI", 28, "bold"),
            text_color="#eef3f0"
        )
        title.pack(pady=(8, 2), anchor="w")

        page_hint = CTkLabel(
            self.main_content,
            text="Choose an image to inspect its most likely objects.",
            font=("Segoe UI", 12),
            text_color="#89949a"
        )
        page_hint.pack(anchor="w", pady=(0, 18))
        
        # Main container with two columns
        container = CTkFrame(self.main_content, fg_color="transparent")
        container.pack(fill="both", expand=True)
        
        # Left side - Image preview
        left_frame = CTkFrame(container, fg_color="transparent")
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 12))
        
        # Image display label
        image_label = CTkLabel(left_frame, text="IMAGE PREVIEW", text_color="#7e8a90", font=("Segoe UI", 10, "bold"))
        image_label.pack(pady=(0, 8), anchor="w")
        
        # Image preview frame
        self.image_preview_frame = CTkFrame(left_frame, fg_color="#1d2224", corner_radius=10, border_width=1, border_color="#293033")
        self.image_preview_frame.pack(fill="both", expand=True, pady=(0, 12))
        
        self.image_preview_label = CTkLabel(
            self.image_preview_frame,
            text="No image selected\n\nChoose a JPG, PNG, BMP, or WebP file",
            text_color="#68757b",
            font=("Segoe UI", 13)
        )
        self.image_preview_label.pack(fill="both", expand=True)
        
        # File selection button
        select_btn = CTkButton(
            left_frame,
            text="＋  BROWSE IMAGE",
            command=self.select_image,
            font=("Segoe UI", 12, "bold"),
            fg_color="#2b3538",
            hover_color="#38464a",
            text_color="white",
            height=44,
            corner_radius=8
        )
        select_btn.pack(pady=10, fill="x")
        
        # Right side - Classification results
        right_frame = CTkFrame(container, fg_color="transparent")
        right_frame.pack(side="right", fill="both", expand=True, padx=(12, 0))
        
        # Image info
        info_title = CTkLabel(right_frame, text="IMAGE DETAILS", text_color="#7e8a90", font=("Segoe UI", 10, "bold"))
        info_title.pack(pady=(0, 8), anchor="w")
        
        self.image_info_frame = CTkFrame(right_frame, fg_color="#1d2224", corner_radius=10)
        self.image_info_frame.pack(fill="x", pady=(0, 12))
        
        self.image_info_label = CTkLabel(
            self.image_info_frame,
            text="No image loaded",
            text_color="#666666",
            font=("Segoe UI", 11),
            justify="left"
        )
        self.image_info_label.pack(pady=15, padx=15)
        
        # Classify button
        classify_btn = CTkButton(
            right_frame,
            text="CLASSIFY IMAGE  →",
            command=self.classify_image,
            font=("Segoe UI", 12, "bold"),
            fg_color="#3b91d8",
            hover_color="#317bb8",
            text_color="white",
            height=44,
            corner_radius=8,
            state="disabled"
        )
        classify_btn.pack(pady=10, fill="x")
        self.classify_button = classify_btn
        
        # Progress bar
        self.progress_bar = CTkProgressBar(right_frame, mode="indeterminate")
        self.progress_bar.pack(pady=(0, 14), fill="x")
        self.progress_bar.set(0)
        
        # Results section
        results_title = CTkLabel(right_frame, text="PREDICTION RESULTS", text_color="#7e8a90", font=("Segoe UI", 10, "bold"))
        results_title.pack(pady=(0, 8), anchor="w")
        
        # Main prediction result
        self.prediction_frame = CTkFrame(right_frame, fg_color="#1b2b21", corner_radius=10, border_width=1, border_color="#31583c")
        self.prediction_frame.pack(fill="x", pady=(0, 12))
        
        self.prediction_label = CTkLabel(
            self.prediction_frame,
            text="No classification yet",
            text_color="#8b9b91",
            font=("Segoe UI", 12),
            justify="left"
        )
        self.prediction_label.pack(pady=20, padx=15)
        
        # Top predictions
        top_pred_title = CTkLabel(right_frame, text="TOP PREDICTIONS", text_color="#7e8a90", font=("Segoe UI", 10, "bold"))
        top_pred_title.pack(pady=(0, 8), anchor="w")
        
        self.top_predictions_frame = CTkScrollableFrame(right_frame, fg_color="#1d2224", label_text="", corner_radius=10)
        self.top_predictions_frame.pack(fill="both", expand=True, pady=0)
    
    def select_image(self):
        """Open file dialog to select image."""
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All Files", "*.*")
            ]
        )
        
        if file_path:
            if not self.image_processor.is_supported_format(file_path):
                messagebox.showerror("Error", "Unsupported image format")
                return
            
            self.current_image_path = file_path
            self.display_image_preview(file_path)
            self.classify_button.configure(state="normal")
    
    def display_image_preview(self, image_path):
        """Display selected image preview."""
        try:
            # Load and display image
            image = Image.open(image_path)
            
            # Resize for preview
            max_size = (300, 300)
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # Update preview
            self.image_preview_label.configure(image=photo, text="")
            self.image_preview_label.image = photo
            
            # Display image info
            info = self.image_processor.get_image_info(image_path)
            if info:
                info_text = (
                    f"File: {os.path.basename(image_path)}\n"
                    f"Size: {info['width']}x{info['height']} px\n"
                    f"File Size: {info['size_kb']} KB\n"
                    f"Format: {info['format']}"
                )
                self.image_info_label.configure(text=info_text, text_color="#cccccc")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {e}")
    
    def classify_image(self):
        """Perform image classification in a separate thread."""
        if not self.current_image_path:
            messagebox.showwarning("Warning", "Please select an image first")
            return
        
        if not self.classifier.is_model_loaded:
            messagebox.showerror("Error", "Model not loaded. Please ensure model files exist.")
            return
        
        # Disable button and show progress
        self.classify_button.configure(state="disabled")
        self.progress_bar.set(0)
        self.progress_bar.start()
        self.is_classifying = True
        
        # Run classification in separate thread
        thread = threading.Thread(target=self._classify_image_thread)
        thread.daemon = True
        thread.start()
    
    def _classify_image_thread(self):
        """Background thread for image classification."""
        try:
            # Preprocess image
            image_array, original_image = self.image_processor.preprocess_for_model(self.current_image_path)
            
            if image_array is None:
                self.progress_bar.stop()
                self.classify_button.configure(state="normal")
                messagebox.showerror("Error", "Failed to preprocess image")
                return
            
            self.current_image_array = image_array

            if self.classifier.demo_mode:
                image_array = (image_array * 2.0) - 1.0
            
            # Perform prediction
            result = self.classifier.predict(image_array)
            
            if result is None:
                self.progress_bar.stop()
                self.classify_button.configure(state="normal")
                messagebox.showerror("Error", "Classification failed")
                return
            
            # Get top predictions
            top_predictions = self.classifier.get_top_predictions(image_array, top_k=5)
            
            # Update UI in main thread
            self.after(0, self._update_prediction_results, result, top_predictions)
            
        except Exception as e:
            self.progress_bar.stop()
            self.classify_button.configure(state="normal")
            messagebox.showerror("Error", f"Classification error: {e}")
        finally:
            self.is_classifying = False
    
    def _update_prediction_results(self, result, top_predictions):
        """Update prediction results in UI."""
        try:
            # Update main prediction
            pred_text = (
                f"Class: {result['class_name'].upper()}\n\n"
                f"Confidence: {result['confidence_percent']:.2f}%"
            )
            self.prediction_label.configure(text=pred_text, text_color="#4CAF50")
            
            # Update top predictions
            for widget in self.top_predictions_frame.winfo_children():
                widget.destroy()
            
            if top_predictions:
                for i, pred in enumerate(top_predictions):
                    pred_item_frame = CTkFrame(self.top_predictions_frame, fg_color="#1a1a1a", corner_radius=5)
                    pred_item_frame.pack(fill="x", pady=5, padx=5)
                    
                    # Class name and confidence
                    pred_text = (
                        f"{i+1}. {pred['class_name']} - "
                        f"{pred['confidence_percent']:.2f}%"
                    )
                    pred_label = CTkLabel(
                        pred_item_frame,
                        text=pred_text,
                        text_color="#cccccc",
                        font=("Arial", 11),
                        justify="left"
                    )
                    pred_label.pack(anchor="w", padx=10, pady=5)
                    
                    # Progress bar
                    progress = CTkProgressBar(pred_item_frame, mode="determinate")
                    progress.set(pred['confidence'] / max(top_predictions[0]['confidence'], 1))
                    progress.pack(fill="x", padx=10, pady=5)
            
            self.progress_bar.stop()
            self.classify_button.configure(state="normal")
            
        except Exception as e:
            print(f"Error updating results: {e}")
            self.progress_bar.stop()
            self.classify_button.configure(state="normal")
    
def main():
    """Main entry point for the application."""
    app = ImageClassificationApp()
    app.mainloop()


if __name__ == "__main__":
    main()
