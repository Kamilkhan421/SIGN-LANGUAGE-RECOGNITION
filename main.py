# main.py - Sign Language Detection System (Python 3.13 Compatible)
# Run this file to start the application

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import datetime
import threading
import time
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from typing import Optional, Tuple, Dict, Any
import warnings
import argparse
warnings.filterwarnings('ignore')

# Configure CustomTkinter
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class SignLanguageModel:
    """CNN model for sign language detection"""
    
    def __init__(self, num_classes: int = 10, input_shape: Tuple[int, int, int] = (224, 224, 3)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self.class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
        
    def build_model(self) -> keras.Model:
        """Build CNN architecture"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Global average pooling
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def generate_sample_data(self, samples_per_class: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Generate sample data for demonstration"""
        print("Generating sample training data...")
        X = []
        y = []
        
        for class_idx in range(self.num_classes):
            for sample_idx in range(samples_per_class):
                # Create more realistic hand gesture image
                img = self.create_synthetic_hand_image(class_idx, sample_idx)
                X.append(img)
                y.append(class_idx)
        
        return np.array(X), np.array(y)
    
    def create_synthetic_hand_image(self, class_idx: int, sample_idx: int) -> np.ndarray:
        """Create synthetic hand gesture image"""
        # Create base image with random background
        img = np.random.randint(200, 255, self.input_shape, dtype=np.uint8)
        
        # Create hand-like shape
        center_x, center_y = self.input_shape[1] // 2, self.input_shape[0] // 2
        
        # Add some variation based on sample index
        offset_x = (sample_idx % 20) - 10
        offset_y = (sample_idx % 15) - 7
        center_x += offset_x
        center_y += offset_y
        
        # Palm (circular region)
        palm_radius = 40 + class_idx * 3
        skin_color = [220 + np.random.randint(-20, 20), 
                      180 + np.random.randint(-20, 20), 
                      150 + np.random.randint(-20, 20)]
        
        for i in range(self.input_shape[0]):
            for j in range(self.input_shape[1]):
                if (i - center_y) ** 2 + (j - center_x) ** 2 < palm_radius ** 2:
                    img[i, j] = skin_color
        
        # Simulate different finger configurations for different classes
        finger_positions = [
            (-30, -40),  # Thumb
            (-15, -50),  # Index
            (0, -55),    # Middle
            (15, -50),   # Ring
            (30, -40),   # Pinky
        ]
        
        # Draw fingers based on class (simulate counting)
        active_fingers = class_idx + 1 if class_idx < 5 else 5
        for finger_idx in range(active_fingers):
            if finger_idx < len(finger_positions):
                fx_offset, fy_offset = finger_positions[finger_idx]
                self.draw_finger(img, center_x + fx_offset, center_y + fy_offset, skin_color)
        
        # Add some noise and variation
        if sample_idx % 3 == 0:
            # Add rotation
            angle = np.random.randint(-10, 11)
            center = (self.input_shape[1] // 2, self.input_shape[0] // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (self.input_shape[1], self.input_shape[0]))
        
        return img
    
    def draw_finger(self, img: np.ndarray, start_x: int, start_y: int, color: list):
        """Draw a finger on the image"""
        finger_length = 25
        finger_width = 8
        
        for t in range(finger_length):
            x = int(start_x + t * 0.3)
            y = int(start_y - t * 1.2)
            
            if 0 <= x < self.input_shape[1] and 0 <= y < self.input_shape[0]:
                # Draw finger with some width
                for dx in range(-finger_width//2, finger_width//2):
                    for dy in range(-finger_width//2, finger_width//2):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < self.input_shape[1] and 0 <= ny < self.input_shape[0]:
                            img[ny, nx] = color
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray, 
                   X_val: np.ndarray, y_val: np.ndarray, epochs: int = 20) -> keras.callbacks.History:
        """Train the CNN model"""
        if self.model is None:
            self.build_model()
        
        # Data preprocessing
        X_train = X_train.astype('float32') / 255.0
        X_val = X_val.astype('float32') / 255.0
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
            keras.callbacks.ModelCheckpoint('sign_language_model.h5', save_best_only=True)
        ]
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, image: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Make prediction on single image"""
        if self.model is None:
            raise ValueError("Model not loaded. Please train or load a model first.")
        
        # Preprocess image
        if image.shape != self.input_shape:
            image = cv2.resize(image, (self.input_shape[1], self.input_shape[0]))
        
        image = image.astype('float32') / 255.0
        image = np.expand_dims(image, axis=0)
        
        # Make prediction
        predictions = self.model.predict(image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        # Get all class probabilities
        class_probs = {self.class_names[i]: float(predictions[0][i]) 
                      for i in range(len(self.class_names))}
        
        return self.class_names[predicted_class_idx], float(confidence), class_probs
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
    
    def load_model(self, filepath: str):
        """Load pre-trained model"""
        if os.path.exists(filepath):
            try:
                self.model = keras.models.load_model(filepath)
                return True
            except Exception as e:
                print(f"Error loading model: {e}")
                return False
        return False

class SimpleHandDetector:
    """Simple hand detection using OpenCV (MediaPipe alternative)"""
    
    def __init__(self):
        # Create background subtractor
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.frame_count = 0
        
    def detect_hands(self, image: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
        """Simple hand detection using color and motion"""
        self.frame_count += 1
        original_image = image.copy()
        
        # Convert to HSV for skin color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Define skin color range in HSV
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create skin mask
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        hand_region = None
        hand_detected = False
        
        if contours:
            # Find the largest contour (assumed to be hand)
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            
            # Filter by minimum area
            if area > 5000:
                hand_detected = True
                
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                # Add padding
                padding = 20
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(image.shape[1] - x, w + 2 * padding)
                h = min(image.shape[0] - y, h + 2 * padding)
                
                # Extract hand region
                hand_region = original_image[y:y+h, x:x+w]
                
                # Draw bounding rectangle
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Draw contour
                cv2.drawContours(image, [largest_contour], -1, (255, 0, 0), 2)
                
                # Add text
                cv2.putText(image, "Hand Detected", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return image, hand_region, hand_detected

class TimeController:
    """Control system operation based on time constraints"""
    
    def __init__(self, start_hour: int = 18, end_hour: int = 22):
        self.start_hour = start_hour  # 6 PM
        self.end_hour = end_hour      # 10 PM
    
    def is_operational_time(self) -> bool:
        """Check if current time is within operational hours"""
        current_hour = datetime.datetime.now().hour
        return self.start_hour <= current_hour < self.end_hour
    
    def get_status_message(self) -> str:
        """Get current operational status message"""
        if self.is_operational_time():
            return "🟢 System Online"
        else:
            return "🔴 System Offline"
    
    def get_time_info(self) -> str:
        """Get formatted time information"""
        now = datetime.datetime.now()
        return f"Current Time: {now.strftime('%H:%M:%S')} | Operational: {self.start_hour:02d}:00 - {self.end_hour:02d}:00"

class SignLanguageGUI:
    """Main GUI application"""
    
    def __init__(self):
        self.root = ctk.CTk()
        self.root.title("Sign Language Detection System")
        self.root.geometry("1200x800")
        
        # Initialize components
        self.model = SignLanguageModel()
        self.hand_detector = SimpleHandDetector()
        self.time_controller = TimeController()
        
        # Video capture
        self.cap = None
        self.video_running = False
        self.video_thread = None
        
        # Current image for analysis
        self.current_image = None
        
        # Initialize and load model
        self._initialize_model()
        
        # Setup GUI
        self.setup_gui()
        
        # Start time update loop
        self.update_time_status()
    
    def _initialize_model(self):
        """Initialize or load the ML model"""
        model_path = "sign_language_model.h5"
        
        if not self.model.load_model(model_path):
            print("No pre-trained model found. Training new model...")
            self._train_new_model()
    
    def _train_new_model(self):
        """Train a new model with sample data"""
        try:
            print("Starting model training... This may take a few minutes.")
            
            # Generate sample data
            X, y = self.model.generate_sample_data(samples_per_class=100)
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            print(f"Training data shape: {X_train.shape}")
            print(f"Validation data shape: {X_val.shape}")
            
            # Build and train model
            self.model.build_model()
            history = self.model.train_model(X_train, y_train, X_val, y_val, epochs=15)
            
            # Save model
            self.model.save_model("sign_language_model.h5")
            print("Model training completed and saved!")
            
        except Exception as e:
            print(f"Error training model: {e}")
            messagebox.showerror("Error", f"Failed to train model: {e}")
    
    def setup_gui(self):
        """Setup the main GUI layout"""
        # Main container
        self.main_frame = ctk.CTkFrame(self.root)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Top status bar
        self.setup_status_bar()
        
        # Main content area
        self.content_frame = ctk.CTkFrame(self.main_frame)
        self.content_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left panel - Image upload and analysis
        self.setup_image_panel()
        
        # Right panel - Video detection
        self.setup_video_panel()
    
    def setup_status_bar(self):
        """Setup status bar with time and operational status"""
        self.status_frame = ctk.CTkFrame(self.main_frame)
        self.status_frame.pack(fill="x", padx=10, pady=(10, 5))
        
        # Status label
        self.status_label = ctk.CTkLabel(
            self.status_frame, 
            text="System Status",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.status_label.pack(side="left", padx=10, pady=10)
        
        # Time label
        self.time_label = ctk.CTkLabel(
            self.status_frame,
            text="Time Info",
            font=ctk.CTkFont(size=14)
        )
        self.time_label.pack(side="right", padx=10, pady=10)
    
    def setup_image_panel(self):
        """Setup left panel for image upload and analysis"""
        # Left panel frame
        self.image_frame = ctk.CTkFrame(self.content_frame)
        self.image_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))
        
        # Title
        title_label = ctk.CTkLabel(
            self.image_frame,
            text="📷 Image Analysis",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        title_label.pack(pady=10)
        
        # Upload button
        self.upload_btn = ctk.CTkButton(
            self.image_frame,
            text="📁 Upload Image",
            command=self.upload_image,
            height=40,
            font=ctk.CTkFont(size=14)
        )
        self.upload_btn.pack(pady=10)
        
        # Image display area
        self.image_display_frame = ctk.CTkFrame(self.image_frame)
        self.image_display_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.image_label = ctk.CTkLabel(
            self.image_display_frame,
            text="No image selected",
            font=ctk.CTkFont(size=14)
        )
        self.image_label.pack(expand=True)
        
        # Analyze button
        self.analyze_btn = ctk.CTkButton(
            self.image_frame,
            text="🔍 Analyze Image",
            command=self.analyze_image,
            height=40,
            font=ctk.CTkFont(size=14),
            state="disabled"
        )
        self.analyze_btn.pack(pady=10)
        
        # Results area
        self.results_frame = ctk.CTkScrollableFrame(self.image_frame)
        self.results_frame.pack(fill="x", padx=10, pady=10)
        
        self.results_label = ctk.CTkLabel(
            self.results_frame,
            text="Analysis results will appear here",
            font=ctk.CTkFont(size=12),
            justify="left"
        )
        self.results_label.pack(pady=10)
    
    def setup_video_panel(self):
        """Setup right panel for video detection"""
        # Right panel frame
        self.video_frame = ctk.CTkFrame(self.content_frame)
        self.video_frame.pack(side="right", fill="both", expand=True, padx=(5, 0))
        
        # Title
        title_label = ctk.CTkLabel(
            self.video_frame,
            text="🎥 Real-time Detection",
            font=ctk.CTkFont(size=18, weight="bold")
        )
        title_label.pack(pady=10)
        
        # Control buttons frame
        self.video_controls = ctk.CTkFrame(self.video_frame)
        self.video_controls.pack(fill="x", padx=10, pady=10)
        
        # Start video button
        self.start_video_btn = ctk.CTkButton(
            self.video_controls,
            text="▶️ Start Video",
            command=self.start_video,
            height=40,
            font=ctk.CTkFont(size=14)
        )
        self.start_video_btn.pack(side="left", padx=5)
        
        # Stop video button
        self.stop_video_btn = ctk.CTkButton(
            self.video_controls,
            text="⏹️ Stop Video",
            command=self.stop_video,
            height=40,
            font=ctk.CTkFont(size=14),
            state="disabled"
        )
        self.stop_video_btn.pack(side="right", padx=5)
        
        # Video display area
        self.video_display_frame = ctk.CTkFrame(self.video_frame)
        self.video_display_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        self.video_label = ctk.CTkLabel(
            self.video_display_frame,
            text="Video feed will appear here\n\nTip: Position your hand clearly\nagainst a plain background",
            font=ctk.CTkFont(size=14)
        )
        self.video_label.pack(expand=True)
        
        # Live prediction display
        self.prediction_frame = ctk.CTkFrame(self.video_frame)
        self.prediction_frame.pack(fill="x", padx=10, pady=10)
        
        self.prediction_label = ctk.CTkLabel(
            self.prediction_frame,
            text="Prediction: None",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.prediction_label.pack(pady=10)
        
        self.confidence_label = ctk.CTkLabel(
            self.prediction_frame,
            text="Confidence: 0%",
            font=ctk.CTkFont(size=14)
        )
        self.confidence_label.pack(pady=5)
    
    def update_time_status(self):
        """Update time and operational status"""
        # Update status
        status_text = self.time_controller.get_status_message()
        self.status_label.configure(text=status_text)
        
        # Update time
        time_text = self.time_controller.get_time_info()
        self.time_label.configure(text=time_text)
        
        # Update button states based on operational time
        is_operational = self.time_controller.is_operational_time()
        
        if not is_operational:
            self.upload_btn.configure(state="disabled")
            self.start_video_btn.configure(state="disabled")
            if self.video_running:
                self.stop_video()
        else:
            self.upload_btn.configure(state="normal")
            if not self.video_running:
                self.start_video_btn.configure(state="normal")
        
        # Schedule next update
        self.root.after(1000, self.update_time_status)
    
    def upload_image(self):
        """Handle image upload"""
        if not self.time_controller.is_operational_time():
            messagebox.showwarning("System Offline", "System is only operational from 6 PM to 10 PM")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select Sign Language Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Load and display image
                image = cv2.imread(file_path)
                if image is None:
                    messagebox.showerror("Error", "Could not load image. Please select a valid image file.")
                    return
                    
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Resize for display
                display_image = cv2.resize(image_rgb, (300, 300))
                
                # Convert to PhotoImage
                pil_image = Image.fromarray(display_image)
                photo = ImageTk.PhotoImage(pil_image)
                
                # Update display
                self.image_label.configure(image=photo, text="")
                self.image_label.image = photo  # Keep a reference
                
                # Store original image for analysis
                self.current_image = image
                
                # Enable analyze button
                self.analyze_btn.configure(state="normal")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
    
    def analyze_image(self):
        """Analyze uploaded image"""
        if self.current_image is None:
            messagebox.showwarning("No Image", "Please upload an image first")
            return
        
        if not self.time_controller.is_operational_time():
            messagebox.showwarning("System Offline", "System is only operational from 6 PM to 10 PM")
            return
        
        try:
            # Detect hands in image
            processed_image, hand_region, hand_detected = self.hand_detector.detect_hands(
                self.current_image.copy()
            )
            
            if not hand_detected:
                self.results_label.configure(text="❌ No hand detected in image\n\nTips:\n- Ensure good lighting\n- Use plain background\n- Position hand clearly in frame")
                return
            
            # Make prediction on hand region or full image
            prediction_image = hand_region if hand_region is not None else self.current_image
            prediction, confidence, class_probs = self.model.predict(prediction_image)
            
            # Format results
            results_text = f"🎯 Prediction: {prediction}\n"
            results_text += f"🎯 Confidence: {confidence:.2%}\n\n"
            results_text += "📊 Top 5 Predictions:\n"
            
            # Sort predictions by confidence
            sorted_probs = sorted(class_probs.items(), key=lambda x: x[1], reverse=True)
            
            for i, (class_name, prob) in enumerate(sorted_probs[:5]):
                results_text += f"{i+1}. {class_name}: {prob:.2%}\n"
            
            self.results_label.configure(text=results_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to analyze image: {e}")
    
    def start_video(self):
        """Start video capture and detection"""
        if not self.time_controller.is_operational_time():
            messagebox.showwarning("System Offline", "System is only operational from 6 PM to 10 PM")
            return
        
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                # Try different camera indices
                for i in range(1, 3):
                    self.cap = cv2.VideoCapture(i)
                    if self.cap.isOpened():
                        break
                else:
                    messagebox.showerror("Error", "Cannot access camera. Please check camera permissions and connections.")
                    return
            
            self.video_running = True
            self.start_video_btn.configure(state="disabled")
            self.stop_video_btn.configure(state="normal")
            
            # Start video processing thread
            self.video_thread = threading.Thread(target=self.process_video, daemon=True)
            self.video_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start video: {e}")
    
    def stop_video(self):
        """Stop video capture"""
        self.video_running = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.start_video_btn.configure(state="normal")
        self.stop_video_btn.configure(state="disabled")
        
        # Clear video display
        self.video_label.configure(image="", text="Video stopped")
        self.prediction_label.configure(text="Prediction: None")
        self.confidence_label.configure(text="Confidence: 0%")
    
    def process_video(self):
        """Process video frames for real-time detection"""
        prediction_interval = 5  # Predict every 5 frames for performance
        frame_count = 0
        
        while self.video_running and self.cap is not None:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                
                frame_count += 1
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Resize frame for better performance
                frame = cv2.resize(frame, (640, 480))
                
                # Detect hands
                processed_frame, hand_region, hand_detected = self.hand_detector.detect_hands(frame.copy())
                
                # Make prediction every few frames
                if hand_detected and hand_region is not None and frame_count % prediction_interval == 0:
                    try:
                        prediction, confidence, _ = self.model.predict(hand_region)
                        
                        # Update prediction labels in main thread
                        self.root.after(0, lambda: self.update_prediction_display(prediction, confidence))
                        
                        # Add prediction text to frame
                        cv2.putText(processed_frame, f"Prediction: {prediction}", 
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        cv2.putText(processed_frame, f"Confidence: {confidence:.2%}", 
                                  (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    except Exception as e:
                        print(f"Prediction error: {e}")
                
                # Convert frame for tkinter display
                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                frame_pil = frame_pil.resize((400, 300), Image.Resampling.LANCZOS)
                frame_photo = ImageTk.PhotoImage(frame_pil)
                
                # Update video display in main thread
                self.root.after(0, lambda photo=frame_photo: self.update_video_display(photo))
                
                # Control frame rate
                time.sleep(0.03)  # ~30 FPS
                
            except Exception as e:
                print(f"Video processing error: {e}")
                break
    
    def update_video_display(self, photo):
        """Update video display with new frame"""
        if hasattr(self, 'video_label') and self.video_running:
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo  # Keep reference
    
    def update_prediction_display(self, prediction: str, confidence: float):
        """Update prediction display labels"""
        if hasattr(self, 'prediction_label'):
            self.prediction_label.configure(text=f"Prediction: {prediction}")
        if hasattr(self, 'confidence_label'):
            self.confidence_label.configure(text=f"Confidence: {confidence:.2%}")
    
    def on_closing(self):
        """Handle application closing"""
        if self.video_running:
            self.stop_video()
        self.root.destroy()
    
    def run(self):
        """Start the GUI application"""
        # Handle window closing
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Start the main loop
        self.root.mainloop()

class ModelTrainingWindow:
    """Separate window for model training and evaluation"""
    
    def __init__(self, parent_model: SignLanguageModel):
        self.model = parent_model
        self.window = ctk.CTkToplevel()
        self.window.title("Model Training & Evaluation")
        self.window.geometry("800x600")
        
        self.setup_training_gui()
    
    def setup_training_gui(self):
        """Setup training interface"""
        # Title
        title_label = ctk.CTkLabel(
            self.window,
            text="🧠 Model Training & Evaluation",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        title_label.pack(pady=20)
        
        # Training controls
        controls_frame = ctk.CTkFrame(self.window)
        controls_frame.pack(fill="x", padx=20, pady=10)
        
        # Epochs setting
        epochs_label = ctk.CTkLabel(controls_frame, text="Training Epochs:")
        epochs_label.pack(side="left", padx=10)
        
        self.epochs_var = ctk.StringVar(value="20")
        epochs_entry = ctk.CTkEntry(controls_frame, textvariable=self.epochs_var, width=100)
        epochs_entry.pack(side="left", padx=10)
        
        # Train button
        train_btn = ctk.CTkButton(
            controls_frame,
            text="🚀 Start Training",
            command=self.start_training,
            height=40
        )
        train_btn.pack(side="right", padx=10)
        
        # Progress display
        self.progress_frame = ctk.CTkScrollableFrame(self.window)
        self.progress_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        self.progress_label = ctk.CTkLabel(
            self.progress_frame,
            text="Ready to train model. Click 'Start Training' to begin.",
            font=ctk.CTkFont(size=14),
            justify="left"
        )
        self.progress_label.pack(pady=10)
    
    def start_training(self):
        """Start model training in separate thread"""
        epochs = int(self.epochs_var.get())
        
        # Start training thread
        training_thread = threading.Thread(
            target=self.train_model_thread,
            args=(epochs,),
            daemon=True
        )
        training_thread.start()
    
    def train_model_thread(self, epochs: int):
        """Training thread function"""
        try:
            # Update progress
            self.window.after(0, lambda: self.update_progress("🔄 Generating training data..."))
            
            # Generate data
            X, y = self.model.generate_sample_data(samples_per_class=150)
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            self.window.after(0, lambda: self.update_progress(
                f"📊 Data prepared:\n"
                f"  Training samples: {len(X_train)}\n"
                f"  Validation samples: {len(X_val)}\n"
                f"  Classes: {self.model.num_classes}\n\n"
                f"🏗️ Building model architecture..."
            ))
            
            # Build model
            self.model.build_model()
            
            self.window.after(0, lambda: self.update_progress("🚀 Starting training..."))
            
            # Train model
            history = self.model.train_model(X_train, y_train, X_val, y_val, epochs=epochs)
            
            # Save model
            self.model.save_model("sign_language_model.h5")
            
            # Show results
            final_accuracy = history.history['val_accuracy'][-1]
            final_loss = history.history['val_loss'][-1]
            
            self.window.after(0, lambda: self.update_progress(
                f"✅ Training completed!\n\n"
                f"📈 Final Results:\n"
                f"  Validation Accuracy: {final_accuracy:.2%}\n"
                f"  Validation Loss: {final_loss:.4f}\n"
                f"  Model saved to: sign_language_model.h5\n\n"
                f"🎯 Model is ready for predictions!"
            ))
            
        except Exception as e:
            self.window.after(0, lambda: self.update_progress(f"❌ Training failed: {e}"))
    
    def update_progress(self, message: str):
        """Update progress display"""
        self.progress_label.configure(text=message)

def create_demo_images():
    """Create demo images for testing"""
    demo_dir = "demo_images"
    os.makedirs(demo_dir, exist_ok=True)
    
    model = SignLanguageModel()
    
    for class_idx in range(5):  # Create demo images for first 5 classes
        for sample_idx in range(3):
            # Generate demo image
            img = model.create_synthetic_hand_image(class_idx, sample_idx)
            
            # Save image
            filename = f"{demo_dir}/demo_{model.class_names[class_idx]}_{sample_idx + 1}.png"
            cv2.imwrite(filename, img)
    
    print(f"Demo images created in '{demo_dir}' directory")

def main():
    """Main application entry point"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Sign Language Detection System")
    parser.add_argument("--create-demo", action="store_true", 
                       help="Create demo images for testing")
    parser.add_argument("--start-time", type=int, default=18,
                       help="System start time (24-hour format, default: 18)")
    parser.add_argument("--end-time", type=int, default=22,
                       help="System end time (24-hour format, default: 22)")
    
    args = parser.parse_args()
    
    # Create demo images if requested
    if args.create_demo:
        create_demo_images()
        return
    
    # Check for required dependencies
    required_packages = [
        'tensorflow', 'opencv-python', 'customtkinter', 
        'pillow', 'scikit-learn', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Missing required packages:")
        print("Please install them using:")
        print(f"pip install {' '.join(missing_packages)}")
        return
    
    try:
        # Create and run the application
        print("🚀 Starting Sign Language Detection System...")
        print(f"⏰ Operational hours: {args.start_time:02d}:00 - {args.end_time:02d}:00")
        
        app = SignLanguageGUI()
        app.time_controller.start_hour = args.start_time
        app.time_controller.end_hour = args.end_time
        
        # Add menu for advanced features
        def open_training_window():
            ModelTrainingWindow(app.model)
        
        def show_about():
            about_text = """
Sign Language Detection System v1.0

Features:
• Real-time hand gesture recognition
• Image analysis with confidence scores
• CNN-based machine learning model
• Time-controlled operation (6 PM - 10 PM)
• Simple hand detection without MediaPipe

Supported gestures: A, B, C, D, E, F, G, H, I, J

Created with Python, TensorFlow, and CustomTkinter
            """
            messagebox.showinfo("About", about_text)
        
        def show_help():
            help_text = """
How to use:

IMAGE ANALYSIS:
1. Click 'Upload Image' to select an image file
2. Click 'Analyze Image' to detect sign language
3. View results with confidence scores

VIDEO DETECTION:
1. Click 'Start Video' to begin camera feed
2. Position your hand clearly against plain background
3. System will detect and classify gestures in real-time
4. Click 'Stop Video' when finished

TIPS:
• Ensure good lighting
• Use plain background
• Position hand clearly in frame
• System works best with contrasting colors

SYSTEM STATUS:
• Green: System online and operational
• Red: System offline (outside 6 PM - 10 PM hours)
            """
            messagebox.showinfo("Help", help_text)
        
        # Create menu
        menubar = tk.Menu(app.root)
        app.root.configure(menu=menubar)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Model Training", command=open_training_window)
        tools_menu.add_separator()
        tools_menu.add_command(label="Create Demo Images", command=create_demo_images)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="How to Use", command=show_help)
        help_menu.add_separator()
        help_menu.add_command(label="About", command=show_about)
        
        print("✅ Application loaded successfully!")
        print("💡 Use --create-demo flag to generate test images")
        
        app.run()
        
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        print("\nTroubleshooting:")
        print("1. Check if all required packages are installed")
        print("2. Ensure camera is available and not used by other applications")
        print("3. Run with --create-demo to test image generation")

if __name__ == "__main__":
    main()