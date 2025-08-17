import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import mediapipe as mp
from PIL import Image
import matplotlib.pyplot as plt

class ImageSignDetection:
    def __init__(self, model_path='models/sign_language_cnn.h5'):
        self.model = None
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load the trained CNN model"""
        try:
            self.model = keras.models.load_model(model_path)
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
    
    def preprocess_image(self, image_path):
        """Load and preprocess image"""
        try:
            # Load image
            if isinstance(image_path, str):
                image = cv2.imread(image_path)
                if image is None:
                    raise ValueError(f"Could not load image from {image_path}")
            else:
                # Assume it's already a numpy array
                image = image_path
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            return image_rgb
            
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def extract_hand_region(self, image):
        """Extract hand region from image using MediaPipe"""
        try:
            # Process image with MediaPipe
            results = self.hands.process(image)
            
            if not results.multi_hand_landmarks:
                return None, None, None
            
            # Get first detected hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Get image dimensions
            h, w, _ = image.shape
            
            # Extract hand bounding box
            x_coords = [landmark.x for landmark in hand_landmarks.landmark]
            y_coords = [landmark.y for landmark in hand_landmarks.landmark]
            
            x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
            y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
            
            # Add padding
            padding = 30
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)
            
            # Extract hand region
            hand_region = image[y_min:y_max, x_min:x_max]
            
            if hand_region.size == 0:
                return None, None, None
            
            # Resize to model input size
            hand_region = cv2.resize(hand_region, (224, 224))
            
            return hand_region, hand_landmarks, (x_min, y_min, x_max, y_max)
            
        except Exception as e:
            print(f"Error extracting hand region: {e}")
            return None, None, None
    
    def predict_sign(self, hand_region):
        """Predict sign language from hand region"""
        if self.model is None or hand_region is None:
            return None, 0.0, None
        
        try:
            # Normalize and add batch dimension
            hand_region_normalized = hand_region.astype(np.float32) / 255.0
            hand_region_batch = np.expand_dims(hand_region_normalized, axis=0)
            
            # Make prediction
            predictions = self.model.predict(hand_region_batch, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            
            # Get all class probabilities
            class_probabilities = {
                self.classes[i]: float(predictions[0][i]) 
                for i in range(len(self.classes))
            }
            
            return self.classes[predicted_class], confidence, class_probabilities
            
        except Exception as e:
            print(f"Error making prediction: {e}")
            return None, 0.0, None
    
    def detect_from_image(self, image_path, show_result=True):
        """Detect sign language from uploaded image"""
        # Preprocess image
        image = self.preprocess_image(image_path)
        if image is None:
            return None
        
        # Extract hand region
        hand_region, hand_landmarks, bbox = self.extract_hand_region(image)
        
        if hand_region is None:
            print("No hand detected in the image")
            return {
                'success': False,
                'message': 'No hand detected in the image',
                'prediction': None,
                'confidence': 0.0
            }
        
        # Make prediction
        prediction, confidence, class_probabilities = self.predict_sign(hand_region)
        
        # Prepare result
        result = {
            'success': True,
            'prediction': prediction,
            'confidence': confidence,
            'class_probabilities': class_probabilities,
            'hand_region': hand_region,
            'original_image': image,
            'bbox': bbox
        }
        
        # Show result if requested
        if show_result:
            self.visualize_result(result)
        
        return result
    
    def visualize_result(self, result):
        """Visualize detection result"""
        if not result['success']:
            print(result['message'])
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image with bounding box
        original_image = result['original_image'].copy()
        if result['bbox']:
            x_min, y_min, x_max, y_max = result['bbox']
            cv2.rectangle(original_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
        
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image with Hand Detection')
        axes[0].axis('off')