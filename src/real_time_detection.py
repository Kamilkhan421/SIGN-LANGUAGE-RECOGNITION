import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import mediapipe as mp
from datetime import datetime
import time

class RealTimeSignDetection:
    def __init__(self, model_path='models/sign_language_cnn.h5'):
        self.model = None
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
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
    
    def is_operational_time(self):
        """Check if current time is within operational hours (6 PM - 10 PM)"""
        current_hour = datetime.now().hour
        return 18 <= current_hour < 22  # 6 PM to 10 PM
    
    def preprocess_hand_region(self, image, hand_landmarks):
        """Extract and preprocess hand region from image"""
        try:
            # Get image dimensions
            h, w, _ = image.shape
            
            # Extract hand bounding box
            x_coords = [landmark.x for landmark in hand_landmarks.landmark]
            y_coords = [landmark.y for landmark in hand_landmarks.landmark]
            
            x_min, x_max = int(min(x_coords) * w), int(max(x_coords) * w)
            y_min, y_max = int(min(y_coords) * h), int(max(y_coords) * h)
            
            # Add padding
            padding = 20
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)
            
            # Extract hand region
            hand_region = image[y_min:y_max, x_min:x_max]
            
            if hand_region.size == 0:
                return None
            
            # Resize to model input size
            hand_region = cv2.resize(hand_region, (224, 224))
            
            # Normalize
            hand_region = hand_region.astype(np.float32) / 255.0
            
            # Add batch dimension
            hand_region = np.expand_dims(hand_region, axis=0)
            
            return hand_region, (x_min, y_min, x_max, y_max)
            
        except Exception as e:
            print(f"Error preprocessing hand region: {e}")
            return None, None
    
    def predict_sign(self, hand_region):
        """Predict sign language from hand region"""
        if self.model is None or hand_region is None:
            return None, 0.0
        
        try:
            # Make prediction
            predictions = self.model.predict(hand_region, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            
            return self.classes[predicted_class], confidence
            
        except Exception as e:
            print(f"Error making prediction: {e}")
            return None, 0.0
    
    def draw_landmarks_and_prediction(self, image, hand_landmarks, bbox, prediction, confidence):
        """Draw hand landmarks and prediction on image"""
        # Draw hand landmarks
        self.mp_drawing.draw_landmarks(
            image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
        )
        
        # Draw bounding box
        if bbox:
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        # Draw prediction
        if prediction and confidence > 0.5:
            text = f"{prediction}: {confidence:.2f}"
            cv2.putText(image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, (0, 255, 0), 2)
    
    def start_detection(self):
        """Start real-time sign language detection"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Starting real-time sign language detection...")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Check operational time
            if not self.is_operational_time():
                cv2.putText(frame, "System offline (6 PM - 10 PM only)", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f"Current time: {datetime.now().strftime('%H:%M:%S')}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process hand detection
                results = self.hands.process(rgb_frame)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Preprocess hand region
                        hand_region, bbox = self.preprocess_hand_region(frame, hand_landmarks)
                        
                        # Make prediction
                        prediction, confidence = self.predict_sign(hand_region)
                        
                        # Draw results
                        self.draw_landmarks_and_prediction(
                            frame, hand_landmarks, bbox, prediction, confidence
                        )
                
                # Show system status
                cv2.putText(frame, "System online", (10, frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('Sign Language Detection', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Clean up
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = RealTimeSignDetection()
    detector.start_detection()