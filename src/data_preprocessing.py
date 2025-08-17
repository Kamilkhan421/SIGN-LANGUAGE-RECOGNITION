import os
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import albumentations as A
from PIL import Image
import matplotlib.pyplot as plt

class SignLanguageDataPreprocessor:
    def __init__(self, data_dir, img_size=(224, 224)):
        self.data_dir = data_dir
        self.img_size = img_size
        self.label_encoder = LabelEncoder()
        self.augmentation = self._get_augmentation()
        
    def _get_augmentation(self):
        """Define data augmentation pipeline"""
        return A.Compose([
            A.Rotate(limit=15, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),
            A.ElasticTransform(p=0.2),
            A.GridDistortion(p=0.2),
            A.OpticalDistortion(distort_limit=0.1, p=0.2)
        ])
    
    def load_and_preprocess_data(self, apply_augmentation=True):
        """Load and preprocess sign language dataset"""
        images = []
        labels = []
        
        # Define sign language classes (A-J for demonstration)
        classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
        
        print("Loading and preprocessing data...")
        
        for class_name in classes:
            class_path = os.path.join(self.data_dir, class_name)
            if not os.path.exists(class_path):
                print(f"Warning: Class directory {class_name} not found. Creating sample data...")
                self._create_sample_data(class_path, class_name)
            
            # Load images from class directory
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_path, img_file)
                    
                    # Load and preprocess image
                    image = self._load_and_preprocess_image(img_path)
                    if image is not None:
                        images.append(image)
                        labels.append(class_name)
                        
                        # Apply augmentation if enabled
                        if apply_augmentation:
                            aug_images = self._apply_augmentation(image, num_augmentations=3)
                            for aug_img in aug_images:
                                images.append(aug_img)
                                labels.append(class_name)
        
        # Convert to numpy arrays
        X = np.array(images, dtype=np.float32) / 255.0
        y = self.label_encoder.fit_transform(labels)
        
        print(f"Dataset loaded: {len(X)} images, {len(classes)} classes")
        return X, y, classes
    
    def _load_and_preprocess_image(self, img_path):
        """Load and preprocess individual image"""
        try:
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                return None
                
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, self.img_size)
            
            return img
        except Exception as e:
            print(f"Error processing image {img_path}: {e}")
            return None
    
    def _apply_augmentation(self, image, num_augmentations=3):
        """Apply data augmentation to image"""
        augmented_images = []
        
        for _ in range(num_augmentations):
            augmented = self.augmentation(image=image)
            augmented_images.append(augmented['image'])
        
        return augmented_images
    
    def _create_sample_data(self, class_path, class_name):
        """Create sample data for demonstration (replace with real data collection)"""
        os.makedirs(class_path, exist_ok=True)
        
        # Create simple colored rectangles as sample data
        colors = {
            'A': (255, 0, 0), 'B': (0, 255, 0), 'C': (0, 0, 255),
            'D': (255, 255, 0), 'E': (255, 0, 255), 'F': (0, 255, 255),
            'G': (128, 0, 128), 'H': (255, 165, 0), 'I': (128, 128, 128),
            'J': (255, 192, 203)
        }
        
        color = colors.get(class_name, (128, 128, 128))
        
        for i in range(50):  # Create 50 sample images per class
            img = np.full((224, 224, 3), color, dtype=np.uint8)
            
            # Add some random noise for variety
            noise = np.random.randint(-30, 30, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Add random shapes
            center = (np.random.randint(50, 174), np.random.randint(50, 174))
            radius = np.random.randint(20, 40)
            cv2.circle(img, center, radius, (255, 255, 255), -1)
            
            # Save image
            img_path = os.path.join(class_path, f"{class_name}_{i:03d}.jpg")
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    def visualize_data(self, X, y, classes, num_samples=10):
        """Visualize sample data"""
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.ravel()
        
        for i in range(min(num_samples, len(X))):
            axes[i].imshow(X[i])
            axes[i].set_title(f"Class: {classes[y[i]]}")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage
    preprocessor = SignLanguageDataPreprocessor("data/train")
    X, y, classes = preprocessor.load_and_preprocess_data()
    preprocessor.visualize_data(X, y, classes)