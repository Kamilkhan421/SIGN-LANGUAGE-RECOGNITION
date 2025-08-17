#!/usr/bin/env python3
"""
Main application launcher for Sign Language Detection System
"""

import os
import sys
import argparse
from datetime import datetime

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'tensorflow', 'opencv-python', 'mediapipe', 'numpy', 
        'pandas', 'matplotlib', 'seaborn', 'scikit-learn', 
        'Pillow', 'customtkinter', 'albumentations'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Install missing packages with:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False
    
    return True

def create_directory_structure():
    """Create necessary directories"""
    directories = [
        'data/train', 'data/test', 'data/validation',
        'models', 'logs', 'results'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("📁 Directory structure created")

def main():
    parser = argparse.ArgumentParser(description="Sign Language Detection System")
    parser.add_argument('--mode', choices=['train', 'gui', 'video', 'test'], 
                       default='gui', help='Operation mode')
    parser.add_argument('--model-path', default='models/sign_language_cnn.h5',
                       help='Path to trained model')
    parser.add_argument('--data-path', default='data/train',
                       help='Path to training data')
    
    args = parser.parse_args()
    
    print("🤟 Sign Language Detection System")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return 1
    
    # Create directories
    create_directory_structure()
    
    # Check operational time
    current_hour = datetime.now().hour
    is_operational = 18 <= current_hour < 22
    
    print(f"🕒 Current time: {datetime.now().strftime('%H:%M:%S')}")
    print(f"⏰ Operational hours: 18:00 - 22:00")
    print(f"🔴 Status: {'Online' if is_operational else 'Offline'}")
    print()
    
    if args.mode == 'train':
        print("🧠 Starting model training...")
        from src.model_training import main as train_main
        train_main()
        
    elif args.mode == 'gui':
        print("🖥️ Starting GUI application...")
        from src.gui_main import SignLanguageGUI
        app = SignLanguageGUI()
        app.run()
        
    elif args.mode == 'video':
        print("🎥 Starting real-time video detection...")
        from src.real_time_detection import RealTimeSignDetection
        detector = RealTimeSignDetection(args.model_path)
        detector.start_detection()
        
    elif args.mode == 'test':
        print("🧪 Running test detection...")
        from src.image_detection import ImageSignDetection
        detector = ImageSignDetection(args.model_path)
        
        # Test with sample image
        test_image = input("Enter path to test image: ")
        if os.path.exists(test_image):
            result = detector.detect_from_image(test_image)
            if result and result['success']:
                print(f"✅ Detected: {result['prediction']} ({result['confidence']:.2f})")
            else:
                print("❌ Detection failed")
        else:
            print("❌ Test image not found")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())