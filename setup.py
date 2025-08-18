# setup.py - Project Setup and Installation Script
import os
import subprocess
import sys

def create_project_structure():
    """Create project directory structure"""
    directories = [
        "models",
        "data",
        "results", 
        "logs",
        "test_images"
    ]
    
    print("Creating project structure...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")
    
    print("Project structure created successfully!")

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    
    requirements = [
        "tensorflow>=2.10.0",
        "opencv-python>=4.6.0", 
        "mediapipe>=0.9.0",
        "customtkinter>=5.0.0",
        "pillow>=9.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "scikit-learn>=1.1.0",
        "numpy>=1.21.0"
    ]
    
    for package in requirements:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ Installed {package}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install {package}: {e}")
            return False
    
    print("All packages installed successfully!")
    return True

def main():
    """Main setup function"""
    print("=" * 50)
    print("Sign Language Detection System Setup")
    print("=" * 50)
    
    # Create directory structure
    create_project_structure()
    print()
    
    # Install requirements
    if install_requirements():
        print()
        print("=" * 50)
        print("Setup completed successfully!")
        print("=" * 50)
        print()
        print("To run the application:")
        print("1. GUI Mode: python main.py")
        print("2. Train Model: python main.py --mode train")
        print()
        print("Note: System operates from 6 PM to 10 PM")
    else:
        print("Setup failed. Please install packages manually.")

if __name__ == "__main__":
    main()