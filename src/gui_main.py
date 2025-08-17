import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import numpy as np
import threading
import time
from datetime import datetime
import os

from image_detection import ImageSignDetection
from real_time_detection import RealTimeSignDetection
from utils.time_validator import TimeValidator

# Set appearance mode and color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class SignLanguageGUI:
    def __init__(self):
        self.root = ctk.CTk()
        self.root.title("Sign Language Detection System")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # Initialize components
        self.image_detector = ImageSignDetection()
        self.video_detector = RealTimeSignDetection()
        self.time_validator = TimeValidator(start_hour=18, end_hour=22)
        
        # GUI variables
        self.uploaded_image = None
        self.video_running = False
        self.video_thread = None
        
        # Create GUI
        self.create_widgets()
        self.update_time_status()
        
    def create_widgets(self):
        """Create and arrange GUI widgets"""
        # Main title
        title_label = ctk.CTkLabel(
            self.root, 
            text="🤟 Sign Language Detection System 🤟", 
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.pack(pady=20)
        
        # Time status frame
        self.time_frame = ctk.CTkFrame(self.root)
        self.time_frame.pack(pady=10, padx=20, fill="x")
        
        self.time_status_label = ctk.CTkLabel(
            self.time_frame, 
            text="", 
            font=ctk.CTkFont(size=14)
        )
        self.time_status_label.pack(pady=10)
        
        # Main content frame
        main_frame = ctk.CTkFrame(self.root)
        main_frame.pack(pady=20, padx=20, fill="both", expand=True)
        
        # Left panel - Image Upload
        left_panel = ctk.CTkFrame(main_frame)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))
        
        # Image upload section
        image_title = ctk.CTkLabel(
            left_panel, 
            text="📷 Image Upload Detection", 
            font=ctk.CTkFont(size=18, weight="bold")
        )
        image_title.pack(pady=10)
        
        # Image display area
        self.image_display_frame = ctk.CTkFrame(left_panel)
        self.image_display_frame.pack(pady=10, padx=10, fill="both", expand=True)
        
        self.image_label = ctk.CTkLabel(
            self.image_display_frame,
            text="No image uploaded",
            width=400,
            height=300
        )
        self.image_label.pack(pady=20)
        
        # Upload button
        upload_btn = ctk.CTkButton(
            left_panel,
            text="📁 Upload Image",
            command=self.upload_image,
            width=200,
            height=40
        )
        upload_btn.pack(pady=10)
        
        # Analyze button
        self.analyze_btn = ctk.CTkButton(
            left_panel,
            text="🔍 Analyze Image",
            command=self.analyze_image,
            width=200,
            height=40,
            state="disabled"
        )
        self.analyze_btn.pack(pady=5)
        
        # Results frame for image
        self.image_results_frame = ctk.CTkFrame(left_panel)
        self.image_results_frame.pack(pady=10, padx=10, fill="x")
        
        self.image_results_label = ctk.CTkLabel(
            self.image_results_frame,
            text="Upload and analyze an image to see results",
            font=ctk.CTkFont(size=12)
        )
        self.image_results_label.pack(pady=10)
        
        # Right panel - Real-time Video
        right_panel = ctk.CTkFrame(main_frame)
        right_panel.pack(side="right", fill="both", expand=True, padx=(10, 0))
        
        # Video section
        video_title = ctk.CTkLabel(
            right_panel, 
            text="🎥 Real-time Video Detection", 
            font=ctk.CTkFont(size=18, weight="bold")
        )
        video_title.pack(pady=10)
        
        # Video display area
        self.video_display_frame = ctk.CTkFrame(right_panel)
        self.video_display_frame.pack(pady=10, padx=10, fill="both", expand=True)
        
        self.video_label = ctk.CTkLabel(
            self.video_display_frame,
            text="Click 'Start Video' to begin real-time detection",
            width=400,
            height=300
        )
        self.video_label.pack(pady=20)
        
        # Video control buttons
        video_btn_frame = ctk.CTkFrame(right_panel)
        video_btn_frame.pack(pady=10, fill="x", padx=10)
        
        self.start_video_btn = ctk.CTkButton(
            video_btn_frame,
            text="▶️ Start Video",
            command=self.start_video,
            width=120,
            height=40
        )
        self.start_video_btn.pack(side="left", padx=5)
        
        self.stop_video_btn = ctk.CTkButton(
            video_btn_frame,
            text="⏹️ Stop Video",
            command=self.stop_video,
            width=120,
            height=40,
            state="disabled"
        )
        self.stop_video_btn.pack(side="left", padx=5)
        
        # Video results frame
        self.video_results_frame = ctk.CTkFrame(right_panel)
        self.video_results_frame.pack(pady=10, padx=10, fill="x")
        
        self.video_results_label = ctk.CTkLabel(
            self.video_results_frame,
            text="Start video to see real-time predictions",
            font=ctk.CTkFont(size=12)
        )
        self.video_results_label.pack(pady=10)
        
        # Info panel at bottom
        info_frame = ctk.CTkFrame(self.root)
        info_frame.pack(pady=10, padx=20, fill="x")
        
        info_text = """
        ℹ️ Instructions:
        • System operates only between 6 PM - 10 PM
        • Upload images using the left panel for static analysis
        • Use real-time video detection on the right panel
        • Supports signs: A, B, C, D, E, F, G, H, I, J
        """
        
        info_label = ctk.CTkLabel(
            info_frame,
            text=info_text,
            font=ctk.CTkFont(size=11),
            justify="left"
        )
        info_label.pack(pady=10)
        
    def update_time_status(self):
        """Update time status display"""
        status = self.time_validator.get_operational_status()
        
        status_text = f"🕒 Current Time: {status['current_time']} | "
        status_text += f"📅 Operational Hours: {status['operational_hours']} | "
        status_text += f"🔴 {status['status_message']}" if not status['is_operational'] else f"🟢 {status['status_message']}"
        
        self.time_status_label.configure(text=status_text)
        
        # Update color based on status
        if status['is_operational']:
            self.time_frame.configure(fg_color=("green", "darkgreen"))
        else:
            self.time_frame.configure(fg_color=("red", "darkred"))
        
        # Schedule next update
        self.root.after(1000, self.update_time_status)
    
    def upload_image(self):
        """Handle image upload"""
        if not self.time_validator.is_operational_time():
            messagebox.showwarning(
                "System Offline", 
                "The system is only operational between 6 PM - 10 PM"
            )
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
                image = Image.open(file_path)
                
                # Resize for display
                display_size = (350, 250)
                image_display = image.copy()
                image_display.thumbnail(display_size, Image.Resampling.LANCZOS)
                
                # Convert to PhotoImage
                photo = ImageTk.PhotoImage(image_display)
                
                # Update display
                self.image_label.configure(image=photo, text="")
                self.image_label.image = photo  # Keep reference
                
                # Store original image
                self.uploaded_image = file_path
                
                # Enable analyze button
                self.analyze_btn.configure(state="normal")
                
                # Clear previous results
                self.image_results_label.configure(text="Click 'Analyze Image' to get prediction")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
    def analyze_image(self):
        """Analyze uploaded image"""
        if not self.uploaded_image:
            messagebox.showwarning("No Image", "Please upload an image first")
            return
        
        if not self.time_validator.is_operational_time():
            messagebox.showwarning(
                "System Offline", 
                "The system is only operational between 6 PM - 10 PM"
            )
            return
        
        try:
            # Show analyzing message
            self.image_results_label.configure(text="🔄 Analyzing image...")
            self.root.update()
            
            # Perform detection
            result = self.image_detector.detect_from_image(
                self.uploaded_image, 
                show_result=False
            )
            
            if result and result['success']:
                # Display results
                confidence_percent = result['confidence'] * 100
                result_text = f"🤟 Predicted Sign: {result['prediction']}\n"
                result_text += f"📊 Confidence: {confidence_percent:.1f}%\n\n"
                result_text += "📈 Top 3 Predictions:\n"
                
                # Sort probabilities
                sorted_probs = sorted(
                    result['class_probabilities'].items(), 
                    key=lambda x: x[1], 
                    reverse=True
                )
                
                for i, (sign, prob) in enumerate(sorted_probs[:3]):
                    result_text += f"{i+1}. {sign}: {prob*100:.1f}%\n"
                
                self.image_results_label.configure(text=result_text)
            else:
                error_msg = result.get('message', 'Unknown error') if result else 'Analysis failed'
                self.image_results_label.configure(text=f"❌ {error_msg}")
                
        except Exception as e:
            self.image_results_label.configure(text=f"❌ Error: {str(e)}")
    
    def start_video(self):
        """Start real-time video detection"""
        if not self.time_validator.is_operational_time():
            messagebox.showwarning(
                "System Offline", 
                "The system is only operational between 6 PM - 10 PM"
            )
            return
        
        if self.video_running:
            return
        
        self.video_running = True
        self.start_video_btn.configure(state="disabled")
        self.stop_video_btn.configure(state="normal")
        
        # Start video in separate thread
        self.video_thread = threading.Thread(target=self.video_detection_loop, daemon=True)
        self.video_thread.start()
    
    def stop_video(self):
        """Stop real-time video detection"""
        self.video_running = False
        self.start_video_btn.configure(state="normal")
        self.stop_video_btn.configure(state="disabled")
        
        # Reset video display
        self.video_label.configure(image="", text="Video stopped")
        self.video_results_label.configure(text="Video detection stopped")
    
    def video_detection_loop(self):
        """Main video detection loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            messagebox.showerror("Camera Error", "Could not open camera")
            self.stop_video()
            return
        
        try:
            while self.video_running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Check operational time
                if not self.time_validator.is_operational_time():
                    self.video_running = False
                    break
                
                # Process frame (simplified version for GUI)
                frame = cv2.flip(frame, 1)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Resize for display
                display_frame = cv2.resize(frame_rgb, (350, 250))
                
                # Convert to PhotoImage
                image = Image.fromarray(display_frame)
                photo = ImageTk.PhotoImage(image)
                
                # Update display in main thread
                self.root.after(0, self.update_video_display, photo)
                
                # Small delay
                time.sleep(0.03)  # ~30 FPS
                
        except Exception as e:
            print(f"Video error: {e}")
        finally:
            cap.release()
            if self.video_running:
                self.root.after(0, self.stop_video)
    
    def update_video_display(self, photo):
        """Update video display in main thread"""
        if self.video_running:
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo  # Keep reference
            self.video_results_label.configure(text="🎥 Real-time detection active")
    
    def run(self):
        """Start the GUI application"""
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.stop_video()
            self.root.quit()

if __name__ == "__main__":
    app = SignLanguageGUI()
    app.run()