"""
Script to prepare and organize the dataset for training the AI image classifier.
"""

import os
import shutil
import requests
from pathlib import Path
import numpy as np
import cv2
from typing import List, Tuple

def create_dataset_structure():
    """Create the required directory structure for the dataset."""
    print("Creating dataset directory structure...")
    
    # Create main dataset directories
    os.makedirs("dataset/real", exist_ok=True)
    os.makedirs("dataset/ai", exist_ok=True)
    
    print("Dataset structure created:")
    print("dataset/")
    print("├── real/")
    print("└── ai/")
    
def collect_real_images_from_database():
    """Collect real images from the database and save them to the dataset."""
    print("Collecting real images from database...")
    
    try:
        # Get recent results
        response = requests.get("http://127.0.0.1:5000/api/results/recent?limit=100")
        if response.status_code != 200:
            print("Failed to get results from database")
            return
            
        data = response.json()
        if not data.get('success'):
            print("Failed to get results from database")
            return
            
        real_images_count = 0
        
        # Process each result
        for result in data['results']:
            if result['prediction'] == 'Real' and result.get('id'):
                # Get the actual image data
                try:
                    img_response = requests.get(f"http://127.0.0.1:5000/api/results/{result['id']}/image")
                    if img_response.status_code == 200:
                        # Save the image
                        filename = result.get('filename', f"real_image_{result['id']}.jpg")
                        filepath = os.path.join("dataset", "real", filename)
                        
                        with open(filepath, 'wb') as f:
                            f.write(img_response.content)
                        
                        real_images_count += 1
                        print(f"Saved real image: {filename}")
                        
                except Exception as e:
                    print(f"Error saving image {result['id']}: {e}")
                    continue
                    
        print(f"Collected {real_images_count} real images from database")
        
    except Exception as e:
        print(f"Error collecting real images: {e}")

def collect_ai_generated_images():
    """Collect AI-generated images from the database."""
    print("Collecting AI-generated images from database...")
    
    try:
        # Get recent results
        response = requests.get("http://127.0.0.1:5000/api/results/recent?limit=100")
        if response.status_code != 200:
            print("Failed to get results from database")
            return
            
        data = response.json()
        if not data.get('success'):
            print("Failed to get results from database")
            return
            
        ai_images_count = 0
        
        # Process each result
        for result in data['results']:
            if result['prediction'] == 'AI-Generated' and result.get('id'):
                # Get the actual image data
                try:
                    img_response = requests.get(f"http://127.0.0.1:5000/api/results/{result['id']}/image")
                    if img_response.status_code == 200:
                        # Save the image
                        filename = result.get('filename', f"ai_image_{result['id']}.jpg")
                        filepath = os.path.join("dataset", "ai", filename)
                        
                        with open(filepath, 'wb') as f:
                            f.write(img_response.content)
                        
                        ai_images_count += 1
                        print(f"Saved AI-generated image: {filename}")
                        
                except Exception as e:
                    print(f"Error saving image {result['id']}: {e}")
                    continue
                    
        print(f"Collected {ai_images_count} AI-generated images from database")
        
    except Exception as e:
        print(f"Error collecting AI-generated images: {e}")

def generate_sample_images():
    """Generate sample images for testing purposes."""
    print("Generating sample images...")
    
    # Generate sample real-like images
    for i in range(5):
        # Create images with natural patterns
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Add gradient backgrounds
        for x in range(224):
            for y in range(224):
                image[y, x, 0] = int(128 + 127 * np.sin(x / 20) * np.cos(y / 20))  # Red
                image[y, x, 1] = int(128 + 127 * np.sin(y / 15))  # Green
                image[y, x, 2] = int(128 + 127 * np.cos(x / 25))  # Blue
        
        # Add some shapes
        cv2.circle(image, (50 + i*30, 50 + i*20), 20, (255, 255, 255), -1)
        cv2.rectangle(image, (100 + i*10, 100 + i*5), (150 + i*10, 130 + i*5), (100, 100, 100), 2)
        
        filename = f"sample_real_{i}.png"
        filepath = os.path.join("dataset", "real", filename)
        cv2.imwrite(filepath, image)
        print(f"Generated sample real image: {filename}")
    
    # Generate sample AI-like images
    for i in range(5):
        # Create random noise images
        image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        filename = f"sample_ai_{i}.png"
        filepath = os.path.join("dataset", "ai", filename)
        cv2.imwrite(filepath, image)
        print(f"Generated sample AI image: {filename}")

def check_dataset():
    """Check the current dataset and provide statistics."""
    print("\nDataset Statistics:")
    print("-" * 30)
    
    real_dir = "dataset/real"
    ai_dir = "dataset/ai"
    
    real_count = len([f for f in os.listdir(real_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(real_dir) else 0
    ai_count = len([f for f in os.listdir(ai_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(ai_dir) else 0
    
    print(f"Real images: {real_count}")
    print(f"AI-generated images: {ai_count}")
    print(f"Total images: {real_count + ai_count}")
    
    if real_count > 0 and ai_count > 0:
        print("\n✅ Dataset is ready for training!")
        print("To train the model, run:")
        print("  python -m src.models.tf_cnn_model")
    elif real_count > 0:
        print("\n⚠️  Dataset has real images but needs AI-generated images")
    elif ai_count > 0:
        print("\n⚠️  Dataset has AI-generated images but needs real images")
    else:
        print("\n⚠️  Dataset is empty. Please add images to both directories")

def main():
    """Main function to prepare the dataset."""
    print("Preparing dataset for AI image classifier training...")
    print("=" * 50)
    
    # Create dataset structure
    create_dataset_structure()
    
    # Collect images from database
    collect_real_images_from_database()
    collect_ai_generated_images()
    
    # Generate sample images if needed
    generate_sample_images()
    
    # Check dataset statistics
    check_dataset()
    
    print("\nDataset preparation completed!")

if __name__ == "__main__":
    main()