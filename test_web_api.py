"""
Test script for the web API to verify it's working with the optimized model.
"""

import requests
import base64
import json
import os

def test_api_health():
    """Test API health endpoint."""
    print("Testing API health check...")
    try:
        response = requests.get("http://localhost:5000/api/health")
        if response.status_code == 200:
            data = response.json()
            print(f"[SUCCESS] API is healthy: {data}")
        else:
            print(f"[ERROR] Health check failed: {response.status_code}")
    except Exception as e:
        print(f"[ERROR] Could not connect to API: {e}")

def test_model_info():
    """Test model info endpoint."""
    print("\nTesting model info endpoint...")
    try:
        response = requests.get("http://localhost:5000/api/model_info")
        if response.status_code == 200:
            data = response.json()
            print("[SUCCESS] Model info retrieved:")
            for key, value in data.items():
                print(f"  {key}: {value}")
        else:
            print(f"[ERROR] Model info failed: {response.status_code}")
    except Exception as e:
        print(f"[ERROR] Could not get model info: {e}")

def test_image_classification():
    """Test image classification with real files."""
    print("\nTesting image classification...")
    
    test_images = [
        ("ai_like_image.png", "AI-Generated"),
        ("real_like_image.png", "Real"),
    ]
    
    for img_file, expected in test_images:
        if os.path.exists(img_file):
            print(f"\nClassifying {img_file}...")
            try:
                with open(img_file, 'rb') as f:
                    files = {'file': (img_file, f, 'image/png')}
                    response = requests.post("http://localhost:5000/api/classify", files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    if 'success' in data and data['success']:
                        print(f"  Expected: {expected}")
                        print(f"  Predicted: {data['prediction']}")
                        print(f"  Confidence: {data['confidence']:.2%}")
                        if 'probabilities' in data:
                            print(f"  Probabilities: {data['probabilities']}")
                        
                        # Check if prediction matches expected
                        if data['prediction'] == expected:
                            print(f"  [CORRECT] Classification is accurate!")
                        else:
                            print(f"  [WRONG] Misclassification detected")
                    else:
                        print(f"  [ERROR] Classification failed: {data.get('error', 'Unknown error')}")
                else:
                    print(f"  [ERROR] API returned status code: {response.status_code}")
                    
            except Exception as e:
                print(f"  [ERROR] Failed to classify image: {e}")
        else:
            print(f"[WARNING] Image {img_file} not found")

def main():
    print("=" * 60)
    print("Web API Testing Suite")
    print("=" * 60)
    
    # Test health check
    test_api_health()
    
    # Test model info
    test_model_info()
    
    # Test image classification
    test_image_classification()
    
    print("\n" + "=" * 60)
    print("API Testing Complete")
    print("=" * 60)

if __name__ == "__main__":
    main()
