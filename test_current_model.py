"""
Test script to evaluate the current model's accuracy and identify issues.
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path
import time

# Add project root to path
project_root = Path(__file__).parent
src_path = project_root / 'src'
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_path))

def test_tensorflow_model():
    """Test the TensorFlow model directly."""
    print("=" * 60)
    print("Testing TensorFlow Model")
    print("=" * 60)
    
    try:
        import tensorflow as tf
        
        # List of available models
        model_files = [
            "ai_image_classifier.h5",
            "ai_image_classifier_improved.h5", 
            "ai_image_classifier_final.h5",
            "best_model.h5",
            "transfer_learning_model.h5"
        ]
        
        # Find the first available model
        model_path = None
        for model_file in model_files:
            if os.path.exists(model_file):
                model_path = model_file
                break
        
        if not model_path:
            print("[ERROR] No TensorFlow model found")
            return None
            
        print(f"[INFO] Loading model from {model_path}")
        model = tf.keras.models.load_model(model_path)
        print(f"[SUCCESS] Model loaded successfully")
        
        # Print model summary
        print("\n[INFO] Model Architecture:")
        model.summary()
        
        # Test on available images
        test_images = {
            "ai_like_image.png": "AI-Generated",  # Expected classification
            "real_like_image.png": "Real",
            "test_image.png": "Unknown",  # We don't know what this is
            "new_test_image.png": "Unknown"
        }
        
        # Load optimal threshold if available
        threshold = 0.5
        if os.path.exists("optimal_threshold.txt"):
            try:
                with open("optimal_threshold.txt", 'r') as f:
                    threshold = float(f.read().strip())
                print(f"[INFO] Using calibrated threshold: {threshold}")
            except:
                print(f"[INFO] Using default threshold: {threshold}")
        else:
            print(f"[INFO] Using default threshold: {threshold}")
        
        results = []
        print("\n[INFO] Testing on available images:")
        print("-" * 50)
        
        for img_file, expected in test_images.items():
            if os.path.exists(img_file):
                # Load and preprocess image
                img = cv2.imread(img_file)
                if img is None:
                    print(f"[ERROR] Could not load {img_file}")
                    continue
                    
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img, (128, 128))
                img_normalized = img_resized.astype(np.float32) / 255.0
                img_batch = np.expand_dims(img_normalized, axis=0)
                
                # Make prediction
                start_time = time.time()
                prediction = model.predict(img_batch, verbose=0)[0][0]
                prediction_time = time.time() - start_time
                
                # Classify based on threshold
                if prediction > threshold:
                    classification = "AI-Generated"
                    confidence = min(1.0, prediction / threshold) if threshold > 0 else prediction
                else:
                    classification = "Real"
                    confidence = min(1.0, (threshold - prediction) / threshold) if threshold > 0 else (1.0 - prediction)
                
                # Store result
                results.append({
                    'file': img_file,
                    'expected': expected,
                    'predicted': classification,
                    'confidence': confidence,
                    'raw_score': prediction,
                    'time': prediction_time
                })
                
                # Print result
                print(f"\nFile: {img_file}")
                print(f"  Expected: {expected}")
                print(f"  Predicted: {classification}")
                print(f"  Confidence: {confidence:.2%}")
                print(f"  Raw Score: {prediction:.4f}")
                print(f"  Inference Time: {prediction_time:.4f}s")
        
        return results
        
    except Exception as e:
        print(f"[ERROR] Failed to test TensorFlow model: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_with_classifier():
    """Test using the AIImageClassifier wrapper."""
    print("\n" + "=" * 60)
    print("Testing via AIImageClassifier")
    print("=" * 60)
    
    try:
        from src.models.classifier import AIImageClassifier
        
        # Try to load model
        model_paths = [
            "ai_image_classifier.h5",
            "ai_image_classifier_improved.h5",
            "best_model.h5"
        ]
        
        classifier = None
        for model_path in model_paths:
            if os.path.exists(model_path):
                print(f"[INFO] Loading classifier with {model_path}")
                classifier = AIImageClassifier(model_path=model_path)
                break
        
        if not classifier:
            print("[WARNING] No model found, using heuristic classifier")
            classifier = AIImageClassifier()
        
        # Get model info
        model_info = classifier.get_model_info()
        print("\n[INFO] Model Information:")
        for key, value in model_info.items():
            print(f"  {key}: {value}")
        
        # Test on images
        test_images = {
            "ai_like_image.png": "AI-Generated",
            "real_like_image.png": "Real",
            "test_image.png": "Unknown",
            "new_test_image.png": "Unknown"
        }
        
        results = []
        print("\n[INFO] Testing images with classifier:")
        print("-" * 50)
        
        for img_file, expected in test_images.items():
            if os.path.exists(img_file):
                try:
                    # Classify image
                    start_time = time.time()
                    result = classifier.classify(img_file, return_probabilities=True)
                    prediction_time = time.time() - start_time
                    
                    # Store result
                    results.append({
                        'file': img_file,
                        'expected': expected,
                        'predicted': result['prediction'],
                        'confidence': result['confidence'],
                        'probabilities': result.get('probabilities', {}),
                        'time': prediction_time
                    })
                    
                    # Print result
                    print(f"\nFile: {img_file}")
                    print(f"  Expected: {expected}")
                    print(f"  Predicted: {result['prediction']}")
                    print(f"  Confidence: {result['confidence']:.2%}")
                    if 'probabilities' in result:
                        print(f"  Probabilities: {result['probabilities']}")
                    print(f"  Inference Time: {prediction_time:.4f}s")
                    
                except Exception as e:
                    print(f"[ERROR] Failed to classify {img_file}: {e}")
        
        return results
        
    except Exception as e:
        print(f"[ERROR] Failed to test classifier: {e}")
        import traceback
        traceback.print_exc()
        return None

def analyze_results(results):
    """Analyze and summarize test results."""
    if not results:
        return
    
    print("\n" + "=" * 60)
    print("Summary of Results")
    print("=" * 60)
    
    # Calculate metrics for images with known labels
    correct = 0
    total = 0
    ai_correct = 0
    ai_total = 0
    real_correct = 0
    real_total = 0
    
    for result in results:
        if result['expected'] != "Unknown":
            total += 1
            if result['expected'] == result['predicted']:
                correct += 1
            
            if result['expected'] == "AI-Generated":
                ai_total += 1
                if result['predicted'] == "AI-Generated":
                    ai_correct += 1
            elif result['expected'] == "Real":
                real_total += 1
                if result['predicted'] == "Real":
                    real_correct += 1
    
    # Calculate average confidence and inference time
    avg_confidence = np.mean([r['confidence'] for r in results])
    avg_time = np.mean([r['time'] for r in results])
    
    # Print summary
    if total > 0:
        accuracy = correct / total * 100
        print(f"\nOverall Accuracy: {accuracy:.1f}% ({correct}/{total})")
        
        if ai_total > 0:
            ai_accuracy = ai_correct / ai_total * 100
            print(f"AI-Generated Detection: {ai_accuracy:.1f}% ({ai_correct}/{ai_total})")
        
        if real_total > 0:
            real_accuracy = real_correct / real_total * 100
            print(f"Real Image Detection: {real_accuracy:.1f}% ({real_correct}/{real_total})")
    
    print(f"\nAverage Confidence: {avg_confidence:.2%}")
    print(f"Average Inference Time: {avg_time:.4f}s")
    
    # Identify issues
    print("\n[INFO] Identified Issues:")
    issues = []
    
    if total > 0 and (correct / total) < 0.8:
        issues.append("- Low overall accuracy (< 80%)")
    
    if avg_confidence < 0.7:
        issues.append("- Low average confidence (< 70%)")
    
    if avg_time > 1.0:
        issues.append("- Slow inference time (> 1s per image)")
    
    for result in results:
        if result['confidence'] < 0.6:
            issues.append(f"- Low confidence for {result['file']}: {result['confidence']:.2%}")
    
    if issues:
        for issue in issues:
            print(issue)
    else:
        print("- No major issues detected")

def main():
    """Main test function."""
    print("\n" + "=" * 60)
    print("AI Image Detection Model Testing Suite")
    print("=" * 60)
    
    # Test TensorFlow model directly
    tf_results = test_tensorflow_model()
    
    # Test with AIImageClassifier
    classifier_results = test_with_classifier()
    
    # Analyze results
    if tf_results:
        print("\n[TensorFlow Model Analysis]")
        analyze_results(tf_results)
    
    if classifier_results:
        print("\n[AIImageClassifier Analysis]")
        analyze_results(classifier_results)
    
    print("\n" + "=" * 60)
    print("Testing Complete")
    print("=" * 60)
    
    # Provide recommendations
    print("\n[RECOMMENDATIONS]")
    print("1. If accuracy is low, consider retraining the model with more data")
    print("2. Adjust the classification threshold based on your needs")
    print("3. Use data augmentation to improve model robustness")
    print("4. Consider ensemble methods for better accuracy")

if __name__ == "__main__":
    main()
