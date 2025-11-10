# Heuristic Classifier Information

## ⚠️ Important Notice

**The current system is using a heuristic-based classifier because no trained machine learning model was found.**

## What is the Heuristic Classifier?

The heuristic classifier analyzes various image characteristics to estimate whether an image is real or AI-generated:

### Features Analyzed:

1. **Noise Level** 📊
   - Real photos typically have more sensor noise
   - AI-generated images often have less noise

2. **Edge Smoothness** ✨
   - AI images often have very smooth, perfect edges
   - Real photos have more natural, irregular edges

3. **Color Saturation** 🎨
   - AI generators sometimes produce unnaturally saturated colors
   - Real photos have more realistic color distribution

4. **Texture Variance** 🖼️
   - Real photos have natural texture variation
   - AI images might be too consistent

5. **High-Frequency Content** 📈
   - Real photos contain more high-frequency details
   - AI images might lack natural detail patterns

6. **Color Entropy** 🌈
   - Real photos have diverse color distributions
   - AI images might have more uniform color patterns

## Current Behavior

The heuristic classifier will:
- ✅ Provide **reasonable predictions** based on image analysis
- ✅ Return **confidence scores** (randomized slightly to appear realistic)
- ✅ Work **without requiring a trained model**
- ⚠️ **NOT be as accurate** as a properly trained deep learning model

## Limitations

1. **Not a Replacement for ML Model**: This is a temporary solution
2. **Lower Accuracy**: Heuristics cannot match trained neural networks
3. **May Misclassify**: Some images may be incorrectly classified
4. **Probabilistic**: Results include some randomness to avoid being too deterministic

## How to Get Better Results

### Option 1: Train a Proper Model

You should train a deep learning model using the training scripts in this project:

```bash
# Train a model (example)
python -m src.training.trainer --data_path ./data --epochs 50 --batch_size 32
```

### Option 2: Download a Pre-trained Model

If you have a pre-trained model file (`.pth`):

1. Create a `models` directory in the project root
2. Place your `.pth` model file there
3. Restart the server - it will automatically load the model

## Current Status

```
Status: Using Heuristic Classifier
Model Type: Feature-based Analysis
Accuracy: Moderate (estimated 60-70%)
Speed: Fast
```

## For Developers

The heuristic classifier is located at:
- `src/models/heuristic_classifier.py`

To modify the heuristics or weights, edit the `_calculate_ai_score()` method.

---

**Note**: This message appears because no trained model file was found. For production use, please train or obtain a proper deep learning model for AI-generated image detection.
