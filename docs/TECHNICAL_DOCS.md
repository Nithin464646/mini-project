# Technical Documentation

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Feature Extraction](#feature-extraction)
3. [Model Architecture](#model-architecture)
4. [Training Pipeline](#training-pipeline)
5. [Evaluation Framework](#evaluation-framework)
6. [Performance Optimization](#performance-optimization)
7. [Deployment Guide](#deployment-guide)

## System Architecture

### Overview

The AI-Generated Image Detection system is built using a modular architecture that separates concerns and enables easy extension and maintenance.

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Layer    │    │  Feature Layer  │    │   Model Layer   │
├─────────────────┤    ├─────────────────┤    ├─────────────────┤
│ • Dataset       │    │ • PRNU          │    │ • CNN Models    │
│ • Preprocessing │    │ • ELA           │    │ • Classifiers   │
│ • Augmentation  │    │ • LBP           │    │ • Ensemble      │
└─────────────────┘    │ • HOG           │    └─────────────────┘
                       │ • DCT           │
                       │ • Color Space   │
                       │ • Noise         │
                       └─────────────────┘
                                │
                       ┌─────────────────┐
                       │ Training Layer  │
                       ├─────────────────┤
                       │ • K-Fold CV     │
                       │ • Metrics       │
                       │ • Robustness    │
                       └─────────────────┘
```

### Core Components

#### 1. Data Management (`src/data/`)
- **Dataset**: Custom PyTorch dataset for image loading
- **Downloader**: Utilities for dataset acquisition
- **Preprocessing**: Image preprocessing and augmentation

#### 2. Feature Extraction (`src/features/`)
- **PRNU Extractor**: Photo Response Non-Uniformity analysis
- **ELA Extractor**: Error Level Analysis for compression artifacts
- **Comprehensive Extractor**: Combined feature extraction pipeline

#### 3. Model Architecture (`src/models/`)
- **CNN Models**: Custom and pretrained CNN architectures
- **Classifier**: High-level classification interface
- **Ensemble**: Model ensemble for improved accuracy

#### 4. Training (`src/training/`)
- **Trainer**: Main training pipeline
- **K-Fold Trainer**: Cross-validation training
- **Loss Functions**: Custom loss functions for imbalanced data

#### 5. Evaluation (`src/evaluation/`)
- **Metrics**: Comprehensive evaluation metrics
- **Robustness**: Robustness testing framework
- **Visualization**: Result visualization tools

## Feature Extraction

### Photo Response Non-Uniformity (PRNU)

PRNU is a unique fingerprint of camera sensors that can help distinguish real camera images from AI-generated ones.

#### Implementation Details

```python
class PRNUExtractor:
    def extract_prnu_noise(self, image):
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Denoise using bilateral filter
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Extract noise residual
        noise = gray.astype(np.float32) - denoised.astype(np.float32)
        
        # Apply Wiener filter
        prnu = self._wiener_filter(noise)
        
        return prnu
```

#### Key Features Extracted
- **Statistical features**: Mean, std, variance, skewness, kurtosis
- **Frequency domain**: FFT spectrum analysis
- **Spatial correlation**: Horizontal, vertical, diagonal correlations
- **Camera fingerprint**: Unique sensor pattern identification

### Error Level Analysis (ELA)

ELA helps detect compression artifacts and inconsistencies that can distinguish real images from AI-generated ones.

#### Implementation Details

```python
class ELAExtractor:
    def extract_ela_image(self, image, quality=95):
        # Save and reload with specified quality
        pil_image = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        
        # Load recompressed image
        recompressed = Image.open(buffer)
        recompressed_array = np.array(recompressed)
        
        # Calculate ELA (difference)
        ela = np.abs(image.astype(np.float32) - recompressed_array.astype(np.float32))
        
        return ela
```

#### Key Features Extracted
- **Compression artifacts**: JPEG compression inconsistencies
- **Histogram features**: Distribution of error levels
- **Spatial features**: Local binary patterns, correlations
- **Frequency features**: DCT coefficient analysis
- **Edge features**: Gradient and texture analysis

### Local Binary Patterns (LBP)

LBP captures local texture patterns that can differ between real and AI-generated images.

#### Implementation Details

```python
def calculate_lbp(image, radius=1, n_points=8):
    h, w = image.shape
    lbp = np.zeros((h, w), dtype=np.uint8)
    
    for i in range(radius, h - radius):
        for j in range(radius, w - radius):
            center = image[i, j]
            pattern = 0
            
            for k in range(n_points):
                angle = 2 * np.pi * k / n_points
                x = int(i + radius * np.cos(angle))
                y = int(j + radius * np.sin(angle))
                
                if image[x, y] >= center:
                    pattern |= (1 << k)
            
            lbp[i, j] = pattern
    
    return lbp
```

### Histogram of Oriented Gradients (HOG)

HOG captures shape and edge information that can help distinguish image types.

#### Implementation Details

```python
def calculate_hog(magnitude, direction, cell_size=8, n_bins=9):
    h, w = magnitude.shape
    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    
    hog = np.zeros((n_cells_y, n_cells_x, n_bins))
    
    for i in range(n_cells_y):
        for j in range(n_cells_x):
            # Extract cell
            y_start = i * cell_size
            y_end = y_start + cell_size
            x_start = j * cell_size
            x_end = x_start + cell_size
            
            cell_magnitude = magnitude[y_start:y_end, x_start:x_end]
            cell_direction = direction[y_start:y_end, x_start:x_end]
            
            # Calculate histogram
            hist = np.zeros(n_bins)
            for y in range(cell_size):
                for x in range(cell_size):
                    mag = cell_magnitude[y, x]
                    angle = cell_direction[y, x]
                    bin_idx = int(angle / (180 / n_bins)) % n_bins
                    hist[bin_idx] += mag
            
            hog[i, j] = hist
    
    return hog.flatten()
```

## Model Architecture

### Custom CNN Architecture

The system includes a custom CNN architecture specifically designed for AI image detection.

#### Architecture Details

```python
class AIImageDetectionCNN(nn.Module):
    def __init__(self, input_channels=3, num_classes=2, feature_dim=512):
        super().__init__()
        
        # Feature extraction backbone
        self.backbone = nn.Sequential(
            # First block
            nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # Residual-like blocks
            self._make_layer(64, 128, 2, stride=1),
            self._make_layer(128, 256, 2, stride=2),
            self._make_layer(256, 512, 2, stride=2),
            self._make_layer(512, feature_dim, 2, stride=2),
        )
        
        # Attention mechanism
        self.attention = SpatialAttentionModule()
        
        # Feature fusion
        self.feature_fusion = FeatureFusionModule()
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
```

#### Key Features
- **Residual-like blocks**: Improved gradient flow
- **Attention mechanism**: Focus on important regions
- **Feature fusion**: Multi-scale feature combination
- **Dropout regularization**: Prevent overfitting

### Pretrained Models

The system supports various pretrained models for transfer learning.

#### Supported Architectures
- **ResNet**: ResNet18, ResNet34, ResNet50, ResNet101
- **EfficientNet**: EfficientNet-B0, B1, B2
- **Vision Transformer**: ViT-B/16, ViT-B/32

#### Implementation Example

```python
class ResNetBasedModel(nn.Module):
    def __init__(self, model_name='resnet50', num_classes=2, pretrained=True):
        super().__init__()
        
        # Load pretrained ResNet
        if model_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        elif model_name == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        
        # Remove original classifier
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Add custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
```

### Hybrid Architecture

The system includes a hybrid architecture that combines CNN features with extracted pixel-wise features.

```python
class HybridCNN(nn.Module):
    def __init__(self, input_channels=3, num_classes=2, 
                 feature_dim=512, pixel_feature_dim=100):
        super().__init__()
        
        # CNN backbone
        self.cnn_backbone = AIImageDetectionCNN(
            input_channels=input_channels,
            num_classes=feature_dim,
            feature_dim=feature_dim
        )
        
        # Pixel feature processor
        self.pixel_feature_processor = nn.Sequential(
            nn.Linear(pixel_feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(feature_dim + 128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
```

## Training Pipeline

### K-Fold Cross-Validation

The system implements robust k-fold cross-validation for reliable model evaluation.

#### Implementation Details

```python
class KFoldTrainer:
    def __init__(self, k_folds=5, use_stratified=True, random_state=42):
        self.k_folds = k_folds
        self.use_stratified = use_stratified
        self.random_state = random_state
        
        if use_stratified:
            self.kfold = StratifiedKFold(
                n_splits=k_folds,
                shuffle=True,
                random_state=random_state
            )
        else:
            self.kfold = KFold(
                n_splits=k_folds,
                shuffle=True,
                random_state=random_state
            )
    
    def cross_validate(self, dataset, labels, training_config):
        results = []
        
        for fold, (train_indices, val_indices) in enumerate(
            self.kfold.split(dataset, labels)
        ):
            # Create fold datasets
            train_subset = Subset(dataset, train_indices)
            val_subset = Subset(dataset, val_indices)
            
            # Train model for this fold
            fold_result = self.train_fold(
                train_subset, val_subset, fold, training_config
            )
            results.append(fold_result)
        
        return self._calculate_cv_statistics(results)
```

### Training Configuration

#### Optimizer Settings
```python
training_config = {
    'learning_rate': 1e-4,
    'weight_decay': 1e-4,
    'optimizer_type': 'adamw',  # adam, adamw, sgd
    'scheduler_type': 'cosine',  # cosine, step, plateau
    'criterion_type': 'cross_entropy',  # cross_entropy, focal, label_smoothing
    'num_epochs': 100,
    'batch_size': 32,
    'early_stopping_patience': 20
}
```

#### Loss Functions

**Focal Loss** for handling class imbalance:
```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()
```

**Label Smoothing** for regularization:
```python
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, inputs, targets):
        log_preds = F.log_softmax(inputs, dim=1)
        targets = targets.unsqueeze(1)
        
        # Create smoothed targets
        n_classes = inputs.size(1)
        smoothed_targets = torch.zeros_like(log_preds)
        smoothed_targets.fill_(self.smoothing / (n_classes - 1))
        smoothed_targets.scatter_(1, targets, 1 - self.smoothing)
        
        loss = -smoothed_targets * log_preds
        return loss.sum(dim=1).mean()
```

### Mixed Precision Training

The system supports mixed precision training for improved performance and memory efficiency.

```python
class ModelTrainer:
    def __init__(self, use_mixed_precision=True):
        self.use_mixed_precision = use_mixed_precision
        if use_mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()
    
    def train_epoch(self, train_loader, epoch):
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_mixed_precision:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
```

## Evaluation Framework

### Comprehensive Metrics

The system provides comprehensive evaluation metrics for thorough model assessment.

#### Core Metrics
```python
def calculate_metrics(y_true, y_pred, y_prob=None):
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # Per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None)
    recall_per_class = recall_score(y_true, y_pred, average=None)
    f1_per_class = f1_score(y_true, y_pred, average=None)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'precision_per_class': precision_per_class.tolist(),
        'recall_per_class': recall_per_class.tolist(),
        'f1_per_class': f1_per_class.tolist(),
        'confusion_matrix': cm.tolist()
    }
    
    # Probability-based metrics
    if y_prob is not None:
        if len(np.unique(y_true)) == 2:
            auc = roc_auc_score(y_true, y_prob[:, 1])
            ap = average_precision_score(y_true, y_prob[:, 1])
            metrics['auc'] = auc
            metrics['average_precision'] = ap
    
    return metrics
```

### Robustness Testing

The system includes comprehensive robustness testing for various image transformations.

#### Noise Robustness
```python
def test_noise_robustness(self, noise_types=['gaussian', 'salt_pepper'], 
                         noise_intensities=[0.01, 0.05, 0.1, 0.2]):
    results = {}
    
    for noise_type in noise_types:
        noise_results = {}
        for intensity in noise_intensities:
            # Apply noise to test set
            noisy_predictions = []
            noisy_labels = []
            
            for images, labels in self.test_loader:
                # Apply noise
                noisy_images = apply_noise(images, noise_type, intensity)
                
                # Get predictions
                with torch.no_grad():
                    outputs = self.classifier.model(noisy_images)
                    predictions = torch.argmax(outputs, dim=1)
                
                noisy_predictions.extend(predictions.cpu().numpy())
                noisy_labels.extend(labels.numpy())
            
            # Calculate metrics
            metrics = calculate_metrics(noisy_labels, noisy_predictions)
            noise_results[intensity] = metrics
        
        results[noise_type] = noise_results
    
    return results
```

#### Compression Robustness
```python
def test_compression_robustness(self, quality_levels=[95, 90, 80, 70, 60, 50]):
    results = {}
    
    for quality in quality_levels:
        compressed_predictions = []
        compressed_labels = []
        
        for images, labels in self.test_loader:
            # Apply compression
            compressed_images = apply_compression(images, quality)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.classifier.model(compressed_images)
                predictions = torch.argmax(outputs, dim=1)
            
            compressed_predictions.extend(predictions.cpu().numpy())
            compressed_labels.extend(labels.numpy())
        
        # Calculate metrics
        metrics = calculate_metrics(compressed_labels, compressed_predictions)
        results[quality] = metrics
    
    return results
```

### Visualization Tools

The system provides comprehensive visualization tools for result analysis.

#### ROC Curve
```python
def plot_roc_curve(y_true, y_prob, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return plt.gcf()
```

#### Training History
```python
def plot_training_history(history, save_path=None):
    epochs = [h['epoch'] for h in history]
    train_loss = [h['train_metrics']['loss'] for h in history]
    val_loss = [h['val_metrics']['loss'] for h in history]
    train_acc = [h['train_metrics']['accuracy'] for h in history]
    val_acc = [h['val_metrics']['accuracy'] for h in history]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss plot
    ax1.plot(epochs, train_loss, label='Train Loss')
    ax1.plot(epochs, val_loss, label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, train_acc, label='Train Accuracy')
    ax2.plot(epochs, val_acc, label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig
```

## Performance Optimization

### GPU Acceleration

The system is optimized for GPU acceleration with automatic device detection.

```python
class ModelTrainer:
    def __init__(self, device='auto'):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

### Memory Optimization

#### Gradient Accumulation
```python
def train_with_gradient_accumulation(self, train_loader, accumulation_steps=4):
    self.model.train()
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        # Forward pass
        outputs = self.model(images)
        loss = self.criterion(outputs, labels) / accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights every accumulation_steps
        if (batch_idx + 1) % accumulation_steps == 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
```

#### Model Pruning
```python
def prune_model(self, model, pruning_ratio=0.2):
    import torch.nn.utils.prune as prune
    
    # Prune convolutional layers
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=pruning_ratio)
            prune.remove(module, 'weight')
    
    return model
```

### Inference Optimization

#### Model Quantization
```python
def quantize_model(self, model):
    # Dynamic quantization
    quantized_model = torch.quantization.quantize_dynamic(
        model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8
    )
    return quantized_model
```

#### TorchScript Optimization
```python
def optimize_for_inference(self, model, example_input):
    # Convert to TorchScript
    model.eval()
    traced_model = torch.jit.trace(model, example_input)
    
    # Optimize
    optimized_model = torch.jit.optimize_for_inference(traced_model)
    
    return optimized_model
```

## Deployment Guide

### Docker Deployment

#### Dockerfile
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create upload directory
RUN mkdir -p web_app/uploads

# Expose port
EXPOSE 5000

# Run application
CMD ["python", "web_app/app.py"]
```

#### Docker Compose
```yaml
version: '3.8'

services:
  ai-image-detection:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    environment:
      - FLASK_ENV=production
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### Production Deployment

#### Gunicorn Configuration
```python
# gunicorn_config.py
bind = "0.0.0.0:5000"
workers = 4
worker_class = "sync"
worker_connections = 1000
timeout = 30
keepalive = 2
max_requests = 1000
max_requests_jitter = 100
preload_app = True
```

#### Nginx Configuration
```nginx
server {
    listen 80;
    server_name your-domain.com;
    
    client_max_body_size 16M;
    
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
    
    location /static {
        alias /path/to/your/app/web_app/static;
        expires 1y;
        add_header Cache-Control "public, immutable";
    }
}
```

### Monitoring and Logging

#### Application Monitoring
```python
import logging
from logging.handlers import RotatingFileHandler

def setup_logging(app):
    if not app.debug:
        file_handler = RotatingFileHandler(
            'logs/ai_image_detection.log',
            maxBytes=10240000,
            backupCount=10
        )
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
        ))
        file_handler.setLevel(logging.INFO)
        app.logger.addHandler(file_handler)
        app.logger.setLevel(logging.INFO)
        app.logger.info('AI Image Detection startup')
```

#### Performance Monitoring
```python
import time
from functools import wraps

def monitor_performance(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        # Log performance metrics
        app.logger.info(f"{func.__name__} took {end_time - start_time:.2f} seconds")
        
        return result
    return wrapper

# Usage
@monitor_performance
def classify_image(image):
    # Classification logic
    pass
```

### Security Considerations

#### Input Validation
```python
def validate_image_file(file):
    # Check file extension
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
    if not ('.' in file.filename and 
            file.filename.rsplit('.', 1)[1].lower() in allowed_extensions):
        raise ValueError("Invalid file type")
    
    # Check file size
    if file.content_length > 16 * 1024 * 1024:
        raise ValueError("File too large")
    
    # Check file content
    try:
        image = Image.open(file)
        image.verify()
    except Exception:
        raise ValueError("Invalid image file")
    
    return True
```

#### Rate Limiting
```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(
    app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

@app.route('/api/classify', methods=['POST'])
@limiter.limit("10 per minute")
def classify_image():
    # Classification logic
    pass
```

This technical documentation provides comprehensive information about the system's architecture, implementation details, and deployment considerations. It serves as a reference for developers working with the codebase and for those interested in understanding the technical aspects of the AI-Generated Image Detection system.
