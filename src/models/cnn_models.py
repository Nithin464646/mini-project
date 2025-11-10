"""
CNN model architectures for AI-generated image detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional, Dict, Any, Tuple
import math


class AIImageDetectionCNN(nn.Module):
    """
    Custom CNN architecture specifically designed for AI-generated image detection.
    Combines traditional CNN layers with attention mechanisms and feature fusion.
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 2,
        feature_dim: int = 512,
        dropout_rate: float = 0.5,
        use_attention: bool = True,
        use_feature_fusion: bool = True
    ):
        """
        Initialize the CNN model.
        
        Args:
            input_channels: Number of input channels (3 for RGB)
            num_classes: Number of output classes (2 for binary classification)
            feature_dim: Dimension of final feature vector
            dropout_rate: Dropout rate for regularization
            use_attention: Whether to use attention mechanism
            use_feature_fusion: Whether to use feature fusion
        """
        super(AIImageDetectionCNN, self).__init__()
        
        self.use_attention = use_attention
        self.use_feature_fusion = use_feature_fusion
        self.feature_dim = feature_dim
        
        # Feature extraction backbone
        self.backbone = self._build_backbone(input_channels)
        
        # Attention mechanism
        if self.use_attention:
            self.attention = SpatialAttentionModule()
        
        # Feature fusion
        if self.use_feature_fusion:
            self.feature_fusion = FeatureFusionModule()
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _build_backbone(self, input_channels: int) -> nn.Module:
        """Build the feature extraction backbone."""
        return nn.Sequential(
            # First block
            nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            # Second block
            self._make_layer(64, 128, 2, stride=1),
            
            # Third block
            self._make_layer(128, 256, 2, stride=2),
            
            # Fourth block
            self._make_layer(256, 512, 2, stride=2),
            
            # Fifth block
            self._make_layer(512, self.feature_dim, 2, stride=2),
        )
    
    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1) -> nn.Module:
        """Make a residual-like layer."""
        layers = []
        
        # First block with potential stride
        layers.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        )
        
        # Additional blocks
        for _ in range(1, blocks):
            layers.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
            )
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Feature extraction
        features = self.backbone(x)
        
        # Apply attention if enabled
        if self.use_attention:
            features = self.attention(features)
        
        # Apply feature fusion if enabled
        if self.use_feature_fusion:
            features = self.feature_fusion(features)
        
        # Global average pooling
        features = self.global_avg_pool(features)
        features = features.view(features.size(0), -1)
        
        # Classification
        output = self.classifier(features)
        
        return output


class SpatialAttentionModule(nn.Module):
    """
    Spatial attention module to focus on important regions.
    """
    
    def __init__(self, kernel_size: int = 7):
        super(SpatialAttentionModule, self).__init__()
        
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply spatial attention."""
        # Calculate channel-wise statistics
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate and apply convolution
        attention = torch.cat([avg_out, max_out], dim=1)
        attention = self.conv(attention)
        attention = self.sigmoid(attention)
        
        # Apply attention
        return x * attention


class FeatureFusionModule(nn.Module):
    """
    Feature fusion module to combine multi-scale features.
    """
    
    def __init__(self, in_channels: int = 512):
        super(FeatureFusionModule, self).__init__()
        
        self.conv1x1 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=1, bias=False)
        self.conv3x3 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=1, bias=False)
        self.conv5x5 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=5, padding=2, bias=False)
        self.conv7x7 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=7, padding=3, bias=False)
        
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply feature fusion."""
        # Multi-scale feature extraction
        feat1 = self.conv1x1(x)
        feat3 = self.conv3x3(x)
        feat5 = self.conv5x5(x)
        feat7 = self.conv7x7(x)
        
        # Concatenate features
        fused = torch.cat([feat1, feat3, feat5, feat7], dim=1)
        
        # Apply batch normalization and activation
        fused = self.bn(fused)
        fused = self.relu(fused)
        
        return fused


class HybridCNN(nn.Module):
    """
    Hybrid CNN that combines traditional CNN with extracted pixel-wise features.
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 2,
        feature_dim: int = 512,
        pixel_feature_dim: int = 100,
        dropout_rate: float = 0.5
    ):
        """
        Initialize hybrid CNN.
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output classes
            feature_dim: CNN feature dimension
            pixel_feature_dim: Pixel-wise feature dimension
            dropout_rate: Dropout rate
        """
        super(HybridCNN, self).__init__()
        
        # CNN backbone
        self.cnn_backbone = AIImageDetectionCNN(
            input_channels=input_channels,
            num_classes=feature_dim,
            feature_dim=feature_dim,
            dropout_rate=dropout_rate
        )
        
        # Pixel feature processor
        self.pixel_feature_processor = nn.Sequential(
            nn.Linear(pixel_feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(feature_dim + 128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x: torch.Tensor, pixel_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with both image and pixel features.
        
        Args:
            x: Input image tensor
            pixel_features: Extracted pixel-wise features
            
        Returns:
            Classification output
        """
        # Extract CNN features
        cnn_features = self.cnn_backbone.backbone(x)
        cnn_features = self.cnn_backbone.global_avg_pool(cnn_features)
        cnn_features = cnn_features.view(cnn_features.size(0), -1)
        
        # Process pixel features
        pixel_features_processed = self.pixel_feature_processor(pixel_features)
        
        # Fuse features
        fused_features = torch.cat([cnn_features, pixel_features_processed], dim=1)
        
        # Final classification
        output = self.feature_fusion(fused_features)
        
        return output


class ResNetBasedModel(nn.Module):
    """
    ResNet-based model for AI image detection.
    """
    
    def __init__(
        self,
        model_name: str = 'resnet50',
        num_classes: int = 2,
        pretrained: bool = True,
        feature_dim: int = 2048,
        dropout_rate: float = 0.5
    ):
        """
        Initialize ResNet-based model.
        
        Args:
            model_name: ResNet model name ('resnet18', 'resnet34', 'resnet50', 'resnet101')
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            feature_dim: Feature dimension
            dropout_rate: Dropout rate
        """
        super(ResNetBasedModel, self).__init__()
        
        # Load pretrained ResNet
        if model_name == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet34':
            self.backbone = models.resnet34(pretrained=pretrained)
            feature_dim = 512
        elif model_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        elif model_name == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Remove the original classifier
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Add custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        output = self.classifier(features)
        return output


class EfficientNetBasedModel(nn.Module):
    """
    EfficientNet-based model for AI image detection.
    """
    
    def __init__(
        self,
        model_name: str = 'efficientnet_b0',
        num_classes: int = 2,
        pretrained: bool = True,
        dropout_rate: float = 0.5
    ):
        """
        Initialize EfficientNet-based model.
        
        Args:
            model_name: EfficientNet model name
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            dropout_rate: Dropout rate
        """
        super(EfficientNetBasedModel, self).__init__()
        
        # Load pretrained EfficientNet
        if model_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            feature_dim = 1280
        elif model_name == 'efficientnet_b1':
            self.backbone = models.efficientnet_b1(pretrained=pretrained)
            feature_dim = 1280
        elif model_name == 'efficientnet_b2':
            self.backbone = models.efficientnet_b2(pretrained=pretrained)
            feature_dim = 1408
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Remove the original classifier
        self.backbone.classifier = nn.Identity()
        
        # Add custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        output = self.classifier(features)
        return output


class VisionTransformerModel(nn.Module):
    """
    Vision Transformer model for AI image detection.
    """
    
    def __init__(
        self,
        model_name: str = 'vit_b_16',
        num_classes: int = 2,
        pretrained: bool = True,
        dropout_rate: float = 0.5
    ):
        """
        Initialize Vision Transformer model.
        
        Args:
            model_name: ViT model name
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            dropout_rate: Dropout rate
        """
        super(VisionTransformerModel, self).__init__()
        
        # Load pretrained ViT
        if model_name == 'vit_b_16':
            self.backbone = models.vit_b_16(pretrained=pretrained)
            feature_dim = 768
        elif model_name == 'vit_b_32':
            self.backbone = models.vit_b_32(pretrained=pretrained)
            feature_dim = 768
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Remove the original classifier
        self.backbone.heads = nn.Identity()
        
        # Add custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        output = self.classifier(features)
        return output


def create_model(
    model_type: str = 'custom',
    model_config: Optional[Dict[str, Any]] = None
) -> nn.Module:
    """
    Create a model based on the specified type and configuration.
    
    Args:
        model_type: Type of model ('custom', 'resnet', 'efficientnet', 'vit', 'hybrid')
        model_config: Model configuration dictionary
        
    Returns:
        Initialized model
    """
    if model_config is None:
        model_config = {}
    
    if model_type == 'custom':
        return AIImageDetectionCNN(**model_config)
    elif model_type == 'resnet':
        return ResNetBasedModel(**model_config)
    elif model_type == 'efficientnet':
        return EfficientNetBasedModel(**model_config)
    elif model_type == 'vit':
        return VisionTransformerModel(**model_config)
    elif model_type == 'hybrid':
        return HybridCNN(**model_config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get information about the model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with model information
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
        'model_name': model.__class__.__name__
    }


if __name__ == "__main__":
    # Example usage
    import torch
    
    # Create different models
    models_to_test = [
        ('custom', AIImageDetectionCNN),
        ('resnet', lambda: ResNetBasedModel('resnet50')),
        ('efficientnet', lambda: EfficientNetBasedModel('efficientnet_b0')),
        ('vit', lambda: VisionTransformerModel('vit_b_16')),
        ('hybrid', lambda: HybridCNN(pixel_feature_dim=100))
    ]
    
    # Test input
    batch_size = 4
    input_tensor = torch.randn(batch_size, 3, 224, 224)
    pixel_features = torch.randn(batch_size, 100)
    
    for model_name, model_fn in models_to_test:
        print(f"\nTesting {model_name} model:")
        
        try:
            model = model_fn()
            model.eval()
            
            with torch.no_grad():
                if model_name == 'hybrid':
                    output = model(input_tensor, pixel_features)
                else:
                    output = model(input_tensor)
            
            print(f"  Input shape: {input_tensor.shape}")
            print(f"  Output shape: {output.shape}")
            
            # Get model info
            info = get_model_info(model)
            print(f"  Total parameters: {info['total_parameters']:,}")
            print(f"  Model size: {info['model_size_mb']:.2f} MB")
            
        except Exception as e:
            print(f"  Error: {e}")
