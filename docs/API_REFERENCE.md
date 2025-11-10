# API Reference

## Overview

The AI-Generated Image Detection system provides a RESTful API for classifying images as real or AI-generated. The API supports both single image classification and batch processing.

## Base URL

```
http://localhost:5000
```

## Authentication

Currently, no authentication is required. All endpoints are publicly accessible.

## Endpoints

### 1. Single Image Classification

**POST** `/api/classify`

Classify a single image as real or AI-generated.

#### Request

**Content-Type:** `multipart/form-data`

**Parameters:**
- `file` (file, required): Image file to classify
  - Supported formats: PNG, JPG, JPEG, GIF, BMP, TIFF
  - Maximum size: 16MB

#### Response

**Success (200 OK):**
```json
{
  "success": true,
  "prediction": "Real",
  "confidence": 0.95,
  "probabilities": {
    "Real": 0.95,
    "AI-Generated": 0.05
  }
}
```

**Error (400 Bad Request):**
```json
{
  "error": "Invalid file type"
}
```

**Error (500 Internal Server Error):**
```json
{
  "error": "Server error: Error processing image"
}
```

#### Example Usage

**cURL:**
```bash
curl -X POST -F "file=@image.jpg" http://localhost:5000/api/classify
```

**Python:**
```python
import requests

url = "http://localhost:5000/api/classify"
files = {"file": open("image.jpg", "rb")}
response = requests.post(url, files=files)
result = response.json()
print(result)
```

**JavaScript:**
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);

fetch('/api/classify', {
    method: 'POST',
    body: formData
})
.then(response => response.json())
.then(data => console.log(data));
```

### 2. Batch Image Classification

**POST** `/api/batch_classify`

Classify multiple images in a single request.

#### Request

**Content-Type:** `multipart/form-data`

**Parameters:**
- `files` (file[], required): Array of image files to classify
  - Supported formats: PNG, JPG, JPEG, GIF, BMP, TIFF
  - Maximum size per file: 16MB

#### Response

**Success (200 OK):**
```json
{
  "success": true,
  "results": [
    {
      "success": true,
      "prediction": "Real",
      "confidence": 0.95,
      "probabilities": {
        "Real": 0.95,
        "AI-Generated": 0.05
      },
      "filename": "image1.jpg"
    },
    {
      "success": false,
      "error": "Could not load image",
      "filename": "image2.jpg"
    }
  ],
  "total_processed": 2
}
```

#### Example Usage

**cURL:**
```bash
curl -X POST -F "files=@image1.jpg" -F "files=@image2.jpg" http://localhost:5000/api/batch_classify
```

**Python:**
```python
import requests

url = "http://localhost:5000/api/batch_classify"
files = [
    ("files", open("image1.jpg", "rb")),
    ("files", open("image2.jpg", "rb"))
]
response = requests.post(url, files=files)
result = response.json()
print(result)
```

### 3. Model Information

**GET** `/api/model_info`

Get information about the loaded model.

#### Response

**Success (200 OK):**
```json
{
  "model_name": "AIImageDetectionCNN",
  "total_parameters": 1234567,
  "trainable_parameters": 1234567,
  "model_size_mb": 4.7,
  "model_type": "custom",
  "model_config": {
    "input_channels": 3,
    "num_classes": 2,
    "feature_dim": 512
  },
  "class_names": ["Real", "AI-Generated"]
}
```

#### Example Usage

**cURL:**
```bash
curl http://localhost:5000/api/model_info
```

**Python:**
```python
import requests

response = requests.get("http://localhost:5000/api/model_info")
model_info = response.json()
print(f"Model: {model_info['model_name']}")
print(f"Parameters: {model_info['total_parameters']:,}")
```

### 4. Health Check

**GET** `/api/health`

Check the health status of the API.

#### Response

**Success (200 OK):**
```json
{
  "status": "healthy",
  "classifier_loaded": true
}
```

#### Example Usage

**cURL:**
```bash
curl http://localhost:5000/api/health
```

### 5. File Upload

**POST** `/api/upload`

Upload a file to the server (for testing purposes).

#### Request

**Content-Type:** `multipart/form-data`

**Parameters:**
- `file` (file, required): File to upload

#### Response

**Success (200 OK):**
```json
{
  "success": true,
  "filename": "uploaded_image.jpg",
  "file_path": "uploads/uploaded_image.jpg"
}
```

## Error Codes

| Code | Description |
|------|-------------|
| 400 | Bad Request - Invalid input or missing parameters |
| 413 | Payload Too Large - File size exceeds 16MB limit |
| 500 | Internal Server Error - Server-side error |

## Rate Limiting

Currently, no rate limiting is implemented. However, for production use, consider implementing rate limiting to prevent abuse.

## CORS

Cross-Origin Resource Sharing (CORS) is enabled for all origins. This allows the API to be used from web applications running on different domains.

## File Size Limits

- Maximum file size: 16MB
- Supported image formats: PNG, JPG, JPEG, GIF, BMP, TIFF

## Response Format

All API responses follow a consistent format:

**Success Response:**
```json
{
  "success": true,
  "data": { ... }
}
```

**Error Response:**
```json
{
  "error": "Error message describing what went wrong"
}
```

## SDK Examples

### Python SDK

```python
import requests
from typing import List, Dict, Any

class AIImageDetectorAPI:
    def __init__(self, base_url: str = "http://localhost:5000"):
        self.base_url = base_url
    
    def classify_image(self, image_path: str) -> Dict[str, Any]:
        """Classify a single image."""
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{self.base_url}/api/classify", files=files)
            return response.json()
    
    def classify_batch(self, image_paths: List[str]) -> Dict[str, Any]:
        """Classify multiple images."""
        files = []
        for path in image_paths:
            files.append(('files', open(path, 'rb')))
        
        response = requests.post(f"{self.base_url}/api/batch_classify", files=files)
        
        # Close file handles
        for _, file_handle in files:
            file_handle.close()
        
        return response.json()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        response = requests.get(f"{self.base_url}/api/model_info")
        return response.json()
    
    def health_check(self) -> Dict[str, Any]:
        """Check API health."""
        response = requests.get(f"{self.base_url}/api/health")
        return response.json()

# Usage example
api = AIImageDetectorAPI()

# Classify single image
result = api.classify_image("test_image.jpg")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")

# Classify multiple images
results = api.classify_batch(["image1.jpg", "image2.jpg"])
for result in results['results']:
    print(f"{result['filename']}: {result['prediction']}")
```

### JavaScript SDK

```javascript
class AIImageDetectorAPI {
    constructor(baseUrl = 'http://localhost:5000') {
        this.baseUrl = baseUrl;
    }
    
    async classifyImage(file) {
        const formData = new FormData();
        formData.append('file', file);
        
        const response = await fetch(`${this.baseUrl}/api/classify`, {
            method: 'POST',
            body: formData
        });
        
        return await response.json();
    }
    
    async classifyBatch(files) {
        const formData = new FormData();
        files.forEach(file => {
            formData.append('files', file);
        });
        
        const response = await fetch(`${this.baseUrl}/api/batch_classify`, {
            method: 'POST',
            body: formData
        });
        
        return await response.json();
    }
    
    async getModelInfo() {
        const response = await fetch(`${this.baseUrl}/api/model_info`);
        return await response.json();
    }
    
    async healthCheck() {
        const response = await fetch(`${this.baseUrl}/api/health`);
        return await response.json();
    }
}

// Usage example
const api = new AIImageDetectorAPI();

// Classify single image
const fileInput = document.getElementById('fileInput');
const file = fileInput.files[0];
const result = await api.classifyImage(file);
console.log(`Prediction: ${result.prediction}`);
console.log(`Confidence: ${(result.confidence * 100).toFixed(2)}%`);
```

## Testing

### Using Postman

1. Import the following collection:

```json
{
  "info": {
    "name": "AI Image Detection API",
    "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
  },
  "item": [
    {
      "name": "Classify Image",
      "request": {
        "method": "POST",
        "header": [],
        "body": {
          "mode": "formdata",
          "formdata": [
            {
              "key": "file",
              "type": "file",
              "src": []
            }
          ]
        },
        "url": {
          "raw": "{{base_url}}/api/classify",
          "host": ["{{base_url}}"],
          "path": ["api", "classify"]
        }
      }
    },
    {
      "name": "Get Model Info",
      "request": {
        "method": "GET",
        "header": [],
        "url": {
          "raw": "{{base_url}}/api/model_info",
          "host": ["{{base_url}}"],
          "path": ["api", "model_info"]
        }
      }
    }
  ],
  "variable": [
    {
      "key": "base_url",
      "value": "http://localhost:5000"
    }
  ]
}
```

### Using curl

```bash
# Test health endpoint
curl http://localhost:5000/api/health

# Test model info
curl http://localhost:5000/api/model_info

# Test image classification
curl -X POST -F "file=@test_image.jpg" http://localhost:5000/api/classify

# Test batch classification
curl -X POST -F "files=@image1.jpg" -F "files=@image2.jpg" http://localhost:5000/api/batch_classify
```

## Troubleshooting

### Common Issues

1. **"Invalid file type" error**
   - Ensure the uploaded file is a supported image format (PNG, JPG, JPEG, GIF, BMP, TIFF)
   - Check that the file extension matches the actual file content

2. **"File too large" error**
   - Reduce the image file size to under 16MB
   - Consider compressing the image before upload

3. **"Could not load image" error**
   - The image file may be corrupted
   - Try with a different image file

4. **Connection errors**
   - Ensure the server is running on the correct port
   - Check firewall settings
   - Verify the base URL is correct

### Performance Tips

1. **Image preprocessing**: Resize large images before upload to reduce processing time
2. **Batch processing**: Use batch endpoints for multiple images to reduce overhead
3. **Caching**: Cache model predictions for identical images if possible

## Support

For technical support or questions about the API, please refer to the project documentation or create an issue in the project repository.
