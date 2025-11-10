"""
Flask web application for AI-generated image detection.
"""

import os
import sys
import json
import base64
import io
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root and src to path
project_root = Path(__file__).parent.parent
src_path = project_root / 'src'
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(src_path))

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import cv2

from src.models.classifier import AIImageClassifier
from src.utils.preprocessing import preprocess_image
from src.utils.db import init_results_table, ensure_database_exists, save_image_result, get_image_by_id, get_recent_results
from dotenv import load_dotenv


# Initialize Flask app
load_dotenv()
app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global classifier instance
classifier = None
_db_initialized = False


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def load_classifier(model_path: Optional[str] = None) -> AIImageClassifier:
    """Load the AI image classifier."""
    global classifier
    
    if classifier is None:
        try:
            # Try to load from specified path or default
            if model_path and os.path.exists(model_path):
                classifier = AIImageClassifier(model_path=model_path)
            else:
                # Try to find a TensorFlow model in the project root
                tf_model_path = os.path.join(os.path.dirname(__file__), '..', 'ai_image_classifier.h5')
                if os.path.exists(tf_model_path):
                    classifier = AIImageClassifier(model_path=tf_model_path)
                else:
                    # Try to find a model in the models directory
                    models_dir = Path('models')
                    if models_dir.exists():
                        model_files = list(models_dir.glob('*.pth'))
                        if model_files:
                            classifier = AIImageClassifier(model_path=str(model_files[0]))
                        else:
                            # Create a dummy classifier for demo
                            classifier = AIImageClassifier(model_type='custom')
                    else:
                        classifier = AIImageClassifier(model_type='custom')
            
            print(f"Classifier loaded successfully")
        except Exception as e:
            print(f"Error loading classifier: {e}")
            # Fallback to dummy classifier
            classifier = AIImageClassifier(model_type='custom')
    
    # Ensure classifier is not None
    if classifier is None:
        classifier = AIImageClassifier(model_type='custom')
    
    return classifier


def ensure_db_ready():
    global _db_initialized
    if _db_initialized:
        return
    try:
        # Ensure the target database exists, then initialize tables
        ensure_database_exists()
        init_results_table()
        _db_initialized = True
    except Exception as e:
        # Lazy failure; endpoint can still run without DB
        print(f"DB init skipped: {e}")


def process_image_file(file_path: str) -> Dict[str, Any]:
    """Process uploaded image file."""
    try:
        # Load image
        image = cv2.imread(file_path)
        if image is None:
            return {'error': 'Could not load image'}
        
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Read file size and binary data
        file_size = os.path.getsize(file_path)
        with open(file_path, 'rb') as f:
            image_binary = f.read()
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get classifier
        clf = load_classifier()
        
        # Check if classifier is properly loaded
        if clf is None:
            return {'error': 'Classifier not properly initialized'}
        
        # Classify image
        result = clf.classify(image, return_probabilities=True)

        # Persist to DB (best-effort)
        result_id = None
        try:
            ensure_db_ready()
            result_id = save_image_result(
                filename=os.path.basename(file_path),
                prediction=result['prediction'],
                confidence=float(result['confidence']),
                image_data=image_binary,
                file_size=file_size,
                width=width,
                height=height
            )
            print(f"Image saved to database with ID: {result_id}")
        except Exception as db_err:
            print(f"DB insert failed: {db_err}")
        
        return {
            'success': True,
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'probabilities': result['probabilities'],
            'result_id': result_id,
            'image_size': {'width': width, 'height': height},
            'file_size': file_size
        }
    
    except Exception as e:
        return {'error': f'Error processing image: {str(e)}'}


def process_image_data(image_data: str) -> Dict[str, Any]:
    """Process base64 encoded image data."""
    try:
        # Decode base64 image
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to numpy array
        image_np = np.array(image)
        
        # Convert RGBA to RGB if needed
        if image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
        
        # Get classifier
        clf = load_classifier()
        
        # Check if classifier is properly loaded
        if clf is None:
            return {'error': 'Classifier not properly initialized'}
        
        # Classify image
        result = clf.classify(image_np, return_probabilities=True)
        
        return {
            'success': True,
            'prediction': result['prediction'],
            'confidence': result['confidence'],
            'probabilities': result['probabilities']
        }
    
    except Exception as e:
        return {'error': f'Error processing image: {str(e)}'}


@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/api/classify', methods=['POST'])
def classify_image():
    """API endpoint for image classification."""
    try:
        # Check if file was uploaded
        if 'file' in request.files:
            file = request.files['file']
            if file and file.filename and allowed_file(file.filename):
                # Save uploaded file
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                
                # Process image
                result = process_image_file(file_path)
                
                # Clean up uploaded file
                try:
                    os.remove(file_path)
                except:
                    pass
                
                return jsonify(result)
            else:
                return jsonify({'error': 'Invalid file type'}), 400
        
        # Check if image data was sent
        elif request.json and 'image' in request.json:
            image_data = request.json['image']
            result = process_image_data(image_data)
            return jsonify(result)
        
        else:
            return jsonify({'error': 'No image provided'}), 400
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/api/batch_classify', methods=['POST'])
def batch_classify():
    """API endpoint for batch image classification."""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        if not files:
            return jsonify({'error': 'No files provided'}), 400
        
        results = []
        clf = load_classifier()
        
        # Check if classifier is properly loaded
        if clf is None:
            return jsonify({'error': 'Classifier not properly initialized'}), 500
        
        for file in files:
            if file and file.filename and allowed_file(file.filename):
                # Save file temporarily
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                
                # Process image
                result = process_image_file(file_path)
                result['filename'] = filename
                results.append(result)
                
                # Clean up
                try:
                    os.remove(file_path)
                except:
                    pass
        
        return jsonify({
            'success': True,
            'results': results,
            'total_processed': len(results)
        })
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/api/model_info')
def model_info():
    """Get information about the loaded model."""
    try:
        clf = load_classifier()
        # Check if classifier is properly loaded
        if clf is None:
            return jsonify({'error': 'Classifier not properly initialized'}), 500
        info = clf.get_model_info()
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': f'Error getting model info: {str(e)}'}), 500


@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'classifier_loaded': classifier is not None
    })


@app.route('/api/db_test')
def db_test():
    """Quick Firebase connectivity test."""
    try:
        ensure_db_ready()
        # Test Firebase by getting recent results
        from src.utils.db import get_recent_results
        results = get_recent_results(limit=1)
        return jsonify({
            'ok': True, 
            'database': 'Firebase Firestore',
            'status': 'connected',
            'sample_count': len(results)
        })
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload file endpoint."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file and file.filename and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            return jsonify({
                'success': True,
                'filename': filename,
                'file_path': file_path
            })
        else:
            return jsonify({'error': 'Invalid file type'}), 400
    
    except Exception as e:
        return jsonify({'error': f'Upload error: {str(e)}'}), 500


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/api/results/recent', methods=['GET'])
def get_recent():
    """Get recent analysis results."""
    try:
        limit = request.args.get('limit', 10, type=int)
        ensure_db_ready()
        results = get_recent_results(limit=limit)
        return jsonify({
            'success': True,
            'results': results,
            'count': len(results)
        })
    except Exception as e:
        return jsonify({'error': f'Error fetching results: {str(e)}'}), 500


@app.route('/api/results/<int:result_id>', methods=['GET'])
def get_result(result_id):
    """Get a specific result by ID."""
    try:
        ensure_db_ready()
        result = get_image_by_id(result_id)
        if result is None:
            return jsonify({'error': 'Result not found'}), 404
        
        # Convert datetime to string
        if 'created_at' in result and result['created_at']:
            result['created_at'] = result['created_at'].isoformat()
        
        return jsonify({
            'success': True,
            'result': result
        })
    except Exception as e:
        return jsonify({'error': f'Error fetching result: {str(e)}'}), 500


@app.route('/api/results/<int:result_id>/image', methods=['GET'])
def get_result_image(result_id):
    """Get the image data for a specific result."""
    try:
        ensure_db_ready()
        result = get_image_by_id(result_id)
        if result is None:
            return jsonify({'error': 'Result not found'}), 404
        
        if result.get('image_data') is None:
            return jsonify({'error': 'No image data available'}), 404
        
        # Return image as binary with appropriate content type
        from flask import Response
        import mimetypes
        
        # Try to determine content type from filename
        filename = result.get('filename', 'image.jpg')
        content_type = mimetypes.guess_type(filename)[0] or 'image/jpeg'
        
        return Response(
            result['image_data'],
            mimetype=content_type,
            headers={'Content-Disposition': f'inline; filename="{filename}"'}
        )
    except Exception as e:
        return jsonify({'error': f'Error fetching image: {str(e)}'}), 500


@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(e):
    """Handle internal server errors."""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Load classifier on startup
    print("Loading AI image classifier...")
    load_classifier()
    
    # Run the app
    app.run(debug=False, use_reloader=False, host='0.0.0.0', port=5000)
