"""
Firebase Firestore database utilities for AI image detection.
Replaced PostgreSQL with Cloud Firestore for better scalability.
"""

import os
from typing import Optional
from datetime import datetime

try:
    import firebase_admin
    from firebase_admin import credentials, firestore, storage
    FIREBASE_AVAILABLE = True
except ImportError:
    FIREBASE_AVAILABLE = False
    print("[WARNING] firebase-admin not installed. Install: pip install firebase-admin")

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Global Firebase instances
_db = None
_storage_bucket = None
_firebase_initialized = False


def ensure_database_exists() -> None:
    """
    Initialize Firebase (replaces PostgreSQL database creation).
    This is called for compatibility with existing code.
    """
    initialize_firebase()


def init_results_table() -> None:
    """
    Initialize Firestore collection (replaces PostgreSQL table creation).
    Firestore doesn't require explicit schema creation.
    """
    initialize_firebase()
    print("[Firebase] Collection ready (no explicit schema needed)")


def get_pg_connection():
    """
    Compatibility function - not used with Firebase.
    Returns None to maintain API compatibility.
    """
    return None


def initialize_firebase():
    """
    Initialize Firebase Admin SDK.
    
    Requires:
    - FIREBASE_CREDENTIALS_PATH: Path to service account JSON file
    - FIREBASE_STORAGE_BUCKET (optional): Storage bucket name
    """
    global _db, _storage_bucket, _firebase_initialized
    
    if _firebase_initialized:
        return True
    
    if not FIREBASE_AVAILABLE:
        print("[ERROR] Firebase Admin SDK not installed!")
        print("Install it with: pip install firebase-admin")
        return False
    
    try:
        # Get credentials path from environment
        cred_path = os.getenv('FIREBASE_CREDENTIALS_PATH')
        storage_bucket = os.getenv('FIREBASE_STORAGE_BUCKET')
        
        if not cred_path:
            print("[WARNING] FIREBASE_CREDENTIALS_PATH not set in .env")
            print("Firebase will not be available. Add your service account JSON path to .env")
            return False
        
        if not os.path.exists(cred_path):
            print(f"[ERROR] Firebase credentials file not found: {cred_path}")
            return False
        
        # Initialize Firebase Admin
        cred = credentials.Certificate(cred_path)
        
        # Initialize with storage bucket if provided
        if storage_bucket:
            firebase_admin.initialize_app(cred, {
                'storageBucket': storage_bucket
            })
            _storage_bucket = storage.bucket()
            print(f"[Firebase] Initialized with storage bucket: {storage_bucket}")
        else:
            firebase_admin.initialize_app(cred)
            print("[Firebase] Initialized (no storage bucket configured)")
        
        # Get Firestore client
        _db = firestore.client()
        _firebase_initialized = True
        
        print("[Firebase] Successfully connected to Firestore")
        return True
        
    except Exception as e:
        print(f"[Firebase] Initialization failed: {e}")
        print("\nSetup Instructions:")
        print("1. Download service account JSON from Firebase Console")
        print("2. Save it in your project directory")
        print("3. Add to .env: FIREBASE_CREDENTIALS_PATH=path/to/serviceAccountKey.json")
        return False


def get_firestore_client():
    """
    Get Firestore client instance.
    Initializes Firebase if not already done.
    """
    if not _firebase_initialized:
        initialize_firebase()
    return _db


def save_image_result(filename: str, prediction: str, confidence: float, 
                      image_data: bytes, file_size: int, width: int, height: int) -> str:
    """
    Save image classification result to Firestore.
    
    Args:
        filename: Name of the uploaded file
        prediction: Classification prediction
        confidence: Prediction confidence
        image_data: Binary image data
        file_size: Size of the file in bytes
        width: Image width in pixels
        height: Image height in pixels
        
    Returns:
        Document ID of the inserted record (string instead of int for Firestore)
    """
    try:
        if not _firebase_initialized:
            if not initialize_firebase():
                print("[ERROR] Cannot save result - Firebase not initialized")
                return "error_no_firebase"
        
        db = get_firestore_client()
        
        # Prepare document data
        result_data = {
            'filename': filename,
            'prediction': prediction,
            'confidence': confidence,
            'created_at': firestore.SERVER_TIMESTAMP,
            'file_size': file_size,
            'image_width': width,
            'image_height': height,
            'has_image': False
        }
        
        # Store image in Cloud Storage if available
        if image_data and _storage_bucket:
            try:
                # Generate unique filename
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                storage_filename = f"images/{timestamp}_{filename}"
                
                # Upload to Cloud Storage
                blob = _storage_bucket.blob(storage_filename)
                blob.upload_from_string(image_data)
                
                # Store storage path in Firestore
                result_data['storage_path'] = storage_filename
                result_data['has_image'] = True
                
                print(f"[Firebase] Image uploaded to storage: {storage_filename}")
                
            except Exception as storage_error:
                print(f"[Firebase] Storage upload failed: {storage_error}")
                # Continue without image storage
        
        # Add to Firestore
        doc_ref = db.collection('image_results').add(result_data)
        doc_id = doc_ref[1].id
        
        print(f"[Firebase] Saved result with ID: {doc_id}")
        return doc_id
        
    except Exception as e:
        print(f"[Firebase] Error saving result: {e}")
        return "error"


def get_image_by_id(image_id) -> Optional[dict]:
    """
    Retrieve image and metadata by ID.
    
    Args:
        image_id: ID of the image record (string for Firestore)
        
    Returns:
        Dictionary with image data and metadata, or None if not found
    """
    try:
        if not _firebase_initialized:
            if not initialize_firebase():
                return None
        
        db = get_firestore_client()
        
        # Convert to string if integer (for compatibility)
        image_id = str(image_id)
        
        doc_ref = db.collection('image_results').document(image_id)
        doc = doc_ref.get()
        
        if not doc.exists:
            return None
        
        result = doc.to_dict()
        result['id'] = doc.id
        
        # Get image data from Cloud Storage if available
        if result.get('has_image') and result.get('storage_path') and _storage_bucket:
            try:
                blob = _storage_bucket.blob(result['storage_path'])
                if blob.exists():
                    result['image_data'] = blob.download_as_bytes()
                    print(f"[Firebase] Retrieved image from storage")
            except Exception as e:
                print(f"[Firebase] Error retrieving image: {e}")
        
        return result
        
    except Exception as e:
        print(f"[Firebase] Error retrieving result: {e}")
        return None


def get_recent_results(limit: int = 10) -> list:
    """
    Get recent analysis results.
    
    Args:
        limit: Maximum number of results to return
        
    Returns:
        List of result dictionaries
    """
    try:
        if not _firebase_initialized:
            if not initialize_firebase():
                return []
        
        db = get_firestore_client()
        
        # Query recent results
        results_ref = db.collection('image_results')
        query = results_ref.order_by('created_at', direction=firestore.Query.DESCENDING).limit(limit)
        docs = query.stream()
        
        results = []
        for doc in docs:
            result = doc.to_dict()
            result['id'] = doc.id
            results.append(result)
        
        return results
        
    except Exception as e:
        print(f"[Firebase] Error getting recent results: {e}")
        return []
