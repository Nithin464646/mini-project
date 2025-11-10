"""
Firebase Setup and Migration Script
Run this to complete your Firebase setup and test the connection.
"""

import os
import sys
from pathlib import Path

def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(text.center(60))
    print("=" * 60)

def check_env_file():
    """Check if .env file exists and has Firebase config."""
    print_header("CHECKING ENVIRONMENT FILE")
    
    env_file = Path('.env')
    if not env_file.exists():
        print("\n[ERROR] .env file not found!")
        print("\n[ACTION REQUIRED] Create .env file:")
        print("1. Copy the content from YOUR_ENV_FILE.txt")
        print("2. Create a new file named .env in project root")
        print("3. Paste the content")
        return False
    
    # Check if Firebase config is present
    with open(env_file, 'r') as f:
        content = f.read()
    
    if 'FIREBASE_CREDENTIALS_PATH' not in content:
        print("\n[ERROR] .env file doesn't have Firebase configuration!")
        print("\n[ACTION REQUIRED] Update your .env file with Firebase config")
        print("See YOUR_ENV_FILE.txt for the correct format")
        return False
    
    print("\n[SUCCESS] .env file exists with Firebase configuration")
    return True

def check_service_account():
    """Check if Firebase service account JSON exists."""
    print_header("CHECKING SERVICE ACCOUNT KEY")
    
    # Try to load from .env
    from dotenv import load_dotenv
    load_dotenv()
    
    cred_path = os.getenv('FIREBASE_CREDENTIALS_PATH')
    
    if not cred_path:
        print("\n[ERROR] FIREBASE_CREDENTIALS_PATH not set in .env!")
        print("\n[ACTION REQUIRED]:")
        print("1. Download service account JSON from Firebase Console:")
        print("   - Go to Project Settings > Service Accounts")
        print("   - Click 'Generate New Private Key'")
        print("2. Save it as 'firebase-service-account.json'")
        print("3. Add to .env: FIREBASE_CREDENTIALS_PATH=firebase-service-account.json")
        return False
    
    if not os.path.exists(cred_path):
        print(f"\n[ERROR] Service account file not found: {cred_path}")
        print("\n[ACTION REQUIRED]:")
        print("1. Make sure you downloaded the service account JSON")
        print("2. Place it in your project folder")
        print(f"3. Expected location: {os.path.abspath(cred_path)}")
        return False
    
    print(f"\n[SUCCESS] Service account key found: {cred_path}")
    return True

def check_firebase_package():
    """Check if firebase-admin is installed."""
    print_header("CHECKING FIREBASE PACKAGE")
    
    try:
        import firebase_admin
        print("\n[SUCCESS] firebase-admin is installed")
        print(f"Version: {firebase_admin.__version__}")
        return True
    except ImportError:
        print("\n[ERROR] firebase-admin not installed!")
        print("\n[ACTION REQUIRED] Install it:")
        print("  pip install firebase-admin")
        return False

def test_firebase_connection():
    """Test Firebase connection."""
    print_header("TESTING FIREBASE CONNECTION")
    
    try:
        from src.utils.db import initialize_firebase, get_recent_results
        
        print("\n[INFO] Initializing Firebase...")
        if initialize_firebase():
            print("[SUCCESS] Firebase initialized successfully!")
            
            # Test by getting results (will be empty initially)
            print("\n[INFO] Testing Firestore query...")
            results = get_recent_results(limit=1)
            print(f"[SUCCESS] Firestore query successful! Found {len(results)} results")
            
            return True
        else:
            print("[ERROR] Firebase initialization failed")
            return False
            
    except Exception as e:
        print(f"\n[ERROR] Firebase connection test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def install_dependencies():
    """Install required packages."""
    print_header("INSTALLING DEPENDENCIES")
    
    print("\n[INFO] Installing firebase-admin...")
    import subprocess
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "firebase-admin"])
        print("[SUCCESS] firebase-admin installed successfully!")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to install firebase-admin: {e}")
        print("\n[ACTION REQUIRED] Install manually:")
        print("  pip install firebase-admin")
        return False

def main():
    """Main setup function."""
    print("\n" + "#" * 60)
    print("FIREBASE MIGRATION SETUP".center(60))
    print("#" * 60)
    
    print("\nThis script will help you complete your Firebase setup.")
    print("Follow the instructions for any errors.")
    
    # Step 1: Check .env file
    step1 = check_env_file()
    if not step1:
        print("\n[STOP] Please complete the action above and run this script again.")
        return
    
    # Step 2: Check service account
    step2 = check_service_account()
    if not step2:
        print("\n[STOP] Please complete the action above and run this script again.")
        return
    
    # Step 3: Check firebase-admin package
    step3 = check_firebase_package()
    if not step3:
        print("\n[INFO] Attempting to install firebase-admin...")
        if not install_dependencies():
            print("\n[STOP] Please install firebase-admin manually and run this script again.")
            return
    
    # Step 4: Test connection
    step4 = test_firebase_connection()
    
    # Final summary
    print_header("SETUP SUMMARY")
    
    checks = [
        ("Environment file", step1),
        ("Service account key", step2),
        ("Firebase package", step3),
        ("Firebase connection", step4)
    ]
    
    print()
    for check_name, status in checks:
        symbol = "✓" if status else "✗"
        status_text = "[PASS]" if status else "[FAIL]"
        print(f"  {symbol} {check_name}: {status_text}")
    
    if all([step1, step2, step3, step4]):
        print("\n" + "*" * 60)
        print("SUCCESS! FIREBASE IS FULLY CONFIGURED!".center(60))
        print("*" * 60)
        print("\nYou can now:")
        print("1. Run your web app: python web_app/app.py")
        print("2. Test the API: python test_web_api.py")
        print("3. Upload images and see them in Firebase Console!")
        print("\nFirebase Console: https://console.firebase.google.com/")
    else:
        print("\n" + "*" * 60)
        print("SETUP INCOMPLETE".center(60))
        print("*" * 60)
        print("\nPlease complete the failed steps above.")
        print("Then run this script again: python setup_firebase.py")

if __name__ == "__main__":
    main()
