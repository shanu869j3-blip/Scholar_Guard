#!/usr/bin/env python
"""
Setup script for ScholarGuard AI refactored system.
Run this after installation to prepare the application.
"""

import os
import sys
import django
from pathlib import Path

# Add the project to the path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'scholarship_system.settings')
django.setup()

from django.core.management import call_command
from django.contrib.auth import get_user_model


def setup_application():
    """Run all setup tasks."""
    print("=" * 70)
    print("ScholarGuard AI - Setup & Migration")
    print("=" * 70)
    
    # 1. Create migrations
    print("\n[1/4] Creating database migrations...")
    try:
        call_command('makemigrations', 'applications', 'fraud_detection')
        print("✓ Migrations created successfully")
    except Exception as e:
        print(f"✗ Migration creation failed: {e}")
        return False
    
    # 2. Run migrations
    print("\n[2/4] Applying database migrations...")
    try:
        call_command('migrate')
        print("✓ Migrations applied successfully")
    except Exception as e:
        print(f"✗ Migration application failed: {e}")
        return False
    
    # 3. Create superuser if needed
    print("\n[3/4] Checking superuser...")
    User = get_user_model()
    if User.objects.filter(is_superuser=True).exists():
        print("✓ Superuser already exists")
    else:
        print("ℹ No superuser found. Creating one...")
        username = input("Enter superuser username: ").strip()
        email = input("Enter superuser email: ").strip()
        password = input("Enter superuser password: ").strip()
        
        if username and email and password:
            try:
                User.objects.create_superuser(username, email, password)
                print(f"✓ Superuser '{username}' created successfully")
            except Exception as e:
                print(f"✗ Failed to create superuser: {e}")
                return False
        else:
            print("ℹ Superuser creation skipped")
    
    # 4. Check spaCy model
    print("\n[4/4] Checking spaCy model...")
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
            print("✓ spaCy model 'en_core_web_sm' is installed")
        except OSError:
            print("✗ spaCy model not found. Installing...")
            os.system("python -m spacy download en_core_web_sm")
            print("✓ spaCy model installed")
    except ImportError:
        print("✗ spaCy not installed. Install it with: pip install spacy")
        return False
    
    print("\n" + "=" * 70)
    print("✓ Setup complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Run: python manage.py runserver")
    print("2. Visit: http://localhost:8000/")
    print("3. Admin panel: http://localhost:8000/admin/")
    
    return True


if __name__ == '__main__':
    success = setup_application()
    sys.exit(0 if success else 1)
