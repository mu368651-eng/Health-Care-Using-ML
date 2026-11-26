#!/usr/bin/env python3
"""
Launcher for the Clinical Disease Prediction Suite Web App
Usage:
    python run_web_app.py
"""

import os
import sys
import webbrowser

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(CURRENT_DIR, "web_app"))
sys.path.insert(0, os.path.join(CURRENT_DIR, "copd", "src"))

def main():
    print("=" * 70)
    print("  CLINICAL DISEASE PREDICTION SUITE - WEB DASHBOARD")
    print("  FastAPI + Modern Web UI (7 Clinical Models Online)")
    print("=" * 70)
    print("\nStarting local web server on http://127.0.0.1:8000 ...")
    print("Open your browser and navigate to: http://127.0.0.1:8000")
    print("Press Ctrl+C to stop the server.\n")

    try:
        import uvicorn
        # Open web browser automatically if running in desktop interactive session
        try:
            webbrowser.open("http://127.0.0.1:8000")
        except Exception:
            pass

        uvicorn.run("web_app.backend.app:app", host="127.0.0.1", port=8000, reload=False)
    except ImportError:
        print("Error: 'uvicorn' is required to run the web server.")
        print("Please install it via: pip install uvicorn")
        sys.exit(1)
    except Exception as e:
        print(f"Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
