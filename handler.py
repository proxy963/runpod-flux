#!/usr/bin/env python3
"""Runpod serverless entrypoint. The worker itself lives in src/app.py; importing
it loads the model, which happens once at startup.

    python handler.py           serve (what the container runs)
    python handler.py --test    one local generation; needs a 48 GB GPU
"""

from src.app import main

if __name__ == "__main__":
    main()
