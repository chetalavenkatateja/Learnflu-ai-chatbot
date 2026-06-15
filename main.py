"""
============================================================
  Learnflu AI Chatbot - Main Entry Point
  File: main.py

  Run this file to:
    1. Train the model (if not already trained)
    2. Launch the interactive chatbot CLI

  Usage:
    python main.py              # normal mode
    python main.py --retrain    # force retrain even if model exists
    python main.py --debug      # show intent + confidence scores
============================================================
"""

import os
import sys
import argparse

# Add src/ to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'chatbot_model.pkl')


def main():
    parser = argparse.ArgumentParser(description='Learnflu AI Chatbot – Main Runner')
    parser.add_argument('--retrain', action='store_true',
                        help='Force retrain the model')
    parser.add_argument('--debug',   action='store_true',
                        help='Show intent and confidence after each reply')
    args = parser.parse_args()

    # ── Step 1: Train if needed ────────────────────────────
    if args.retrain or not os.path.exists(MODEL_PATH):
        print("\n  [INFO] Training model …")
        from trainer import main as train_main
        train_main()
    else:
        print("\n  [INFO] Pre-trained model found. Skipping training.")
        print("         Use --retrain to force retraining.\n")

    # ── Step 2: Launch chatbot ─────────────────────────────
    from chatbot import run_cli
    run_cli(debug=args.debug)


if __name__ == '__main__':
    main()
