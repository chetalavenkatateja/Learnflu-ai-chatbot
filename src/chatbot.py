"""
============================================================
  Learnflu AI Chatbot - Chatbot Engine
  File: src/chatbot.py
  Description:
      - Loads the trained ML model
      - Accepts user text input
      - Preprocesses & classifies the intent
      - Returns the appropriate response
      - Runs an interactive CLI loop
============================================================
"""

import os
import sys
import time

# Ensure src/ is on the path when run directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessor import preprocess
from trainer      import load_model


# ── Confidence threshold ───────────────────────────────────
CONFIDENCE_THRESHOLD = 0.15   # Below this → "I don't understand"

FALLBACK_RESPONSES = [
    "I'm sorry, I didn't quite understand that. Could you rephrase?",
    "Hmm, I'm not sure about that. Try asking something else!",
    "I don't have information on that yet. Please try a different question.",
]

# Simple cycling fallback
_fallback_idx = 0


def get_fallback() -> str:
    global _fallback_idx
    msg = FALLBACK_RESPONSES[_fallback_idx % len(FALLBACK_RESPONSES)]
    _fallback_idx += 1
    return msg


# ── Core prediction ────────────────────────────────────────

class LearnfluChatbot:
    """
    Main chatbot class.

    Usage
    -----
    bot = LearnfluChatbot()
    reply = bot.get_response("What is AI?")
    """

    def __init__(self):
        print("  Loading Learnflu AI Chatbot model …", end=' ', flush=True)
        self.pipeline, self.responses = load_model()
        self.classes = list(self.responses.keys())
        print("done ✓")

    def predict_intent(self, user_input: str):
        """
        Preprocess → vectorise → classify.

        Returns
        -------
        intent      : str   – predicted intent tag
        confidence  : float – probability of the predicted class
        """
        cleaned = preprocess(user_input)

        # predict_proba returns probability for each class
        proba  = self.pipeline.predict_proba([cleaned])[0]
        idx    = proba.argmax()
        intent = self.pipeline.classes_[idx]
        conf   = proba[idx]

        return intent, conf

    def get_response(self, user_input: str) -> str:
        """
        Full response pipeline.

        Parameters
        ----------
        user_input : str  – raw text from the user

        Returns
        -------
        str – chatbot answer
        """
        if not user_input.strip():
            return "Please type something so I can help you!"

        intent, confidence = self.predict_intent(user_input)

        if confidence < CONFIDENCE_THRESHOLD:
            return get_fallback()

        return self.responses.get(intent, get_fallback())

    def get_response_with_meta(self, user_input: str) -> dict:
        """
        Same as get_response but also returns debug metadata.

        Returns
        -------
        dict with keys: response, intent, confidence
        """
        intent, confidence = self.predict_intent(user_input)

        if confidence < CONFIDENCE_THRESHOLD:
            return {
                'response':   get_fallback(),
                'intent':     'unknown',
                'confidence': round(confidence * 100, 2),
            }

        return {
            'response':   self.responses.get(intent, get_fallback()),
            'intent':     intent,
            'confidence': round(confidence * 100, 2),
        }


# ── CLI interactive loop ───────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════╗
║          LEARNFLU AI CHATBOT  🤖                         ║
║     Powered by NLP + Naive Bayes (TF-IDF)                ║
╠══════════════════════════════════════════════════════════╣
║  Type your question and press Enter.                     ║
║  Type 'help' to see sample questions.                    ║
║  Type 'quit' or 'exit' to stop.                          ║
╚══════════════════════════════════════════════════════════╝
"""

HELP_TEXT = """
  Sample questions you can ask:
  ─────────────────────────────
  • Who is the Prime Minister of India?
  • Tell me about MS Dhoni
  • How do I start a startup?
  • Which sectors will boom in the future?
  • Best places to travel in India?
  • What is Artificial Intelligence?
  • What is Machine Learning?
  • What is the scope of Data Science?
  • Why is cybersecurity important?
  • Which programming language should I learn?
"""


def run_cli(debug: bool = False):
    """
    Launch the interactive command-line chatbot.

    Parameters
    ----------
    debug : bool
        If True, prints intent + confidence after each reply.
    """
    print(BANNER)
    bot = LearnfluChatbot()
    print()

    while True:
        try:
            user_input = input("  You   : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye! Thanks for using Learnflu AI Chatbot 👋\n")
            break

        # Commands
        if user_input.lower() in ('quit', 'exit', 'bye'):
            print("\n  Bot   : Goodbye! Have a great day! 👋\n")
            break

        if user_input.lower() in ('help', '?'):
            print(HELP_TEXT)
            continue

        if not user_input:
            continue

        # Get response
        if debug:
            result = bot.get_response_with_meta(user_input)
            print(f"  Bot   : {result['response']}")
            print(f"  [Debug] Intent: {result['intent']}  "
                  f"| Confidence: {result['confidence']}%\n")
        else:
            response = bot.get_response(user_input)
            print(f"  Bot   : {response}\n")


# ── Entry point ────────────────────────────────────────────

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Learnflu AI Chatbot')
    parser.add_argument('--debug', action='store_true',
                        help='Show intent and confidence score for each reply')
    args = parser.parse_args()

    run_cli(debug=args.debug)
