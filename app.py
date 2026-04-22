"""
app.py
------
Simple Flask web app to serve the customer support chatbot.
Run with:  python app.py
Then open: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import sys
import os

# Add src/ to path so we can import from chatbot.py
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from chatbot import BaselineBot, clean, RESPONSES, DEFAULT_RESPONSE

app = Flask(__name__)

# Load the baseline model once at startup (faster than DistilBERT for web demo)
print("Loading chatbot model...")
bot = BaselineBot()
print("Model loaded. Starting web server...\n")


@app.route("/")
def home():
    """Serve the chat interface."""
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """Handle a chat message from the frontend."""
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({
            "response": "Please type a message.",
            "intent": None,
            "confidence": 0.0,
        })

    # Get prediction from the model
    intent, confidence = bot.predict(user_message)

    # Map intent to response (with fallback)
    if confidence < 0.25:
        response = DEFAULT_RESPONSE
    else:
        response = RESPONSES.get(intent, DEFAULT_RESPONSE)

    return jsonify({
        "response": response,
        "intent": intent,
        "confidence": round(float(confidence), 3),
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
