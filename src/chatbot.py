"""
chatbot.py
----------
Interactive terminal chatbot that uses either the TF-IDF baseline
or the fine-tuned DistilBERT model to classify user intent and
return a relevant support response.

Usage:
    python src/chatbot.py --model baseline
    python src/chatbot.py --model distilbert
"""

import os
import re
import pickle
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Response Map ──────────────────────────────────────────────────────────────
# Maps each intent label → a helpful support response
RESPONSES = {
    "cancel_order": (
        "I can help you cancel your order. Please provide your order number "
        "and I'll process the cancellation right away."
    ),
    "change_order": (
        "Sure! To change your order, please share your order number and "
        "what you'd like to update (item, quantity, address, etc.)."
    ),
    "check_cancellation_fee": (
        "Cancellation fees depend on the order status. Orders cancelled before "
        "dispatch are free. After dispatch, a small fee may apply. "
        "Would you like me to check your specific order?"
    ),
    "check_invoices": (
        "Your invoices are available in your account under Order History. "
        "I can also email a copy to your registered address if you prefer."
    ),
    "check_payment_methods": (
        "We accept Visa, Mastercard, American Express, PayPal, and Apple Pay. "
        "All transactions are secured with SSL encryption."
    ),
    "check_refund_policy": (
        "Our refund policy allows returns within 30 days of delivery for a full refund. "
        "Items must be unused and in original packaging."
    ),
    "complaint": (
        "I'm really sorry to hear about your experience. Your feedback is important to us. "
        "Could you share more details so I can escalate this to the right team?"
    ),
    "contact_customer_service": (
        "You can reach our support team via live chat (9am–6pm EST), "
        "email at support@company.com, or call 1-800-000-0000."
    ),
    "contact_human_agent": (
        "I'll connect you with a human agent right away. "
        "Please hold for a moment while I transfer your chat."
    ),
    "create_account": (
        "Creating an account is easy! Click 'Sign Up' on our homepage, "
        "enter your email and a password, and you're all set."
    ),
    "delete_account": (
        "To delete your account, go to Account Settings > Privacy > Delete Account. "
        "Note that this action is permanent and cannot be undone."
    ),
    "delivery_options": (
        "We offer Standard (5–7 days), Express (2–3 days), and Next-Day delivery. "
        "Free standard shipping is available on orders over $50."
    ),
    "delivery_period": (
        "Delivery times vary by location. Standard shipping takes 5–7 business days, "
        "Express takes 2–3 days, and Next-Day is available in select areas."
    ),
    "edit_account": (
        "You can update your account details (name, email, address) by logging in "
        "and visiting Account Settings > Profile."
    ),
    "get_invoice": (
        "I can send your invoice to your registered email. "
        "Just confirm your order number and I'll take care of it."
    ),
    "get_refund": (
        "To request a refund, please provide your order number and reason for return. "
        "Approved refunds are processed within 5–7 business days."
    ),
    "newsletter_subscription": (
        "You can manage your newsletter preferences in Account Settings > "
        "Notifications. To unsubscribe, click 'Unsubscribe' at the bottom of any email."
    ),
    "payment_issue": (
        "I'm sorry you're having a payment issue. Please double-check your card details "
        "and billing address. If the problem persists, try a different payment method "
        "or contact your bank."
    ),
    "place_order": (
        "To place an order, browse our catalog, add items to your cart, "
        "and proceed to checkout. Need help finding a specific product?"
    ),
    "recover_password": (
        "To reset your password, click 'Forgot Password' on the login page. "
        "A reset link will be sent to your registered email."
    ),
    "registration_problems": (
        "If you're having trouble registering, make sure your email isn't already "
        "associated with an account. Try a different browser or clear your cache."
    ),
    "review": (
        "We love hearing from our customers! You can leave a review on the product page "
        "or via the order confirmation email you received."
    ),
    "set_up_shipping_address": (
        "To add or update a shipping address, go to Account Settings > Addresses "
        "and click 'Add New Address'."
    ),
    "switch_account": (
        "To switch accounts, log out from the current account and log in "
        "with the credentials of the other account."
    ),
    "track_order": (
        "To track your order, visit the 'My Orders' section in your account "
        "or use the tracking number from your shipping confirmation email."
    ),
    "track_refund": (
        "Refunds typically appear within 5–7 business days after approval. "
        "You can check the status in Account > Orders > Refunds."
    ),
    "change_shipping_address": (
        "I can update your shipping address if the order hasn't shipped yet. "
        "Please provide your order number and the new address."
    ),
}

DEFAULT_RESPONSE = (
    "I'm not sure I fully understood your request. Could you rephrase it? "
    "Or type 'help' to see what I can assist you with."
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MAX_LENGTH = 64


# ── Helper: clean text ────────────────────────────────────────────────────────
def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ── Baseline predictor ────────────────────────────────────────────────────────
class BaselineBot:
    def __init__(self):
        print("Loading baseline model...")
        with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "logistic_regression.pkl"), "rb") as f:
            self.clf = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
            self.le = pickle.load(f)
        print("Baseline model ready.\n")

    def predict(self, text: str):
        vec = self.vectorizer.transform([clean(text)])
        label_id = self.clf.predict(vec)[0]
        intent = self.le.inverse_transform([label_id])[0]
        confidence = self.clf.predict_proba(vec).max()
        return intent, confidence


# ── DistilBERT predictor ──────────────────────────────────────────────────────
class DistilBERTBot:
    def __init__(self):
        print("Loading DistilBERT model (this may take a moment)...")
        model_path = os.path.join(MODEL_DIR, "distilbert-finetuned")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()
        with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
            self.le = pickle.load(f)
        print("DistilBERT model ready.\n")

    def predict(self, text: str):
        inputs = self.tokenizer(
            clean(text),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        label_id = probs.argmax().item()
        confidence = probs.max().item()
        intent = self.le.inverse_transform([label_id])[0]
        return intent, confidence


# ── Main chat loop ────────────────────────────────────────────────────────────
def run_chatbot(model_type: str):
    if model_type == "baseline":
        bot = BaselineBot()
    elif model_type == "distilbert":
        bot = DistilBERTBot()
    else:
        raise ValueError("model must be 'baseline' or 'distilbert'")

    print("=" * 55)
    print("  AI Customer Support Chatbot")
    print(f"  Model: {model_type.upper()}")
    print("  Type 'quit' or 'exit' to end the session.")
    print("=" * 55)

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "bye"):
            print("Bot: Thank you for reaching out. Have a great day!")
            break
        if user_input.lower() == "help":
            print("Bot: I can help with: order tracking, cancellations, refunds,")
            print("     payment issues, account management, delivery info, and more!")
            continue

        intent, confidence = bot.predict(user_input)
        response = RESPONSES.get(intent, DEFAULT_RESPONSE)

        print(f"Bot: {response}")
        # Uncomment the line below to show debug info during development:
        # print(f"     [Intent: {intent} | Confidence: {confidence:.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the customer support chatbot.")
    parser.add_argument(
        "--model",
        type=str,
        default="baseline",
        choices=["baseline", "distilbert"],
        help="Which model to use: 'baseline' (TF-IDF) or 'distilbert'",
    )
    args = parser.parse_args()
    run_chatbot(args.model)
