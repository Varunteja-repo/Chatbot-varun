# AI Customer Support Chatbot

A Flask web app that classifies user intent and returns a relevant support response, using a TF-IDF + Logistic Regression model trained on the Bitext Customer Support dataset (27 intents, 26K+ utterances).

## Demo

A clean chat UI with:
- Real-time intent classification and confidence score
- 12 quick-reply suggestion chips
- Typing indicator
- Responsive design

## Tech Stack

- **Backend:** Flask 3.x, Python 3.9+
- **ML:** scikit-learn (TF-IDF + Logistic Regression baseline)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Dataset:** Bitext Customer Support (Hugging Face)

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5001

## Project Structure

```
.
├── app.py                 # Flask web server
├── requirements.txt       # Python dependencies
├── src/
│   └── chatbot.py         # BaselineBot + response map
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   ├── label_encoder.pkl
│   └── baseline_confusion_matrix.png
├── static/
│   └── style.css          # UI styling
└── templates/
    └── index.html         # Chat UI
```

## API

`POST /chat` with JSON `{"message": "..."}` returns:

```json
{
  "response": "...",
  "intent": "cancel_order",
  "confidence": 0.783
}
```

## Supported Intents (27)

cancel_order, change_order, check_cancellation_fee, check_invoices, check_payment_methods, check_refund_policy, complaint, contact_customer_service, contact_human_agent, create_account, delete_account, delivery_options, delivery_period, edit_account, get_invoice, get_refund, newsletter_subscription, payment_issue, place_order, recover_password, registration_problems, review, set_up_shipping_address, switch_account, track_order, track_refund, change_shipping_address.
