# ============================================================
# 🤖 BlenderBot Chatbot — Flask Backend
# ============================================================
# Serves the chat UI and exposes a /chat API endpoint.
# The frontend sends messages via POST and gets responses back.
# ============================================================

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = Flask(__name__)
CORS(app)  # Allows the frontend to make requests to this backend

# ------------------------------------------------------------
# 1. LOAD MODEL ON STARTUP
# ------------------------------------------------------------
# Loaded once when the server starts — not on every request.
# First run downloads ~400MB; subsequent runs use local cache.

print("⏳ Loading model... please wait.")

model_name = "facebook/blenderbot-400M-distill"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print("✅ Model loaded and ready!\n")

# ------------------------------------------------------------
# 2. CONVERSATION HISTORY (in-memory, per server session)
# ------------------------------------------------------------
# Stores alternating user/bot messages as a simple list.
# Resets if the server restarts.

conversation_history = []

# ------------------------------------------------------------
# 3. HOME ROUTE — Serves the Chat UI
# ------------------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")

# ------------------------------------------------------------
# 4. CHAT ROUTE — Handles Messages from the Frontend
# ------------------------------------------------------------
# Accepts: POST request with JSON body: { "message": "hello" }
# Returns: JSON response:             { "response": "Hi there!" }

@app.route("/chat", methods=["POST"])
def chat():
    # --- Parse incoming JSON ---
    data = request.get_json()
    user_message = data.get("message", "").strip()

    # --- Reject empty messages ---
    if not user_message:
        return jsonify({"error": "Empty message received."}), 400

    # --- Build conversation context ---
    # Join all previous turns so the model has memory of the chat
    history_string = "\n".join(conversation_history)
    full_input = history_string + "\n" + user_message if conversation_history else user_message

    # --- Tokenize input ---
    # truncation=True prevents errors on long conversations
    inputs = tokenizer(full_input, return_tensors="pt", truncation=True)

    # --- Generate response ---
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        num_beams=4,
        early_stopping=True
    )

    # --- Decode response ---
    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # --- Update history ---
    # Append user message then bot response for next turn's context
    conversation_history.append(user_message)
    conversation_history.append(response)

    return jsonify({"response": response})

# ------------------------------------------------------------
# 5. CLEAR HISTORY ROUTE — Resets the Conversation
# ------------------------------------------------------------

@app.route("/clear", methods=["POST"])
def clear():
    conversation_history.clear()
    return jsonify({"status": "Conversation history cleared."})

# ------------------------------------------------------------
# 6. RUN THE SERVER
# ------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)