# ============================================================
# 🤖 BlenderBot Chatbot using HuggingFace Transformers
# ============================================================
# Model: facebook/blenderbot-400M-distill
# A conversational AI that maintains chat history across turns.
# ============================================================

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ------------------------------------------------------------
# 1. MODEL SETUP
# ------------------------------------------------------------
# Define the pretrained model name from HuggingFace Hub.
# On first run, it downloads the model weights (~400MB).
# On subsequent runs, it loads from the local cache.

model_name = "facebook/blenderbot-400M-distill"

model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("✅ Model loaded successfully!\n")

# ------------------------------------------------------------
# 2. CONVERSATION HISTORY
# ------------------------------------------------------------
# We maintain a list of all past messages (user + bot).
# This is joined into a single string and passed to the model
# so it has "memory" of what was said before.

conversation_history = []

# ------------------------------------------------------------
# 3. CHAT LOOP
# ------------------------------------------------------------
# Continuously prompt the user for input.
# Type 'exit' or 'quit' to end the conversation.

print("💬 Chatbot is ready! Type 'exit' or 'quit' to stop.\n")

while True:

    # --- Get user input ---
    input_text = input("You: ").strip()

    # --- Exit condition ---
    if input_text.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    # --- Skip empty input ---
    if not input_text:
        print("⚠️  Please enter a message.")
        continue

    # --- Build history string ---
    # Combine all previous turns into one string.
    # BlenderBot uses newline-separated dialogue history.
    history_string = "\n".join(conversation_history)

    # Combine history + new user message as the full input
    full_input = history_string + "\n" + input_text if conversation_history else input_text

    # ------------------------------------------------------------
    # 4. TOKENIZATION
    # ------------------------------------------------------------
    # Convert the text input into token IDs that the model understands.
    # return_tensors="pt" means return PyTorch tensors.
    # truncation=True prevents errors if input exceeds model's max length.

    inputs = tokenizer(full_input, return_tensors="pt", truncation=True)

    # ------------------------------------------------------------
    # 5. RESPONSE GENERATION
    # ------------------------------------------------------------
    # Generate a response from the model.
    #
    # Key parameters:
    #   max_new_tokens  — limits the length of the generated reply
    #   num_beams       — beam search for higher quality output
    #   early_stopping  — stop when all beams hit the EOS token

    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        num_beams=4,
        early_stopping=True
    )

    # ------------------------------------------------------------
    # 6. DECODE THE OUTPUT
    # ------------------------------------------------------------
    # Convert token IDs back to a human-readable string.
    # skip_special_tokens=True removes tokens like <pad>, </s>, etc.

    response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # --- Print the bot's response ---
    print(f"Bot: {response}\n")

    # ------------------------------------------------------------
    # 7. UPDATE CONVERSATION HISTORY
    # ------------------------------------------------------------
    # Append BOTH the user message AND the bot response.
    # This keeps the dialogue context for the next turn.
    # ⚠️ BUG FIX: The original code appended input_text twice,
    # which corrupted the history. Now each turn adds exactly
    # one user message and one bot response.

    conversation_history.append(input_text)
    conversation_history.append(response)