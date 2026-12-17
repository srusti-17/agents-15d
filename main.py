
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# --------------------------------
# 1. Load API key
# --------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

# --------------------------------
# 2. Configure Gemini
# --------------------------------

MODEL = "gemini-3.5-flash-lite"

client = genai.Client(api_key=api_key)

# Create chat with system instructions
chat = client.chats.create(
    model=MODEL,
    config=types.GenerateContentConfig(
        system_instruction=(
            "You are a helpful AI assistant. "
            "Give clear and easy-to-understand answers."
        ),
        temperature=0.7,
        max_output_tokens=1000
    )
)

# --------------------------------
# 3. Usage and cost tracking
# --------------------------------

total_input_tokens = 0
total_output_tokens = 0
total_cost = 0.0

# Set these to the actual rates if using a paid model.
# Rates are in USD per million tokens.
INPUT_PRICE = 0.0
OUTPUT_PRICE = 0.0

print("\nGemini CLI Chatbot")
print("Type 'exit' to quit.")
print("Type 'usage' to see token statistics.\n")

# --------------------------------
# 4. Main chatbot loop
# --------------------------------

try:
    while True:

        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            break

        if user_input.lower() == "usage":
            print("\n--- Total Usage ---")
            print("Input tokens:", total_input_tokens)
            print("Output tokens:", total_output_tokens)
            print(
                "Total tokens:",
                total_input_tokens + total_output_tokens
            )
            print(f"Estimated cost: ${total_cost:.6f}")
            continue

        assistant_reply = ""
        usage = None

        try:
            print("\nGemini: ", end="", flush=True)

            # --------------------------------
            # 5. Stream the response
            # --------------------------------

            for chunk in chat.send_message_stream(user_input):

                if chunk.text:
                    print(chunk.text, end="", flush=True)
                    assistant_reply += chunk.text

                # Capture usage metadata if available
                if chunk.usage_metadata:
                    usage = chunk.usage_metadata

            print()

            # --------------------------------
            # 6. Track token usage
            # --------------------------------

            if usage:
                input_tokens = usage.prompt_token_count or 0
                output_tokens = usage.candidates_token_count or 0

                total_input_tokens += input_tokens
                total_output_tokens += output_tokens

                request_cost = (
                    input_tokens / 1_000_000 * INPUT_PRICE
                    + output_tokens / 1_000_000 * OUTPUT_PRICE
                )

                total_cost += request_cost

                print("\n--- Request Usage ---")
                print("Input tokens:", input_tokens)
                print("Output tokens:", output_tokens)
                print(
                    "Total tokens:",
                    usage.total_token_count
                )
                print(f"Estimated cost: ${request_cost:.6f}")

            else:
                print("Usage metadata was not returned for this response.")

        except Exception as error:
            print("\nError during API request:", error)

finally:
    # --------------------------------
    # 7. Close client
    # --------------------------------

    client.close()

    print("\nChatbot closed.")
    print("Total input tokens:", total_input_tokens)
    print("Total output tokens:", total_output_tokens)
    print(f"Total estimated cost: ${total_cost:.6f}")
