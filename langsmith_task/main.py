from google import genai
from langsmith import wrappers
import os
from dotenv import load_dotenv

load_dotenv()

def main():
    gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    client = wrappers.wrap_gemini(
        gemini_client,
        tracing_extra={
            "tags": ["chatbot"],
            "metadata": {
                "integration": "google-genai",
                "model": "gemini-2.5-flash"
            }
        }
    )

    chat_history = []

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        chat_history.append({"role": "user", "parts": [{"text": user_input}]})

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=chat_history
        )

        bot_reply = response.text

        chat_history.append({"role": "model", "parts": [{"text": bot_reply}]})

        print("Bot:", bot_reply)

if __name__ == "__main__":
    main()