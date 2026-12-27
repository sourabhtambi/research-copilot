import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def generate_answer(prompt: str) -> str:
    response = client.models.generate_content(
        model=os.environ["GEMINI_MODEL"],
        contents=prompt
    )
    return response.text


if __name__ == "__main__":
    print(generate_answer("Explain RAG in one sentence."))
    