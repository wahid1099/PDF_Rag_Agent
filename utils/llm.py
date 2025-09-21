import os
import requests
from dotenv import load_dotenv
from google import genai

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "gpt-3.5-mini")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Initialize Gemini client
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

def query_llm(question, context, prefer_gemini=False):
    """Try Gemini first if prefer_gemini, fallback to Groq, then to dummy."""
    if prefer_gemini:
        # 1️⃣ Try Gemini
        try:
            prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer concisely."
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )
            return response.text
        except Exception:
            pass
    # 2️⃣ Try Groq
    try:
        url = "https://api.groq.ai/v1/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": GROQ_MODEL,
            "prompt": f"Context: {context}\n\nQuestion: {question}\nAnswer concisely.",
            "max_tokens": 500
        }
        response = requests.post(url, json=payload, headers=headers, timeout=5)
        response.raise_for_status()
        return response.json().get("completion", "")
    except Exception:
        # 3️⃣ Fallback to dummy
        return f"[LLM unreachable. Dummy answer]: {question[:50]}..."
