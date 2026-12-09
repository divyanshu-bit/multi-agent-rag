import os
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

# Load .env so this module works regardless of who imports it first.
load_dotenv(override=True)


def get_llm(temperature: float = 0.7) -> BaseChatModel:
    """Return a LangChain chat model based on the LLM_PROVIDER env var.

    Providers:
      - gemini: ChatGoogleGenerativeAI (default, uses GOOGLE_API_KEY)
      - groq:   ChatOpenAI pointed at Groq's OpenAI-compatible endpoint
                (uses GROQ_API_KEY, free tier ~14,400 requests/day, no card)

    Set LLM_PROVIDER=groq in .env to switch. Defaults to gemini.
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "groq":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Groq provider selected but GROQ_API_KEY is not set. "
                "Get a free key at https://console.groq.com and add it to .env."
            )
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    # Default: Gemini
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini provider selected but GOOGLE_API_KEY is not set. "
            "Add it to .env or set LLM_PROVIDER=groq with GROQ_API_KEY."
        )
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    return ChatGoogleGenerativeAI(model=model, temperature=temperature)
