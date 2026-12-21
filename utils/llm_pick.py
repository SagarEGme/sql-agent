from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


def pick_llm(level: str, use_fallback: bool = True):
    """
    Picks the appropriate Gemini or Groq LLM based on the question complexity or provider.

    Args:
        level (str): Can be "low", "medium", "high", or "groq".
        use_fallback (bool): Automatically fall back to Groq on Gemini 503/429 errors.

    Returns:
        BaseChatModel: The LangChain chat model instance (with optional fallback).
    """
    level = level.lower()

    groq_fallback = ChatGroq(
        model="openai/gpt-oss-120b",
        max_retries=2,
    )

    if level == "low":
        llm = ChatGoogleGenerativeAI(
            model="gemini-4-helium",
            thinking_level="low",
            max_retries=2,
        )
    elif level == "medium":
        llm = ChatGoogleGenerativeAI(
            model="gemini-4-neon",
            thinking_level="medium",
            max_retries=2,
        )
    elif level == "high":
        llm = ChatGoogleGenerativeAI(
            model="gemini-4-carbon",
            max_retries=2,
        )
    elif level == "groq":
        return groq_fallback
    else:
        raise ValueError(f"Unsupported level: {level}")

    if use_fallback:
        return llm.with_fallbacks([groq_fallback])

    return llm


if __name__ == "__main__":
    llm_obj = pick_llm("low")
    print(llm_obj.invoke("What is the capital of France?").content)

