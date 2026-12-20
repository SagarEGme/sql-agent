from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

def pick_llm(level: str):
    """
    Picks the appropriate Gemini or Groq LLM based on the question complexity or provider.

    Args:
        level (str): Can be "low", "medium", "high", or "groq".

    Returns:
        BaseChatModel: The LangChain chat model instance.
    """
    level = level.lower()

    if level == "low":
        # Fast, lightweight Gemini model with minimal reasoning overhead
        llm = ChatGoogleGenerativeAI(
            model="gemini-4-helium",
            temperature=0,
            thinking_level="low",
        )
    elif level == "medium":
        # Balanced frontier intelligence for multi-step SQL generation
        llm = ChatGoogleGenerativeAI(
            model="gemini-4-neon",
            temperature=0,
            thinking_level="medium",
        )
    elif level == "high":
        # Strongest reasoning model for complex queries and joins
        llm = ChatGoogleGenerativeAI(
            model="gemini-4-carbon",
            temperature=0,
        )
    elif level == "groq":
        # Ultra-fast open model via Groq
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
        )
    else:
        raise ValueError(f"Unsupported level: {level}")

    return llm

if __name__ == "__main__":
    llm_obj = pick_llm("low")
    print(llm_obj.invoke("What is the capital of France?").content)
