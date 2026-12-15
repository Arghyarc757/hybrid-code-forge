import os
import urllib.request
from functools import lru_cache
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LOCAL_FALLBACK_MODEL = os.getenv("LOCAL_FALLBACK_MODEL", "qwen2.5-coder:7b")
ENABLE_LOCAL_FALLBACK = os.getenv("ENABLE_LOCAL_FALLBACK", "false").lower() == "true"


def _ollama_is_reachable() -> bool:
    """Quick health check so dead local Ollama never masks real cloud API errors."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=1.5):
            return True
    except Exception:
        return False


@lru_cache(maxsize=12)
def get_llm(provider: str, model_name: str, timeout: int = 120):
    if provider == "NVIDIA NIM (Cloud)":
        base_url = os.getenv("BASE_URL", "https://integrate.api.nvidia.com/v1")
        api_key = os.getenv("API_KEY")
        print(
            f"[LLM] Using NVIDIA NIM | model={model_name} | timeout={timeout}s | key_set={bool(api_key)}",
            flush=True,
        )
        return ChatOpenAI(
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            temperature=0.1,
            timeout=timeout,
            max_retries=2,
        )

    print(f"[LLM] Using Ollama | model={model_name}", flush=True)
    return ChatOllama(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        num_ctx=16384,
        keep_alive="15m",
        temperature=0.1,
    )


def attach_local_fallback(primary_runnable, provider: str, schema=None):
    """Attach local Ollama fallback only when explicitly enabled AND Ollama is reachable."""
    if provider != "NVIDIA NIM (Cloud)" or not ENABLE_LOCAL_FALLBACK:
        return primary_runnable

    if not _ollama_is_reachable():
        print(
            "[LLM] ENABLE_LOCAL_FALLBACK=true, but Ollama is not reachable; skipping fallback.",
            flush=True,
        )
        return primary_runnable

    backup = get_llm("Ollama (Local)", LOCAL_FALLBACK_MODEL)
    backup_runnable = backup.with_structured_output(schema) if schema else backup
    return primary_runnable.with_fallbacks([backup_runnable])


def get_structured_llm(
    provider: str,
    model_name: str,
    schema,
    method: str | None = None,
    timeout: int = 120,
):
    """Apply structured output and conditionally attach a verified local fallback."""
    primary = get_llm(provider, model_name, timeout=timeout)
    kwargs = {"method": method} if method else {}
    primary_structured = primary.with_structured_output(schema, **kwargs)
    return attach_local_fallback(primary_structured, provider, schema=schema)