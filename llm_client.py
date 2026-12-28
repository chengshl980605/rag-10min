import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rate_limiter import rpm_limiter
import random
import time
from typing import Callable, TypeVar
from config import EMBEDDING_MODEL, EMBEDDING_DIM
from threading import Lock
from config import EMBEDDING_MAX_BATCH_SIZE

load_dotenv()

_client: genai.Client | None = None
_client_lock = Lock()


def get_client() -> genai.Client:
    global _client

    with _client_lock:
        if _client is None:
            _client = genai.Client()

        return _client

# 两个接口分开限流，可通过环境变量按需微调
EMBED_RPM = float(os.getenv("GEMINI_EMBED_RPM", "30"))
CHAT_RPM = float(os.getenv("GEMINI_CHAT_RPM", "15"))

embed_limiter = rpm_limiter(EMBED_RPM, burst=3.0, name="gemini_embed")
chat_limiter = rpm_limiter(CHAT_RPM, burst=2.0, name="gemini_chat")

T = TypeVar("T")

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
TRANSIENT_KEYWORDS = (
    "429",
    "rate limit",
    "resource_exhausted",
    "resource exhausted",
    "too many requests",
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "deadline exceeded",
    "timed out",
    "timeout",
    "connection reset",
    "temporarily unavailable",
)


def _is_transient_error(exc: Exception) -> bool:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if val in TRANSIENT_STATUS_CODES:
            return True
    msg = str(exc).lower()
    return any(k in msg for k in TRANSIENT_KEYWORDS)


def _compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float = 0.8,
    max_delay: float = 16.0,
    jitter_ratio: float = 0.25,
) -> float:
    exp_delay = min(max_delay, base_delay * (2**attempt))
    jitter = random.uniform(-jitter_ratio, jitter_ratio) * exp_delay
    return max(0.05, exp_delay + jitter)


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 4,
    base_delay: float = 0.8,
    max_delay: float = 16.0,
    jitter_ratio: float = 0.25,
    on_retry: Callable[[int, float, Exception], None] | None = None,
    label: str = "gemini",
) -> T:
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not _is_transient_error(exc):
                raise

            sleep_s = _compute_backoff_delay(
                attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter_ratio=jitter_ratio,
            )
            attempt += 1
            if on_retry is not None:
                on_retry(attempt, sleep_s, exc)
            else:
                print(
                    f"[retry:{label}] attempt={attempt}/{max_retries} "
                    f"sleep={sleep_s:.2f}s err={type(exc).__name__}: {exc}"
                )
            time.sleep(sleep_s)

def embed_text(
    text: str,
    *,
    output_dimensionality: int = EMBEDDING_DIM,
    acquire_rate_limit: bool = True,
    limiter_timeout: float = 30.0,
) -> list[float]:
    def _do_embed() -> list[float]:
        if acquire_rate_limit:
            embed_limiter.acquire(timeout=limiter_timeout)
        resp = get_client().models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config={"output_dimensionality": output_dimensionality},
        )
        return list(resp.embeddings[0].values)

    return call_with_retry(_do_embed, max_retries=4, base_delay=1.0, label="embed")

def embed_texts(
    texts: list[str],
    *,
    output_dimensionality: int = EMBEDDING_DIM,
    acquire_rate_limit: bool = True,
    limiter_timeout: float = 30.0,
) -> list[list[float]]:
    if len(texts) > EMBEDDING_MAX_BATCH_SIZE:
        raise ValueError(
            f"Embedding batch cannot exceed "
            f"{EMBEDDING_MAX_BATCH_SIZE} texts"
        )

    if not texts:
        return []

    def _do_embed() -> list[list[float]]:
        if acquire_rate_limit:
            embed_limiter.acquire(timeout=limiter_timeout)

        resp = get_client().models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config={
                "output_dimensionality": output_dimensionality
            },
        )

        vectors = [
            list(emb.values)
            for emb in resp.embeddings
        ]

        if len(vectors) != len(texts):
            raise ValueError(
                "Embedding response count does not match input count"
            )

        return vectors

    return call_with_retry(
        _do_embed,
        max_retries=4,
        base_delay=1.0,
        label="embed_batch",
    )


def generate_answer(
    prompt: str,
    *,
    model: str = "models/gemini-3.5-flash-lite",
    temperature: float | None = None,
    limiter_timeout: float = 30.0,
) -> str:

    def _do_chat() -> str:
        chat_limiter.acquire(timeout=limiter_timeout)

        config = (
            types.GenerateContentConfig(temperature=temperature)
            if temperature is not None
            else None
        )

        resp = get_client().models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )

        return resp.text or ""

    return call_with_retry(
        _do_chat,
        max_retries=3,
        base_delay=0.8,
        label="chat",
    )