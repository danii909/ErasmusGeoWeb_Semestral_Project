"""Embedding & Semantic Similarity Module.

Generates dense vector embeddings for course learning outcomes using OpenAI's
embedding models, computes cosine similarity with NumPy, and calculates
normalized centroids for multi-course combinations.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import List, Optional, Sequence, TypeVar, Union

import httpx
import numpy as np
from openai import OpenAI

from src.config import get_default_settings, is_valid_api_key
from src.models import Course

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=Course)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
_MAX_EMBEDDING_CACHE_ENTRIES = 1500

# Cache resolved model per key to avoid repeated ListModels queries: cache_key -> (version, model_name)
_GEMINI_MODEL_CACHE: dict[str, tuple[str, str]] = {}


def _resolve_gemini_embedding_model(api_key: str, preferred: str) -> tuple[str, str]:
    """Dynamically discover valid embedding model and API version from Google AI Studio ListModels.

    Ensures zero 404s by asking the Google API which models are enabled for this key.
    """
    clean_preferred = preferred.replace("models/", "").strip()
    cache_key = f"{api_key[:8]}_{clean_preferred}"
    if cache_key in _GEMINI_MODEL_CACHE:
        return _GEMINI_MODEL_CACHE[cache_key]

    available_by_version: dict[str, list[str]] = {"v1beta": [], "v1": []}

    for api_version in ["v1beta", "v1"]:
        url = f"https://generativelanguage.googleapis.com/{api_version}/models?key={api_key.strip()}"
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(url, headers={"x-goog-api-key": api_key.strip()})
                if resp.status_code == 200:
                    data = resp.json()
                    for m in data.get("models", []):
                        name = m.get("name", "").replace("models/", "")
                        methods = m.get("supportedGenerationMethods", [])
                        if "embedContent" in methods:
                            available_by_version[api_version].append(name)
        except Exception as exc:
            logger.debug("Failed to list models for %s: %s", api_version, exc)

    logger.info(
        "Discovered Gemini embedding models: v1beta=%s, v1=%s",
        available_by_version["v1beta"],
        available_by_version["v1"],
    )

    # 1. Exact match in v1beta
    if clean_preferred in available_by_version["v1beta"]:
        res = ("v1beta", clean_preferred)
        _GEMINI_MODEL_CACHE[cache_key] = res
        return res

    # 2. Exact match in v1
    if clean_preferred in available_by_version["v1"]:
        res = ("v1", clean_preferred)
        _GEMINI_MODEL_CACHE[cache_key] = res
        return res

    # 3. Known candidates in priority order
    candidates = ["gemini-embedding-001", "embedding-001", "gemini-embedding-2", "text-embedding-004"]
    for candidate in candidates:
        for ver in ["v1beta", "v1"]:
            if candidate in available_by_version[ver]:
                logger.info("Auto-selected active Gemini embedding model: '%s' on %s", candidate, ver)
                res = (ver, candidate)
                _GEMINI_MODEL_CACHE[cache_key] = res
                return res

    # 4. Fallback to any model supporting embedContent
    for ver in ["v1beta", "v1"]:
        if available_by_version[ver]:
            res = (ver, available_by_version[ver][0])
            _GEMINI_MODEL_CACHE[cache_key] = res
            return res

    return ("v1beta", clean_preferred)


def _fetch_gemini_embeddings_batch(
    texts: Sequence[str],
    api_key: str,
    model: str = "gemini-embedding-001",
) -> List[List[float]]:
    """Direct REST call to Google AI Studio batchEmbedContents endpoint with self-healing model resolution.

    Bypasses proxy routing errors and auto-heals model deprecations.
    """
    clean_key = api_key.strip()
    if not clean_key:
        raise ValueError("Google Gemini API key is missing or empty.")

    # Automatically resolve active API version and model for this API key
    api_version, active_model = _resolve_gemini_embedding_model(clean_key, preferred=model)
    url = f"https://generativelanguage.googleapis.com/{api_version}/models/{active_model}:batchEmbedContents?key={clean_key}"
    headers = {
        "x-goog-api-key": clean_key,
        "Content-Type": "application/json",
    }

    all_embeddings: List[List[float]] = []
    chunk_size = 32

    with httpx.Client(timeout=30.0) as http_client:
        for i in range(0, len(texts), chunk_size):
            chunk = texts[i : i + chunk_size]
            payload = {
                "requests": [
                    {
                        "model": f"models/{active_model}",
                        "content": {"parts": [{"text": t}]},
                    }
                    for t in chunk
                ]
            }
            resp = http_client.post(url, headers=headers, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("embeddings", []):
                    all_embeddings.append(item.get("values", []))
            else:
                logger.warning(
                    "batchEmbedContents for model '%s' on %s returned HTTP %d: %s. Falling back to single embedContent calls.",
                    active_model,
                    api_version,
                    resp.status_code,
                    resp.text,
                )
                for t in chunk:
                    single_url = f"https://generativelanguage.googleapis.com/{api_version}/models/{active_model}:embedContent?key={clean_key}"
                    single_payload = {
                        "model": f"models/{active_model}",
                        "content": {"parts": [{"text": t}]},
                    }
                    s_resp = http_client.post(single_url, headers=headers, json=single_payload)
                    if s_resp.status_code == 200:
                        s_data = s_resp.json()
                        all_embeddings.append(s_data.get("embedding", {}).get("values", []))
                    else:
                        raise RuntimeError(
                            f"Google Gemini embedContent failed for model '{active_model}' (HTTP {s_resp.status_code}): {s_resp.text}"
                        )

    return all_embeddings


def get_embedding(
    text: str,
    client: OpenAI,
    model: Optional[str] = None,
) -> List[float]:
    """Generate dense vector embedding for a single text string.

    Args:
        text: Input string (e.g. course learning outcomes).
        client: Authenticated OpenAI or Gemini client.
        model: Embedding model name (defaults to PipelineSettings).

    Returns:
        Vector of floats representing the embedding.
    """
    embeddings = get_embeddings_batch([text], client=client, model=model)
    return embeddings[0]


def _embedding_cache_key(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}\n{text}".encode("utf-8")).hexdigest()


def _load_embeddings_cache(cache_dir: Optional[Path] = None) -> dict[str, list[float]]:
    target_dir = cache_dir or CACHE_DIR
    path = target_dir / "embeddings_cache.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.debug("Ignoring unreadable embeddings cache: %s", exc)
        return {}


def _save_embeddings_cache(cache: dict[str, list[float]], cache_dir: Optional[Path] = None) -> None:
    target_dir = cache_dir or CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "embeddings_cache.json"
    if len(cache) > _MAX_EMBEDDING_CACHE_ENTRIES:
        excess = len(cache) - _MAX_EMBEDDING_CACHE_ENTRIES
        for old_k in list(cache.keys())[:excess]:
            cache.pop(old_k, None)
    try:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(path)
    except Exception as exc:
        logger.debug("Could not persist embeddings cache: %s", exc)


def _should_use_disk_cache(client: OpenAI, cache_dir: Optional[Path]) -> bool:
    if cache_dir is not None:
        return True
    emb_attr = getattr(client, "embeddings", None)
    create_attr = getattr(emb_attr, "create", None) if emb_attr is not None else None
    for obj in (client, emb_attr, create_attr):
        if obj is not None and "Mock" in type(obj).__name__:
            return False
    base_url_str = str(getattr(client, "base_url", ""))
    api_key = str(getattr(client, "api_key", ""))
    is_local = "localhost" in base_url_str or "127.0.0.1" in base_url_str or api_key == "ollama"
    return is_local or is_valid_api_key(api_key)


def get_embeddings_batch(
    texts: Sequence[str],
    client: OpenAI,
    model: Optional[str] = None,
    batch_size: int = 64,
    cache_dir: Optional[Path] = None,
) -> List[List[float]]:
    """Generate vector embeddings for a sequence of texts in batched API calls with disk caching.

    Supports OpenAI (primary), plus Local/Ollama and legacy Gemini REST endpoints.
    """
    if not texts:
        return []

    settings = get_default_settings()
    target_model = model or settings.embedding_model
    sanitized_texts = [t.replace("\n", " ").strip() or "Empty syllabus" for t in texts]

    use_cache = _should_use_disk_cache(client, cache_dir)
    cache: dict[str, list[float]] = _load_embeddings_cache(cache_dir) if use_cache else {}

    cached_results: dict[int, list[float]] = {}
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for idx, txt in enumerate(sanitized_texts):
        if use_cache:
            ck = _embedding_cache_key(target_model, txt)
            vec = cache.get(ck)
            if isinstance(vec, list) and vec:
                cached_results[idx] = vec
                continue
        missing_indices.append(idx)
        missing_texts.append(txt)

    if missing_texts:
        base_url_str = str(getattr(client, "base_url", ""))
        is_gemini = "generativelanguage.googleapis.com" in base_url_str or "text-embedding-004" in target_model

        fetched: List[List[float]] = []
        if is_gemini:
            api_key = str(getattr(client, "api_key", ""))
            fetched = _fetch_gemini_embeddings_batch(missing_texts, api_key=api_key, model=target_model)
        else:
            for i in range(0, len(missing_texts), batch_size):
                chunk = missing_texts[i : i + batch_size]
                response = client.embeddings.create(
                    input=chunk,
                    model=target_model,
                )
                fetched.extend(item.embedding for item in response.data)

        for idx, txt, vec in zip(missing_indices, missing_texts, fetched):
            cached_results[idx] = vec
            if use_cache and vec:
                cache[_embedding_cache_key(target_model, txt)] = vec

        if use_cache and fetched:
            _save_embeddings_cache(cache, cache_dir=cache_dir)

    return [cached_results[i] for i in range(len(sanitized_texts))]


def cosine_similarity(
    vec_a: Union[np.ndarray, Sequence[float]],
    vec_b: Union[np.ndarray, Sequence[float]],
) -> float:
    """Compute mathematically robust cosine similarity between two dense vectors.

    Formula:
        similarity = (A . B) / (||A|| * ||B||)

    Handles zero-norm edge cases gracefully and clamps result to [-1.0, 1.0].

    Args:
        vec_a: First vector representation.
        vec_b: Second vector representation.

    Returns:
        Cosine similarity scalar float between -1.0 and 1.0.
    """
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))

    if norm_a == 0.0 or norm_b == 0.0:
        logger.debug("Encountered zero-norm vector during cosine similarity computation.")
        return 0.0

    dot_product = float(np.dot(a, b))
    similarity = dot_product / (norm_a * norm_b)

    # Numerical precision guard
    return max(-1.0, min(1.0, similarity))


def combine_embeddings(
    embeddings: Sequence[Union[np.ndarray, Sequence[float]]],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Compute the normalized weighted centroid of multiple course embeddings.

    When matching 1 Home course against a combination of 2 Host courses, the
    semantic representation of the bundle is represented by the normalized vector sum:
        v_bundle = sum(w_i * v_i) / || sum(w_i * v_i) ||

    If weights are provided (e.g. each course's ECTS credit proportion), the centroid
    accurately reflects the relative academic credit weight of each course.

    Args:
        embeddings: Sequence of vector embeddings.
        weights: Optional sequence of non-negative scalar weights (e.g. ECTS credits).

    Returns:
        Unit-length normalized combined vector as np.ndarray.
    """
    if not embeddings:
        raise ValueError("Cannot combine an empty list of embeddings.")

    vectors = [np.asarray(e, dtype=np.float32) for e in embeddings]

    if weights is not None:
        if len(weights) != len(embeddings):
            raise ValueError("Length of weights must match length of embeddings.")
        w_arr = np.asarray(weights, dtype=np.float32)
        total_w = float(np.sum(w_arr))
        if total_w > 0:
            normalized_w = w_arr / total_w
        else:
            normalized_w = np.ones(len(vectors), dtype=np.float32) / len(vectors)
        combined = sum(w * v for w, v in zip(normalized_w, vectors))
    else:
        combined = np.mean(vectors, axis=0)

    norm = float(np.linalg.norm(combined))
    if norm == 0.0:
        return combined

    return combined / norm


def embed_courses(
    courses: List[T],
    client: OpenAI,
    model: Optional[str] = None,
) -> List[T]:
    """Populate embedding attribute for each course instance in-place.

    Args:
        courses: List of course models (HomeCourse or HostCourse).
        client: Authenticated OpenAI client.
        model: Embedding model name.

    Returns:
        The mutated course list with computed embeddings attached.
    """
    courses_to_embed = [c for c in courses if c.embedding is None]
    if not courses_to_embed:
        return courses

    texts = [
        f"{c.course_name}: {c.learning_outcomes}".strip(": ")
        if c.learning_outcomes and c.learning_outcomes.strip()
        else c.course_name
        for c in courses_to_embed
    ]
    embeddings = get_embeddings_batch(texts, client, model=model)

    for course, emb in zip(courses_to_embed, embeddings):
        course.embedding = emb

    return courses

