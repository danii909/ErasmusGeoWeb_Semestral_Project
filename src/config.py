"""Global configuration, LLM client factory, and environment settings.

Supports multiple LLM backends: Google Gemini (via Google AI Studio),
OpenAI native models, and Local LLMs via Ollama / OpenAI-compatible servers.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional, Type, TypeVar
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

load_dotenv()

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MAX_SELECTABLE_HOME_COURSES = 6
T = TypeVar("T", bound=BaseModel)

MODEL_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "gemini-embedding-001": 768,
    "embedding-001": 768,
    "text-embedding-004": 768,
    "gemini-embedding-2": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "nomic-embed-text": 768,
    "bge-m3": 1024,
    "all-minilm": 384,
}


def get_embedding_dimension(model_name: str, provider: str = "openai") -> int:
    """Resolve expected vector dimension for an embedding model."""
    clean = (model_name or "").lower().strip()
    for key, dim in MODEL_EMBEDDING_DIMENSIONS.items():
        if key in clean:
            return dim
    return 768 if provider.lower() in ("gemini", "ollama", "local") else 1536


def is_valid_api_key(key: Optional[str]) -> bool:
    """Return True if an API key is present and not an obvious placeholder."""
    clean = (key or "").strip()
    if not clean:
        return False
    low = clean.lower()
    return not (clean.startswith("your-") or "placeholder" in low or low == "changeme")


def clean_discovered_url(url: str) -> str:
    """Strip LLM web-search tracking parameters (e.g. utm_source=openai) and text fragments cleanly."""
    raw = (url or "").strip()
    if not raw or not raw.startswith("http"):
        return raw
    try:
        parsed = urlparse(raw)
        clean_params = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if not k.lower().startswith("utm_")
        ]
        fragment = "" if parsed.fragment.startswith(":~:text=") else parsed.fragment
        rebuilt = parsed._replace(query=urlencode(clean_params), fragment=fragment)
        return urlunparse(rebuilt)
    except Exception:
        return raw


@dataclass(frozen=True)
class PipelineSettings:
    """Immutable settings container for the correlation pipeline."""

    # Active Provider (OpenAI is the primary active backend; Gemini/Ollama kept only as legacy fallbacks)
    provider: Literal["gemini", "openai", "ollama", "local"] = "openai"

    # Models & Endpoints
    chat_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    ollama_base_url: str = "http://localhost:11434/v1"

    # API Keys
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None

    # Scraping & Search
    max_search_results: int = 2
    http_timeout_seconds: float = 12.0
    max_text_characters_for_llm: int = 20000
    restrict_to_official_domain: bool = True
    enable_frontier_crawler: bool = False
    user_agent: str = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )

    # Multi-Objective Matcher
    default_ects_tolerance: int = 9
    max_combination_size: int = 2
    top_k_matches: int = 3
    similarity_green_threshold: float = 75.0


def get_default_settings() -> PipelineSettings:
    """Retrieve configuration dynamically populated from environment variables."""
    raw_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if raw_provider in ("ollama", "local", "qwen"):
        provider: Literal["gemini", "openai", "ollama", "local"] = "ollama"
        chat_model = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b")
        embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    elif raw_provider == "gemini":
        provider = "gemini"
        chat_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    else:
        provider = "openai"
        chat_model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    return PipelineSettings(
        provider=provider,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dimension=get_embedding_dimension(embedding_model, provider),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        tavily_api_key=os.getenv("TAVILY_API_KEY"),
        max_search_results=int(os.getenv("MAX_SEARCH_RESULTS", "2")),
        http_timeout_seconds=float(os.getenv("HTTP_TIMEOUT_SECONDS", "12.0")),
        max_text_characters_for_llm=int(os.getenv("MAX_TEXT_CHARACTERS_FOR_LLM", "20000")),
        restrict_to_official_domain=os.getenv("RESTRICT_TO_OFFICIAL_DOMAIN", "true").lower() in ("1", "true", "yes"),
        enable_frontier_crawler=os.getenv("ENABLE_FRONTIER_CRAWLER", "false").lower() in ("1", "true", "yes"),
        default_ects_tolerance=int(os.getenv("DEFAULT_ECTS_TOLERANCE", "9")),
        max_combination_size=int(os.getenv("MAX_COURSE_COMBINATION_SIZE", "2")),
        top_k_matches=int(os.getenv("TOP_K_MATCHES", "3")),
        similarity_green_threshold=float(os.getenv("SIMILARITY_GREEN_THRESHOLD", "75.0")),
    )


def create_llm_client(provider: str, api_key: str = "", base_url: Optional[str] = None) -> OpenAI:
    """Instantiate OpenAI-compatible client for Google Gemini, OpenAI, or Local LLM (Ollama)."""
    clean_key = (api_key or "local-key").strip()
    prov = provider.lower()

    if prov == "gemini":
        logger.info("Initializing Google Gemini client via AI Studio endpoint.")
        return OpenAI(
            api_key=clean_key,
            base_url=GEMINI_BASE_URL,
        )
    elif prov in ("local", "ollama", "qwen"):
        url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        logger.info("Initializing Local LLM client via Ollama endpoint: %s", url)
        return OpenAI(
            api_key="ollama",
            base_url=url,
            timeout=180.0,
            max_retries=0,
        )

    return OpenAI(api_key=clean_key)


_GEMINI_CHAT_CACHE: dict[str, tuple[str, str]] = {}
_GEMINI_AVAILABLE_MODELS: dict[str, dict[str, list[str]]] = {}
_MODELS_WITHOUT_WS_FILTERS: set[str] = set()


def _resolve_gemini_chat_model(api_key: str, preferred: str) -> tuple[str, str]:
    """Find a verified active chat model and API version (v1beta or v1) for this key."""
    clean_preferred = preferred.replace("models/", "").strip()
    cache_key = f"{api_key[:8]}_{clean_preferred}"
    if cache_key in _GEMINI_CHAT_CACHE:
        return _GEMINI_CHAT_CACHE[cache_key]

    available_by_version: dict[str, list[str]] = {"v1beta": [], "v1": []}

    for api_version in ["v1beta", "v1"]:
        url = f"https://generativelanguage.googleapis.com/{api_version}/models?key={api_key.strip()}"
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(url, headers={"x-goog-api-key": api_key.strip()})
                if resp.status_code == 200:
                    data = resp.json()
                    for m in data.get("models", []):
                        name = m.get("name", "").replace("models/", "")
                        methods = m.get("supportedGenerationMethods", [])
                        if "generateContent" in methods:
                            available_by_version[api_version].append(name)
                elif resp.status_code in (400, 403):
                    logger.warning("Google Gemini API returned auth error on %s (HTTP %d): %s", api_version, resp.status_code, resp.text)
                    raise ValueError(f"Invalid Google AI Studio API Key (HTTP {resp.status_code}): {resp.text}")
                else:
                    logger.warning("GET /models on %s returned HTTP %d: %s", api_version, resp.status_code, resp.text)
        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            logger.debug("Failed to list models for %s: %s", api_version, exc)

    _GEMINI_AVAILABLE_MODELS[api_key[:8]] = available_by_version

    if clean_preferred in available_by_version["v1beta"]:
        res = ("v1beta", clean_preferred)
        _GEMINI_CHAT_CACHE[cache_key] = res
        return res

    if clean_preferred in available_by_version["v1"]:
        res = ("v1", clean_preferred)
        _GEMINI_CHAT_CACHE[cache_key] = res
        return res

    candidates = [
        clean_preferred,
        f"{clean_preferred}-latest",
        f"{clean_preferred}-001",
        f"{clean_preferred}-002",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ]
    for cand in candidates:
        for ver in ["v1beta", "v1"]:
            if cand in available_by_version[ver]:
                logger.info("Auto-selected working Gemini chat model '%s' on %s", cand, ver)
                res = (ver, cand)
                _GEMINI_CHAT_CACHE[cache_key] = res
                return res

    for ver in ["v1beta", "v1"]:
        if available_by_version[ver]:
            res = (ver, available_by_version[ver][0])
            _GEMINI_CHAT_CACHE[cache_key] = res
            return res

    return ("v1beta", clean_preferred)


def repair_truncated_json(truncated_str: str) -> Optional[dict[str, Any]]:
    """Attempt to recover a valid dict from a truncated JSON string."""
    raw = truncated_str.strip()
    if not raw:
        return None

    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        res = json.loads(raw)
        if isinstance(res, dict):
            return res
    except Exception:
        pass

    pos = len(raw)
    while True:
        last_brace = raw.rfind("}", 0, pos)
        if last_brace == -1:
            break
        candidate = raw[: last_brace + 1].strip()
        open_brackets = candidate.count("[") - candidate.count("]")
        open_braces = candidate.count("{") - candidate.count("}")
        suffix = ("]" * max(0, open_brackets)) + ("}" * max(0, open_braces))
        try:
            res = json.loads(candidate + suffix)
            if isinstance(res, dict):
                return res
        except Exception:
            pos = last_brace

    return None


def _attach_web_search_citations(
    parsed_obj: Any,
    raw_citations: list[tuple[str, str]],
) -> None:
    """Clean discovered URLs and attach search citations without polluting Pydantic JSON schemas."""
    seen: dict[str, str] = {}
    for raw_url, raw_title in raw_citations:
        cleaned = clean_discovered_url(raw_url)
        if not cleaned or not cleaned.startswith("http"):
            continue
        title = (raw_title or "").strip()
        if cleaned not in seen or (title and not seen[cleaned]):
            seen[cleaned] = title

    clean_pairs = [(u, t) for u, t in seen.items()]
    if hasattr(parsed_obj, "_web_search_citations"):
        parsed_obj._web_search_citations = clean_pairs

    if hasattr(parsed_obj, "portal_urls"):
        existing_clean = [
            clean_discovered_url(u)
            for u in (getattr(parsed_obj, "portal_urls") or [])
            if u and str(u).strip()
        ]
        if not existing_clean and clean_pairs:
            setattr(parsed_obj, "portal_urls", [u for u, _ in clean_pairs[:8]])
        elif existing_clean:
            setattr(parsed_obj, "portal_urls", list(dict.fromkeys(existing_clean)))

    if hasattr(parsed_obj, "courses"):
        for c in getattr(parsed_obj, "courses") or []:
            for attr in ("source_url", "verified_syllabus_url"):
                if hasattr(c, attr):
                    val = getattr(c, attr)
                    if isinstance(val, str) and val.strip():
                        setattr(c, attr, clean_discovered_url(val))


def _call_gemini_native_structured(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    response_format: Type[T],
    temperature: float = 0.1,
    use_google_search: bool = False,
) -> T:
    """Direct REST call to Google AI Studio generateContent endpoint (optionally with Google Search Grounding)."""
    clean_model = model.replace("models/", "").strip()
    clean_key = api_key.strip()
    if not is_valid_api_key(clean_key):
        raise ValueError(
            "Google Gemini API key is missing or contains a placeholder value. "
            "Provide a valid Google AI Studio key starting with 'AIzaSy...'."
        )

    system_text = ""
    user_text = ""
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            system_text += content + "\n\n"
        else:
            user_text += content + "\n\n"

    schema_json = json.dumps(response_format.model_json_schema(), indent=2)
    prompt = (
        f"{user_text.strip()}\n\n"
        f"CRITICAL: Output must be a valid JSON object strictly matching this schema:\n{schema_json}\n"
        "Respond ONLY with raw JSON (no markdown fences or commentary)."
    )

    api_version, active_model = _resolve_gemini_chat_model(clean_key, clean_model)

    gen_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": 16384,
    }
    if "2.5" in active_model:
        gen_config["thinkingConfig"] = {"thinkingBudget": 1024}
    if not use_google_search:
        gen_config["response_mime_type"] = "application/json"

    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
    }
    if use_google_search:
        payload["tools"] = [{"google_search": {}}]

    if system_text.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_text.strip()}]}

    headers = {
        "x-goog-api-key": clean_key,
        "Content-Type": "application/json",
    }

    attempt_endpoints: list[tuple[str, str]] = [(api_version, active_model)]
    avail = _GEMINI_AVAILABLE_MODELS.get(clean_key[:8], {})
    for fallback_mod in ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"):
        if fallback_mod == active_model:
            continue
        for ver in ("v1beta", "v1"):
            if fallback_mod in avail.get(ver, []):
                attempt_endpoints.append((ver, fallback_mod))
                break

    attempt_errors: list[str] = []

    with httpx.Client(timeout=120.0) as http_client:
        for ver, mod in attempt_endpoints:
            url = f"https://generativelanguage.googleapis.com/{ver}/models/{mod}:generateContent?key={clean_key}"
            mod_gen_config = dict(gen_config)
            if "2.5" in mod:
                mod_gen_config["thinkingConfig"] = {"thinkingBudget": 1024}
            else:
                mod_gen_config.pop("thinkingConfig", None)
            mod_payload = dict(payload, generationConfig=mod_gen_config)

            for retry_idx in range(2):
                try:
                    resp = http_client.post(url, headers=headers, json=mod_payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        candidates = data.get("candidates", [])
                        if candidates:
                            parts = candidates[0].get("content", {}).get("parts", [])
                            if parts:
                                raw_json = "".join(p.get("text", "") for p in parts if "text" in p) or "{}"
                                cleaned = re.sub(r"^```(?:json)?\s*", "", raw_json.strip())
                                cleaned = re.sub(r"\s*```$", "", cleaned)
                                _GEMINI_CHAT_CACHE[f"{clean_key[:8]}_{clean_model}"] = (ver, mod)
                                try:
                                    parsed_obj = response_format.model_validate_json(cleaned)
                                except Exception as val_err:
                                    logger.warning("Gemini JSON validation failed (%s); attempting repair...", val_err)
                                    recovered = repair_truncated_json(cleaned)
                                    if recovered:
                                        parsed_obj = response_format.model_validate(recovered)
                                    else:
                                        raise

                                if use_google_search:
                                    chunks = (
                                        candidates[0]
                                        .get("groundingMetadata", {})
                                        .get("groundingChunks", [])
                                    )
                                    resolved_pairs: list[tuple[str, str]] = []
                                    for ch in chunks[:16]:
                                        web_meta = ch.get("web") or {}
                                        raw_uri = web_meta.get("uri", "")
                                        chunk_title = web_meta.get("title", "")
                                        if not raw_uri:
                                            continue
                                        try:
                                            if "vertexaisearch.cloud.google.com/grounding-api-redirect" in raw_uri:
                                                r_head = http_client.head(raw_uri, follow_redirects=True, timeout=4.0)
                                                final_u = str(r_head.url)
                                            else:
                                                final_u = raw_uri
                                            if final_u.startswith("http"):
                                                resolved_pairs.append((final_u, chunk_title))
                                        except Exception:
                                            pass
                                    _attach_web_search_citations(parsed_obj, resolved_pairs)

                                return parsed_obj
                            finish_reason = candidates[0].get("finishReason", "UNKNOWN")
                            attempt_errors.append(
                                f"{ver}/models/{mod} -> HTTP 200 with empty content parts (finishReason={finish_reason})"
                            )
                            logger.warning("Gemini %s/models/%s returned empty parts (finishReason=%s)", ver, mod, finish_reason)
                            break

                    if resp.status_code == 503 and retry_idx == 0:
                        logger.warning("Gemini %s/models/%s returned 503 (high demand). Retrying in 2s...", ver, mod)
                        time.sleep(2.0)
                        continue

                    attempt_errors.append(f"{ver}/models/{mod} -> HTTP {resp.status_code}: {resp.text[:300]}")

                    if resp.status_code in (400, 401, 403):
                        raise RuntimeError(f"Google Gemini Authentication/Key Error (HTTP {resp.status_code}): {resp.text}")
                    if resp.status_code == 429:
                        raise RuntimeError(f"Google Gemini Quota / Rate Limit Exceeded (HTTP 429): {resp.text}")

                    logger.warning("Gemini endpoint %s/models/%s returned %d", ver, mod, resp.status_code)
                    break
                except (RuntimeError, ValueError):
                    raise
                except Exception as req_err:
                    attempt_errors.append(f"{ver}/models/{mod} Request Error: {req_err}")
                    logger.warning("Request error on %s/models/%s: %s", ver, mod, req_err)
                    break

    raise RuntimeError(
        "Google Gemini generateContent failed on all candidate endpoints:\n" + "\n".join(attempt_errors)
    )


def parse_structured_output(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    response_format: Type[T],
    temperature: float = 0.1,
    max_tokens: Optional[int] = None,
    use_google_search: bool = False,
    use_web_search: bool = False,
    allowed_domains: Optional[list[str]] = None,
) -> T:
    """Universal structured output parser compatible with OpenAI, Google Gemini, and Local LLMs."""
    base_url_str = str(getattr(client, "base_url", ""))
    is_gemini = "generativelanguage.googleapis.com" in base_url_str or "gemini" in model.lower()
    is_local = "localhost" in base_url_str or "127.0.0.1" in base_url_str or any(
        k in model.lower() for k in ["qwen", "llama", "mistral", "local", "ollama"]
    )
    token_cap = max_tokens or (4000 if is_local else 4096)
    enable_web_search = bool(use_web_search or use_google_search)

    if is_gemini:
        api_key = str(getattr(client, "api_key", ""))
        return _call_gemini_native_structured(
            api_key=api_key,
            model=model,
            messages=messages,
            response_format=response_format,
            temperature=temperature,
            use_google_search=enable_web_search,
        )

    if not is_local and enable_web_search and hasattr(client, "responses"):
        system_text = "\n\n".join(m.get("content", "") for m in messages if m.get("role") == "system").strip()
        user_text = "\n\n".join(m.get("content", "") for m in messages if m.get("role") != "system").strip()
        clean_domains = [d.strip().lower() for d in (allowed_domains or []) if d and d.strip()]

        ws_candidates: list[dict[str, Any]] = []
        if clean_domains and model not in _MODELS_WITHOUT_WS_FILTERS:
            ws_candidates.append(
                {
                    "type": "web_search",
                    "search_context_size": "high",
                    "filters": {"allowed_domains": clean_domains},
                }
            )
        ws_candidates.append({"type": "web_search", "search_context_size": "high"})
        ws_candidates.append({"type": "web_search_preview"})

        last_ws_err: Optional[Exception] = None
        for ws_tool in ws_candidates:
            parse_attempts: list[dict[str, Any]] = []
            base_kwargs: dict[str, Any] = {
                "model": model,
                "instructions": system_text or None,
                "input": user_text,
                "tools": [ws_tool],
                "text_format": response_format,
                "temperature": temperature,
                "max_output_tokens": max(token_cap, 16384),
            }
            if ws_tool.get("type") == "web_search":
                with_sources = dict(base_kwargs)
                with_sources["include"] = ["web_search_call.action.sources"]
                parse_attempts.append(with_sources)
            parse_attempts.append(base_kwargs)

            for attempt_idx, attempt_kwargs in enumerate(parse_attempts):
                try:
                    resp = client.responses.parse(**attempt_kwargs)
                    parsed_ws = getattr(resp, "output_parsed", None)
                    if parsed_ws is not None:
                        cited_pairs: list[tuple[str, str]] = []
                        for out_item in getattr(resp, "output", []) or []:
                            action = getattr(out_item, "action", None)
                            if action:
                                if getattr(action, "url", None):
                                    cited_pairs.append((str(getattr(action, "url")), ""))
                                for src in getattr(action, "sources", []) or []:
                                    su = getattr(src, "url", "")
                                    if su:
                                        cited_pairs.append((str(su), ""))
                            for content_part in getattr(out_item, "content", []) or []:
                                for ann in getattr(content_part, "annotations", []) or []:
                                    u = getattr(ann, "url", "")
                                    t = getattr(ann, "title", "")
                                    if u:
                                        cited_pairs.append((str(u), str(t or "")))
                        _attach_web_search_citations(parsed_ws, cited_pairs)
                        return parsed_ws
                except ValidationError as val_exc:
                    last_ws_err = val_exc
                    raw_trunc = None
                    try:
                        raw_trunc = val_exc.errors()[0].get("input")
                    except Exception:
                        raw_trunc = None
                    if isinstance(raw_trunc, str) and raw_trunc.strip():
                        recovered = repair_truncated_json(raw_trunc)
                        if recovered:
                            try:
                                parsed_rep = response_format.model_validate(recovered)
                                logger.warning("Recovered valid partial structured output from truncated Responses JSON.")
                                _attach_web_search_citations(parsed_rep, [])
                                return parsed_rep
                            except Exception:
                                pass
                    logger.warning("OpenAI Responses web_search (%s) JSON validation failed: %s", ws_tool.get("type"), val_exc)
                    break
                except Exception as ws_exc:
                    last_ws_err = ws_exc
                    status_code = getattr(ws_exc, "status_code", None)
                    if status_code in (401, 403, 429):
                        raise
                    err_low = str(ws_exc).lower()
                    if "filters" in err_low and "filters" in ws_tool:
                        _MODELS_WITHOUT_WS_FILTERS.add(model)
                        logger.debug("Web search 'filters' not supported on model '%s'; using unfiltered search tool.", model)
                        break
                    logger.warning("OpenAI Responses web_search (%s) failed: %s", ws_tool.get("type"), ws_exc)
                    # Only retry without `include` if the server specifically rejected `include`
                    if attempt_idx == 0 and "include" not in err_low:
                        break
        if last_ws_err is not None:
            raise last_ws_err

    if not is_local:
        try:
            completion = client.beta.chat.completions.parse(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                response_format=response_format,
                temperature=temperature,
                max_tokens=token_cap,
            )
            parsed = completion.choices[0].message.parsed
            if isinstance(parsed, response_format):
                return parsed
        except Exception as exc:
            logger.debug("beta.parse unavailable (%s); using JSON schema fallback.", exc)

    schema_json = json.dumps(
        response_format.model_json_schema(),
        separators=(",", ":") if is_local else None,
        indent=None if is_local else 2,
    )
    schema_prompt = (
        f"\n\nCRITICAL: You must reply ONLY with a valid JSON object matching this JSON Schema:\n{schema_json}\n"
        "Do not include markdown codeblocks, explanations, or text outside the JSON object."
    )

    fallback_messages = list(messages)
    if fallback_messages and fallback_messages[0]["role"] == "system":
        fallback_messages[0] = {
            "role": "system",
            "content": fallback_messages[0]["content"] + schema_prompt,
        }
    else:
        fallback_messages.append({"role": "user", "content": schema_prompt})

    call_kwargs: dict[str, Any] = {
        "model": model,
        "messages": fallback_messages,
        "response_format": {"type": "json_object"},
        "temperature": temperature,
        "max_tokens": token_cap,
    }
    if is_local:
        call_kwargs["extra_body"] = {"options": {"num_predict": token_cap}}

    resp = client.chat.completions.create(**call_kwargs)

    content = resp.choices[0].message.content or "{}"
    cleaned = re.sub(r"^```(?:json)?\s*", "", content.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return response_format.model_validate_json(cleaned)
    except Exception as val_err:
        logger.warning("JSON validation failed (%s); attempting repair...", val_err)
        recovered = repair_truncated_json(cleaned)
        if recovered:
            try:
                return response_format.model_validate(recovered)
            except Exception:
                pass

        try:
            raw_dict = json.loads(cleaned)
            if isinstance(raw_dict, dict):
                for wrapper_key in ("content", "text", "parameters", "response", "data"):
                    if wrapper_key in raw_dict:
                        val = raw_dict[wrapper_key]
                        if isinstance(val, dict):
                            return response_format.model_validate(val)
                        elif isinstance(val, str):
                            val_clean = re.sub(r"^```(?:json)?\s*", "", val.strip())
                            val_clean = re.sub(r"\s*```$", "", val_clean)
                            return response_format.model_validate_json(val_clean)
        except Exception:
            pass
        raise
