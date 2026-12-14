"""Agentic Scraping Module for Erasmus Host & Home University Syllabi.

Performs domain-verified web search (via Tavily or Bing/DuckDuckGo fallback),
retrieves syllabus webpages, cleans DOM structures, detects SSO/login gates,
and uses LLM structured extraction to yield normalized HostCourse objects.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Callable, List, Optional
from urllib.parse import quote_plus, urljoin, urlparse

import httpx
from openai import OpenAI
from pydantic import ValidationError

from src.config import PipelineSettings, get_default_settings, is_valid_api_key, parse_structured_output
from src.models import (
    HostCourse,
    HostSyllabusExtraction,
    MultilingualCourseTitles,
    UniversitySearchStrategy,
)
from src.registry import (
    BLOCKED_DOMAINS,
    UniversityProfile,
    discover_and_register_university,
    get_country_metadata_for_domain,
    get_university_profile,
    is_url_on_domain,
)

logger = logging.getLogger(__name__)

# Common SSO, CAS, Shibboleth, and auth gateway URL signatures
AUTH_GATEWAY_PATTERNS = [
    r"login\.microsoftonline\.com",
    r"shibboleth",
    r"idp\.",
    r"/cas/login",
    r"/auth/login",
    r"/saml2/",
    r"sso\.",
    r"identity\.",
    r"okta\.com",
]

# Keywords indicating login or authentication requirements in HTML body
AUTH_BODY_KEYWORDS = [
    "please log in to view this",
    "institutional login required",
    "shibboleth single sign-on",
    "enter your university credentials",
    "access restricted to registered students",
    "authentication required",
    "sign in with your campus id",
    "cas – central authentication service",
]


def is_url_alive(url: str, timeout: float = 2.0) -> bool:
    """Probe if an HTTP/HTTPS URL is reachable and does not return 404/5xx error."""
    if not url or not url.startswith("http"):
        return False
    cfg = get_default_settings()
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, verify=False) as client:
            resp = client.head(url, headers={"User-Agent": cfg.user_agent})
            if resp.status_code < 400:
                return True
            if resp.status_code in (403, 404, 405):
                resp2 = client.get(url, headers={"User-Agent": cfg.user_agent}, timeout=timeout)
                return resp2.status_code < 400
    except Exception:
        pass
    return False


def canonicalize_host_course_url(
    course_code: Optional[str] = None,
    domain: Optional[str] = None,
    raw_url: Optional[str] = None,
    course_name: Optional[str] = None,
    verify_live: bool = False,
) -> str:
    """Format a valid university portal URL and replace dead/placeholder links with a domain search."""
    dom = (domain or "").lower().strip()
    raw = (raw_url or "").strip()

    # Prefer the human-readable course title (stripping leading code prefix if present)
    # and avoid English-only "syllabus" keyword so non-English portals match cleanly.
    clean_title = (course_name or "").strip()
    if course_code and clean_title.lower().startswith(course_code.lower()):
        clean_title = clean_title[len(course_code) :].lstrip(" -–:")
    search_term = f'"{clean_title}"' if clean_title else (course_code or "").strip()

    if not raw or any(p in raw for p in ["/predmety/prehled.html", "search://", "catalog://", "unknown"]):
        if dom and search_term:
            return f"https://www.google.com/search?q={quote_plus(f'site:{dom} {search_term}')}"
        return f"https://{dom}" if dom else ""

    if verify_live and raw.startswith("http"):
        if not is_url_alive(raw):
            logger.info("URL %s failed liveness check. Canonicalizing to domain search on %s", raw, dom)
            term = search_term or raw.split("/")[-1].replace("-", " ")
            return f"https://www.google.com/search?q={quote_plus(f'site:{dom} {term}')}"

    return raw


def detect_university_domain(target_university: str) -> Optional[str]:
    """Auto-detect official domain using the unified University Registry."""
    prof = get_university_profile(target_university)
    return prof.official_domain if prof else None


def translate_course_to_english(
    course_name: str,
    openai_client: Optional[OpenAI] = None,
    settings: Optional[PipelineSettings] = None,
) -> str:
    """Translate non-English course names into standard academic English."""
    cleaned = course_name.strip()
    if not openai_client:
        return cleaned

    lower = cleaned.lower()
    # Skip LLM only if the title consists solely of plain ASCII words matching common English patterns
    non_ascii = any(ord(ch) > 127 for ch in cleaned)
    non_english_markers = [
        " e ", " di ", " per ", " dei ", " del ", " dell'", " ed ", " laborator",
        " de ", " da ", " do ", " dos ", " das ", " em ", " para ", " com ",
        " und ", " für ", " von ", " der ", " die ", " das ",
        " y ", " en ", " por ", " para ", " et ", " pour ", " des ",
        " ve ", " ile ", " için ", " a ", " v ", " na ", " pro ",
    ]
    if not non_ascii and not any(m in f" {lower} " for m in non_english_markers):
        if any(
            k in lower
            for k in [
                "natural language", "computer graphics", "deep learning", "machine learning",
                "artificial intelligence", "data mining", "software engineering", "computer science",
                "cloud computing", "information retrieval", "game theory", "robotics", "swarm intelligence",
                "operating systems", "distributed systems", "database systems",
            ]
        ):
            return cleaned

    cfg = settings or get_default_settings()

    try:
        base_url_str = str(getattr(openai_client, "base_url", ""))
        is_gemini = "generativelanguage.googleapis.com" in base_url_str or "gemini" in cfg.chat_model.lower()
        if is_gemini:
            from src.config import _resolve_gemini_chat_model

            api_key = str(getattr(openai_client, "api_key", ""))
            ver, mod = _resolve_gemini_chat_model(api_key, cfg.chat_model)
            url = f"https://generativelanguage.googleapis.com/{ver}/models/{mod}:generateContent?key={api_key}"
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    f"Translate this university course title to standard academic English "
                                    f"(if already English, return unchanged): '{cleaned}'. "
                                    "Reply with ONLY the English title without punctuation or explanation."
                                )
                            }
                        ],
                    }
                ]
            }
            with httpx.Client(timeout=8.0) as http_client:
                r = http_client.post(url, json=payload, headers={"x-goog-api-key": api_key})
                if r.status_code == 200:
                    text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                    if text and len(text) < 100:
                        return text.strip('"\'')
        else:
            call_kwargs = {
                "model": cfg.chat_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Translate the course title to standard international academic English. "
                            "If already in English, return it unchanged. Reply with ONLY the title."
                        ),
                    },
                    {"role": "user", "content": cleaned},
                ],
                "temperature": 0.0,
                "max_tokens": 30,
            }
            if "localhost" in base_url_str or "127.0.0.1" in base_url_str or "ollama" in cfg.chat_model.lower():
                call_kwargs["extra_body"] = {"options": {"num_predict": 30}}

            resp = openai_client.chat.completions.create(**call_kwargs)
            text = resp.choices[0].message.content or ""
            if text.strip():
                return text.strip().strip('"\'')
    except Exception as exc:
        logger.debug("Course translation skipped (%s); using original title.", exc)

    return cleaned


def formulate_multilingual_course_titles(
    course_name: str,
    target_university: str,
    target_domain: Optional[str] = None,
    openai_client: Optional[OpenAI] = None,
    settings: Optional[PipelineSettings] = None,
    is_home_university: bool = False,
) -> MultilingualCourseTitles:
    """Formulate academic course titles in English and in the target university's national language."""
    cleaned = course_name.strip()
    cfg = settings or get_default_settings()
    eff_domain = (target_domain or "").lower()
    country, _, _ = get_country_metadata_for_domain(eff_domain)
    default_lang = {
        "Italy": "Italian",
        "Portugal": "Portuguese",
        "Turkey": "Turkish",
        "Germany": "German",
        "Austria": "German",
        "Spain": "Spanish",
        "France": "French",
        "Czech Republic": "Czech",
        "Poland": "Polish",
    }.get(country or "", "English")

    if not openai_client:
        return MultilingualCourseTitles(
            english_title=cleaned,
            local_title=cleaned,
            target_language=default_lang,
        )

    if is_home_university:
        eng = translate_course_to_english(cleaned, openai_client=openai_client, settings=cfg)
        return MultilingualCourseTitles(
            english_title=eng,
            local_title=cleaned,
            target_language=default_lang,
        )

    if eff_domain.endswith(".it") or "italy" in target_university.lower() or "italia" in target_university.lower():
        eng = translate_course_to_english(cleaned, openai_client=openai_client, settings=cfg)
        return MultilingualCourseTitles(
            english_title=eng,
            local_title=cleaned,
            target_language="Italian",
        )

    system_prompt = (
        "You are an academic multilingual course equivalence specialist for European university study plans.\n"
        "Given a course name and the target host university, determine:\n"
        "1. 'english_title': standard international university course title in English.\n"
        "2. 'target_language': primary national language of instruction of the target university "
        "(e.g. Portuguese, Turkish, German, French, Spanish, Czech, Polish, Italian, English).\n"
        "3. 'local_title': the official course title translated into that local university language. "
        "Set to English if the university instructs primarily in English.\n"
        "Output strictly following the schema."
    )
    user_prompt = (
        f"Course name from study plan: '{cleaned}'\n"
        f"Target host university: '{target_university}' (Domain: '{target_domain or 'unknown'}')\n\n"
        "Provide the standard English title and the official local language course title for this university."
    )

    try:
        result: MultilingualCourseTitles = parse_structured_output(
            client=openai_client,
            model=cfg.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=MultilingualCourseTitles,
            temperature=0.0,
            max_tokens=200,
        )
        if result and result.english_title:
            return result
    except Exception as exc:
        logger.debug("Structured multilingual title formulation failed (%s); using fallback.", exc)

    eng_fallback = translate_course_to_english(cleaned, openai_client=openai_client, settings=cfg)
    return MultilingualCourseTitles(
        english_title=eng_fallback,
        local_title=None,
        target_language=default_lang,
    )


_UNIVERSITY_STRATEGY_CACHE: dict[str, UniversitySearchStrategy] = {}


def plan_university_search_strategy(
    target_university: str,
    openai_client: Optional[OpenAI] = None,
    settings: Optional[PipelineSettings] = None,
    tavily_api_key: Optional[str] = None,
) -> UniversitySearchStrategy:
    """Analyze university name and formulate an autonomous dorking strategy using the University Registry."""
    clean_name = target_university.strip()
    cache_key = clean_name.lower()
    if cache_key in _UNIVERSITY_STRATEGY_CACHE:
        return _UNIVERSITY_STRATEGY_CACHE[cache_key]

    cfg = settings or get_default_settings()

    prof = get_university_profile(clean_name)
    if not prof:
        try:
            logger.info("University '%s' not in registry. Running automatic discovery...", clean_name)
            prof = discover_and_register_university(
                clean_name,
                search_func=lambda q, lim: search_web_urls(q, tavily_api_key=tavily_api_key, max_results=lim),
                openai_client=openai_client,
                chat_model=cfg.chat_model,
            )
        except Exception as exc:
            logger.warning("Agentic registry discovery failed for '%s': %s", clean_name, exc)

    if prof:
        strategy = UniversitySearchStrategy(
            official_domain=prof.official_domain,
            country=prof.country,
            local_syllabus_keywords=prof.syllabus_keywords or ["syllabus", "ECTS", "course"],
            relevant_faculty_keywords=["computer science", "informatics", "engineering"],
        )
        _UNIVERSITY_STRATEGY_CACHE[cache_key] = strategy
        return strategy

    fallback = UniversitySearchStrategy(
        official_domain="",
        local_syllabus_keywords=["syllabus", "ECTS", "course"],
    )
    _UNIVERSITY_STRATEGY_CACHE[cache_key] = fallback
    return fallback


def build_search_queries(
    course_name: str,
    target_university: str,
    target_domain: Optional[str] = None,
    english_name: Optional[str] = None,
    local_name: Optional[str] = None,
    strategy: Optional[UniversitySearchStrategy] = None,
    profile: Optional[UniversityProfile] = None,
    is_home_university: bool = False,
    restrict_to_domain: bool = True,
) -> List[str]:
    """Generate prioritized academic search queries dynamically formulated for any institution."""
    prof = profile or get_university_profile(target_university)
    domain = target_domain or (prof.official_domain if prof else (strategy.official_domain if strategy else detect_university_domain(target_university)))
    orig = course_name.strip()
    eng = (english_name or course_name).strip()
    loc = (local_name or "").strip()
    queries: List[str] = []

    if not domain:
        return [f'"{target_university}" "{orig}" syllabus -filetype:pdf', f'"{target_university}" "{eng}" syllabus -filetype:pdf']

    _, default_credits, default_kws = get_country_metadata_for_domain(domain)
    credit_term = prof.credit_terminology[0] if (prof and prof.credit_terminology) else default_credits[0]
    local_syl_term = (prof.syllabus_keywords[0] if (prof and prof.syllabus_keywords) else default_kws[0])
    prefix = prof.catalog_search_prefix if (prof and prof.catalog_search_prefix) else domain

    core_eng = re.sub(r"[:\-–—].*", "", eng).strip()
    clean_core = re.sub(
        r"^(?:Advanced|Foundations of|Introduction to|Laboratorio di|Fondamenti di)\s+",
        "",
        core_eng,
        flags=re.IGNORECASE,
    ).strip()

    portal_subdomain = ""
    if prof and prof.catalog_portal_url:
        parsed_portal = urlparse(prof.catalog_portal_url).netloc.lower()
        if (
            parsed_portal
            and parsed_portal != domain
            and parsed_portal != f"www.{domain}"
            and is_url_on_domain(prof.catalog_portal_url, domain)
        ):
            portal_subdomain = parsed_portal

    if is_home_university:
        if portal_subdomain:
            queries.append(f'site:{portal_subdomain} "{orig}" -filetype:pdf')
            queries.append(f'site:{portal_subdomain} "{orig}" {credit_term} -filetype:pdf')

        queries.append(f'site:{domain} "{orig}" -filetype:pdf')
        queries.append(f'site:{domain} "{orig}" {credit_term} -filetype:pdf')
        queries.append(f'site:{domain} "{orig}" {local_syl_term} -filetype:pdf')

        if eng.lower() != orig.lower():
            if portal_subdomain:
                queries.append(f'site:{portal_subdomain} "{eng}" -filetype:pdf')
            queries.append(f'site:{domain} "{eng}" -filetype:pdf')
            queries.append(f'site:{domain} "{eng}" {credit_term} -filetype:pdf')

        if prefix and prefix != domain and prefix != portal_subdomain:
            queries.append(f'site:{prefix} "{orig}" -filetype:pdf')
            if eng.lower() != orig.lower():
                queries.append(f'site:{prefix} "{eng}" -filetype:pdf')
    else:
        effective_prefix = portal_subdomain or (prefix if prefix != domain else "")
        if effective_prefix:
            target_term = loc if (loc and loc.lower() != eng.lower()) else eng
            queries.append(f'site:{effective_prefix} "{target_term}" -filetype:pdf')

        if loc and loc.lower() != eng.lower():
            queries.append(f'site:{domain} "{loc}" -filetype:pdf')
            queries.append(f'site:{domain} "{loc}" {credit_term} -filetype:pdf')
            queries.append(f'site:{domain} "{loc}" {local_syl_term} -filetype:pdf')

        queries.append(f'site:{domain} "{eng}" -filetype:pdf')
        queries.append(f'site:{domain} "{eng}" {credit_term} -filetype:pdf')

        if orig.lower() not in (eng.lower(), loc.lower()):
            queries.append(f'site:{domain} "{orig}" -filetype:pdf')
            queries.append(f'site:{domain} "{orig}" {credit_term} -filetype:pdf')

        if clean_core and clean_core.lower() != eng.lower() and len(clean_core) > 3:
            queries.append(f'site:{domain} "{clean_core}" {credit_term} -filetype:pdf')
            queries.append(f'site:{domain} "{clean_core}" -filetype:pdf')

        if not restrict_to_domain:
            queries.append(f'"{target_university}" "{eng}" syllabus -filetype:pdf')
            if loc and loc.lower() != eng.lower():
                queries.append(f'"{target_university}" "{loc}" syllabus -filetype:pdf')

    deduped: List[str] = []
    seen = set()
    for q in queries:
        norm = q.strip()
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(norm)

    return deduped


def _search_bing_fallback(query: str, max_results: int = 3) -> List[str]:
    """Scrape live search engine results from Bing without third-party API key."""
    from bs4 import BeautifulSoup
    from urllib.parse import quote

    cfg = get_default_settings()
    headers = {
        "User-Agent": cfg.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    url = f"https://www.bing.com/search?q={quote(query)}"
    links: List[str] = []

    try:
        with httpx.Client(timeout=10.0, headers=headers, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                for li in soup.find_all("li", class_="b_algo"):
                    a_tag = li.find("a")
                    if a_tag and a_tag.get("href"):
                        href = a_tag["href"]
                        if href.startswith("http") and "bing.com" not in href and "microsoft.com" not in href:
                            links.append(href)
    except Exception as exc:
        logger.debug("Bing search fallback error: %s", exc)

    return links[:max_results]


def _search_duckduckgo_fallback(query: str, max_results: int = 3) -> List[str]:
    """Direct HTTP fallback search without third-party API key."""
    from bs4 import BeautifulSoup
    from urllib.parse import parse_qs, unquote

    cfg = get_default_settings()
    headers = {
        "User-Agent": cfg.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    links: List[str] = []

    try:
        lite_url = "https://lite.duckduckgo.com/lite/"
        with httpx.Client(timeout=8.0, headers=headers, follow_redirects=True) as client:
            resp = client.post(lite_url, data={"q": query})
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                for a_tag in soup.find_all("a", class_="result-link"):
                    href = a_tag.get("href", "")
                    if "uddg=" in href:
                        parsed = parse_qs(urlparse(href).query)
                        target = parsed.get("uddg", [None])[0]
                        if target:
                            links.append(unquote(target))
                    elif href.startswith("http"):
                        links.append(href)
    except Exception as exc:
        logger.debug("DuckDuckGo Lite search error: %s", exc)

    if not links:
        try:
            url = "https://html.duckduckgo.com/html/"
            with httpx.Client(timeout=8.0, headers=headers, follow_redirects=True) as client:
                resp = client.post(url, data={"q": query})
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, "html.parser")
                    for a_tag in soup.find_all("a", class_="result__url"):
                        href = a_tag.get("href", "")
                        if "uddg=" in href:
                            parsed = parse_qs(urlparse(href).query)
                            target = parsed.get("uddg", [None])[0]
                            if target:
                                links.append(unquote(target))
                        elif href.startswith("http"):
                            links.append(href)
        except Exception as exc:
            logger.debug("DuckDuckGo HTML search error: %s", exc)

    seen = set()
    deduped = []
    for link in links:
        if link not in seen:
            seen.add(link)
            deduped.append(link)
    return deduped[:max_results]


def search_web_urls(
    query: str,
    tavily_api_key: Optional[str] = None,
    max_results: int = 3,
) -> List[str]:
    """Execute search query using Tavily API, with graceful Bing/DuckDuckGo fallback."""
    urls: List[str] = []

    if is_valid_api_key(tavily_api_key):
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=(tavily_api_key or "").strip())
            response = client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_raw_content=False,
            )
            for item in response.get("results", []):
                url = item.get("url")
                if url and url.startswith("http"):
                    urls.append(url)

            if urls:
                logger.info("Tavily retrieved %d URLs for query: %s", len(urls), query)
                return urls[:max_results]
        except Exception as exc:
            logger.warning("Tavily search encountered error: %s. Attempting fallback.", exc)

    try:
        urls = _search_bing_fallback(query, max_results=max_results)
        if urls:
            logger.info("Bing live search retrieved %d URLs.", len(urls))
            return urls[:max_results]
    except Exception as exc:
        logger.warning("Bing search failed: %s", exc)

    try:
        urls = _search_duckduckgo_fallback(query, max_results=max_results)
        if urls:
            logger.info("DuckDuckGo fallback retrieved %d URLs.", len(urls))
            return urls[:max_results]
    except Exception as exc:
        logger.warning("DuckDuckGo fallback failed: %s", exc)

    return urls


def _sanitize_scraped_text(text: str) -> str:
    """Remove null bytes and replacement characters produced by charset mismatches."""
    if not text:
        return ""
    return text.replace("\x00", "").replace("\ufffd", "")


def _decode_http_response_html(resp: httpx.Response) -> str:
    """Decode HTTP HTML bytes using declared charset, HTML <meta>, UTF-8, or Windows-1252."""
    raw_bytes = resp.content or b""
    if not raw_bytes:
        return ""

    candidates: list[str] = []
    meta_match = re.search(rb"charset\s*=\s*['\"]?([a-zA-Z0-9_-]+)", raw_bytes[:4096], re.IGNORECASE)
    if meta_match:
        candidates.append(meta_match.group(1).decode("ascii", errors="ignore").strip())
    if resp.charset_encoding:
        candidates.append(resp.charset_encoding)
    candidates.extend(["utf-8", "cp1252", "iso-8859-1"])

    for enc in candidates:
        if not enc:
            continue
        try:
            return _sanitize_scraped_text(raw_bytes.decode(enc, errors="strict"))
        except (LookupError, UnicodeDecodeError):
            continue

    return _sanitize_scraped_text(raw_bytes.decode("utf-8", errors="ignore"))


def fetch_and_clean_webpage(
    url: str,
    settings: PipelineSettings | None = None,
) -> tuple[str, Optional[str], str]:
    """Retrieve webpage HTML, detect auth gates, and extract cleaned textual content and title."""
    cfg = settings or get_default_settings()
    headers = {"User-Agent": cfg.user_agent, "Accept": "text/html,application/xhtml+xml"}
    page_title = ""

    try:
        with httpx.Client(timeout=cfg.http_timeout_seconds, headers=headers, follow_redirects=True, verify=False) as client:
            resp = client.get(url)

            if resp.status_code in (401, 403):
                logger.warning("HTTP %d Forbidden/Unauthorized on URL: %s", resp.status_code, url)
                return "", "login_required", ""

            if resp.status_code >= 400:
                logger.warning("HTTP %d error on URL: %s", resp.status_code, url)
                return "", "error", ""

            final_url = str(resp.url).lower()
            for pattern in AUTH_GATEWAY_PATTERNS:
                if re.search(pattern, final_url):
                    logger.warning("Redirected to SSO login wall (%s): %s", pattern, final_url)
                    return "", "login_required", ""

            raw_html = _decode_http_response_html(resp)
            if len(raw_html) > 300_000:
                raw_html = raw_html[:300_000]
            lower_html = raw_html.lower()

            for keyword in AUTH_BODY_KEYWORDS:
                if keyword in lower_html:
                    logger.warning("Page text contains login barrier keyword ('%s'): %s", keyword, url)
                    return "", "login_required", ""

    except httpx.TimeoutException:
        logger.warning("Timeout while fetching: %s", url)
        return "", "error", ""
    except Exception as exc:
        logger.warning("Network failure on %s: %s", url, exc)
        return "", "error", ""

    try:
        from bs4 import BeautifulSoup
        soup_title = BeautifulSoup(raw_html[:25000], "html.parser")
        h1 = soup_title.find("h1")
        if h1 and h1.get_text(" ", strip=True):
            page_title = " ".join(h1.get_text(" ", strip=True).split())
        elif soup_title.title and soup_title.title.get_text(" ", strip=True):
            page_title = " ".join(soup_title.title.get_text(" ", strip=True).split())
    except Exception:
        pass

    clean_text = ""

    try:
        import trafilatura

        extracted = trafilatura.extract(
            raw_html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        if extracted and len(extracted.strip()) > 60:
            clean_text = extracted.strip()
    except Exception as exc:
        logger.debug("Trafilatura extraction skipped: %s", exc)

    if not clean_text:
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(raw_html, "html.parser")
            for elem in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
                elem.decompose()
            text = soup.get_text(separator="\n")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            clean_text = "\n".join(lines)
        except Exception as exc:
            logger.warning("BeautifulSoup parsing failed: %s", exc)
            return "", "error", page_title

    clean_text = _sanitize_scraped_text(clean_text)
    page_title = _sanitize_scraped_text(page_title)

    if len(clean_text) < 50:
        logger.warning("Extracted text is nearly empty for URL: %s", url)
        return "", "empty_content", page_title

    _store_last_raw_html(url, raw_html)
    return clean_text, None, page_title


_RAW_HTML_LOCK = threading.Lock()
_LAST_RAW_HTML_BY_URL: dict[str, str] = {}


def _store_last_raw_html(url: str, raw_html: str) -> None:
    with _RAW_HTML_LOCK:
        if len(_LAST_RAW_HTML_BY_URL) >= 32:
            oldest = next(iter(_LAST_RAW_HTML_BY_URL))
            _LAST_RAW_HTML_BY_URL.pop(oldest, None)
        _LAST_RAW_HTML_BY_URL[url] = raw_html


def _pop_last_raw_html(url: str) -> Optional[str]:
    with _RAW_HTML_LOCK:
        return _LAST_RAW_HTML_BY_URL.pop(url, None)


_DETAILED_SYLLABUS_SECTION_RE = re.compile(
    r"(?:course\s+content|topics\s+covered|learning\s+outcomes|knowledge:|skills:|"
    r"obiettivi\s+formativi|programma\s+del\s+corso|contenuti\s+del\s+corso|"
    r"conte[uú]dos\s+program[aá]ticos|assessment\s+methods|syllabus\s+details)",
    re.IGNORECASE,
)


def _has_detailed_syllabus_content(clean_text: str) -> bool:
    """Return True if extracted page text appears to hold a full syllabus rather than a brief blurb."""
    stripped = (clean_text or "").strip()
    if len(stripped) >= 900:
        return True
    if len(stripped) >= 450 and _DETAILED_SYLLABUS_SECTION_RE.search(stripped):
        return True
    return False


def _discover_deeper_syllabus_links(
    page_url: str,
    raw_html: str,
    course_name: str = "",
    course_code: Optional[str] = None,
) -> List[str]:
    """Find higher-detail same-domain syllabus links inside a wrapper/courseware page."""
    from bs4 import BeautifulSoup

    parsed_base = urlparse(page_url)
    base_domain = parsed_base.netloc.lower()
    if base_domain.startswith("www."):
        base_domain = base_domain[4:]

    candidates: dict[str, int] = {}

    # ZCU Courseware -> canonical ECTS syllabus URL synthesis when faculty/dept/code are visible
    if "portal.zcu.cz" in base_domain and "/courseware/" in page_url.lower():
        fac_m = re.search(r"Fakulta=([A-Z0-9_-]+)", raw_html, re.IGNORECASE)
        cw_m = re.search(r"/courseware/([a-z0-9_-]+)/([a-z0-9_-]+)", page_url, re.IGNORECASE)
        if fac_m and cw_m:
            ects_url = f"https://portal.zcu.cz/ects/fakulty/{fac_m.group(1).upper()}/{cw_m.group(1).upper()}/{cw_m.group(2).upper()}?lang=en"
            candidates[ects_url] = 220

    try:
        soup = BeautifulSoup(raw_html, "html.parser")
    except Exception:
        return sorted(candidates, key=lambda u: candidates[u], reverse=True)[:3]

    code_clean = (course_code or "").strip().lower()
    title_tokens = {
        w for w in re.findall(r"[a-zA-ZÀ-ÿ0-9]{4,}", (course_name or "").lower())
        if w not in {"course", "advanced", "introduction", "fundamentals"}
    }

    for a_tag in soup.find_all("a", href=True):
        href = (a_tag.get("href") or "").strip()
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue
        full_url = urljoin(page_url, href)
        low_u = full_url.lower()
        if not full_url.startswith("http") or not is_url_on_domain(full_url, base_domain):
            continue
        if full_url.rstrip("/") == page_url.rstrip("/"):
            continue
        if any(
            skip in low_u
            for skip in (
                ".pdf", "/saml/", "/login", "pc_lang=", "rozvrh", "timetable",
                "studijni-materialy", "po-fakultach", "o-predmetu",
            )
        ):
            continue

        score = 0
        if any(
            strong in low_u
            for strong in (
                "prohlizeni-predmet-sylabus", "/ects/", "ficha_uc_view", "ucurr_geral",
                "scheda-insegnamento", "insegnamento.php", "izlence",
            )
        ):
            score += 120
        elif any(mid in low_u for mid in ("sylabus", "syllabus", "course-unit", "predmet", "programma", "guia-docente", "modul")):
            score += 60

        anchor_txt = " ".join(a_tag.get_text(" ", strip=True).split()).lower()
        if any(kw in anchor_txt for kw in ("syllabus", "sylabus", "ects", "course content", "programma")):
            score += 40
        if code_clean and (code_clean in anchor_txt or code_clean in low_u):
            score += 30
        if title_tokens and any(tok in anchor_txt for tok in title_tokens):
            score += 20
        if "/courseware/" in low_u:
            score -= 50

        if score >= 40 and score > candidates.get(full_url, -1):
            candidates[full_url] = score

    return sorted(candidates, key=lambda u: candidates[u], reverse=True)[:3]


def fetch_best_syllabus_webpage(
    url: str,
    settings: PipelineSettings | None = None,
    course_name: str = "",
    course_code: Optional[str] = None,
) -> tuple[str, Optional[str], str, str]:
    """Fetch a course URL and automatically follow an internal syllabus link if it is a brief cover page.

    Returns:
        (clean_text, fail_status, page_title, resolved_url)
    """
    clean_text, fail_status, page_title = fetch_and_clean_webpage(url, settings=settings)
    raw_html = _pop_last_raw_html(url)
    if fail_status or not clean_text or raw_html is None:
        return clean_text, fail_status, page_title, url

    is_wrapper_url = any(w in url.lower() for w in ("/courseware/", "/o-predmetu"))
    if not is_wrapper_url and _has_detailed_syllabus_content(clean_text):
        return clean_text, None, page_title, url

    deeper_urls = _discover_deeper_syllabus_links(
        page_url=url,
        raw_html=raw_html,
        course_name=course_name,
        course_code=course_code,
    )
    best_text = clean_text
    best_title = page_title
    best_url = url

    for cand_url in deeper_urls[:2]:
        c_text, c_fail, c_title = fetch_and_clean_webpage(cand_url, settings=settings)
        _pop_last_raw_html(cand_url)
        if c_fail or not c_text:
            continue
        substantially_longer = len(c_text.strip()) >= len(best_text.strip()) + 150
        becomes_detailed = _has_detailed_syllabus_content(c_text) and not _has_detailed_syllabus_content(best_text)
        if substantially_longer or becomes_detailed:
            best_text = c_text
            best_title = c_title or best_title
            best_url = cand_url
            if _has_detailed_syllabus_content(best_text):
                break

    return best_text, None, best_title, best_url


def is_course_title_compatible(
    candidate_title: str,
    target_title: str,
    english_title: str = "",
    local_title: str = "",
) -> bool:
    """Verify that a candidate course title shares meaningful semantic tokens with the target course."""
    if not candidate_title or not target_title:
        return True

    clean_cand = re.sub(r"[\(\)\[\]\-_:;,\./\\]+", " ", candidate_title).strip()
    clean_target = re.sub(r"[\(\)\[\]\-_:;,\./\\]+", " ", target_title).strip()

    noise = {
        # English
        "a", "an", "the", "and", "or", "of", "for", "in", "on", "to", "at", "by", "from", "with",
        "course", "courses", "module", "modules", "unit", "units", "cfu", "ects", "akts", "credits",
        "part", "parte", "co", "annual", "tuition", "docente", "teaching", "staff", "curriculum",
        "syllabus", "semester", "academic", "year", "undergraduate", "graduate", "master", "bachelor",
        # Italian
        "di", "e", "ed", "del", "della", "dello", "dei", "degli", "delle", "il", "la", "le", "lo",
        "i", "gli", "un", "uno", "una", "per", "con", "tra", "fra", "su", "da", "corso", "corsi",
        "insegnamento", "insegnamenti", "modulo", "moduli", "crediti", "formativi", "professore",
        "canale", "sede", "dipartimento", "classe", "laurea",
        # German
        "der", "die", "das", "und", "für", "von", "im", "dem", "den", "des", "lehrveranstaltung", "modul",
        # Spanish / French / Portuguese
        "el", "los", "las", "y", "le", "les", "du", "pour", "avec", "cours",
        "do", "dos", "das", "em", "para", "com", "unidade", "curricular", "ficha", "disciplina",
        # Turkish / Czech
        "ve", "ile", "için", "ders", "izlence", "predmet", "sylabus",
    }

    def _tokenize(s: str) -> set[str]:
        words = re.findall(r"\b[a-zA-ZÀ-ÿğüşöçıİĞÜŞÖÇ0-9]{3,}\b", s.lower())
        return {w for w in words if w not in noise and not w.isdigit()}

    cand_toks = _tokenize(clean_cand)
    if not cand_toks:
        return True

    target_toks = _tokenize(clean_target)
    if english_title:
        target_toks |= _tokenize(english_title)
    if local_title:
        target_toks |= _tokenize(local_title)

    if not target_toks:
        return True

    if cand_toks & target_toks:
        return True

    for ct in cand_toks:
        for tt in target_toks:
            if len(ct) >= 4 and len(tt) >= 4 and (ct in tt or tt in ct):
                return True
            if len(ct) >= 5 and len(tt) >= 5 and ct[:5] == tt[:5]:
                return True

    return False


_DEGREE_PROGRAMME_TITLE_RE = re.compile(
    r"^(?:\d{4,7}\s*[-–:]\s*)?"
    r"(?:(?:bachelor|master)(?:'s)?\s+(?:of\s+science\s+|of\s+arts\s+)?(?:degree|programme|program)"
    r"|master\s+of\s+(?:science|arts|engineering)\s+in"
    r"|laurea\s+(?:triennale|magistrale)"
    r"|ph\.?\s*d\.?\s+in"
    r"|doctorate\s+(?:degree\s+)?in"
    r"|dottorato\s+(?:di\s+ricerca\s+)?in"
    r"|corsi?\s+di\s+laurea"
    r"|erasmus\s+mundus\s+joint\s+master)\b",
    re.IGNORECASE,
)

_DEGREE_OR_PLACEHOLDER_BODY_RE = re.compile(
    r"(?:\b(?:three-year|two-year|triennale)\s+(?:degree\s+)?program(?:me)?\s+(?:totaling|totals|worth|of)\s+(?:120|180|240|300)\s*(?:cfu|ects)\b"
    r"|\bprogram\s+spans\s+(?:two|three|four)\s+years\s+with\s+a\s+total\s+of\s+(?:120|180|240|300)\s*(?:cfu|ects)\b"
    r"|\b(?:contenuti|catalogo)[\s\S]{0,80}in\s+corso\s+di\s+aggiornamento\b"
    r"|\bsyllabus\s+(?:is\s+)?(?:not\s+yet|currently)\s+(?:available|published|being\s+updated)\b)",
    re.IGNORECASE,
)

_OVERVIEW_INDEX_URL_PATTERNS = (
    "courses-plans", "study-plan", "planos_estudos", "planos-estudos",
    "corso-di-laurea", "corsi-di-studio", "/corsi-di-laurea/",
    "/offerta-formativa/dottorato/", "/courses-i3s",
    "/lessons-plan", "/objectives", "/organization",
    "/presentation", "/attendance/instructions",
)


def is_overview_or_degree_url(url: str) -> bool:
    """Return True if URL points to a degree-level overview/plan page rather than a single course unit."""
    low_url = (url or "").strip().lower()
    if not low_url:
        return False
    has_unit_id = any(tok in low_url for tok in ("seuid=", "id=", "/attendance/lesson/", "/course-unit/", "/scheda/", "insegnamento.php"))
    if has_unit_id:
        return False
    return any(pat in low_url for pat in _OVERVIEW_INDEX_URL_PATTERNS)


def is_degree_programme_title(title: str) -> bool:
    """Return True if a title names an entire Bachelor/Master/Ph.D. programme rather than a single course."""
    return bool(_DEGREE_PROGRAMME_TITLE_RE.match(" ".join((title or "").strip().split())))


def extract_host_course_from_text(
    clean_text: str,
    source_url: str,
    target_university: str,
    openai_client: OpenAI,
    settings: PipelineSettings | None = None,
    page_title: Optional[str] = None,
    searched_course_name: Optional[str] = None,
    english_name: Optional[str] = None,
    local_name: Optional[str] = None,
) -> HostCourse:
    """Use an LLM to parse cleaned webpage text into a structured HostCourse."""
    cfg = settings or get_default_settings()

    # Reject explicitly blocked commercial/blog domains even if passed directly
    parsed_host = urlparse(source_url).netloc.lower()
    if any(b in parsed_host for b in BLOCKED_DOMAINS):
        return HostCourse(
            course_name="External Non-University Page",
            ects=1,
            learning_outcomes="Blocked non-academic external domain.",
            source_url=source_url,
            university=target_university,
            status="irrelevant",
            status_message=f"Rejected non-university domain: {parsed_host}",
        )

    low_url = source_url.lower()
    is_study_plan_index = is_overview_or_degree_url(low_url)
    if is_study_plan_index or _DEGREE_OR_PLACEHOLDER_BODY_RE.search(clean_text[:3000]):
        return HostCourse(
            course_name="Degree Programme Overview or Updating Page",
            ects=1,
            learning_outcomes="Webpage describes a whole degree/Ph.D. programme or an un-updated catalogue placeholder.",
            source_url=source_url,
            university=target_university,
            status="irrelevant",
            status_message="Page is a degree programme overview or catalogue-updating notice, not an individual course syllabus.",
        )

    is_known_catalog_url = (not is_study_plan_index) and any(
        p in low_url
        for p in [
            "/course-unit/", "/unit/", "/insegnamento/", "/insegnamenti", "/predmet/", "/module/", "/modul/",
            "/ects/", "/disciplinas/", "seuid=", "insegnamento.php", "ucurr_geral", "izlence",
            "/scheda/", "/programmi/", "/syllabi/", "/attendance/lesson/",
        ]
    )

    system_prompt = (
        "You are an expert Academic Registrar and Course Mining Specialist.\n"
        "Your task is to analyze university webpage text and extract structured course syllabus details.\n\n"
        "Guidelines:\n"
        "1. If this page describes a single official university course, module, or subject with its syllabus/contents, set `is_course_syllabus: true`.\n"
        "2. If this page describes an ENTIRE DEGREE PROGRAMME or Ph.D. track (Bachelor's/Master's/Ph.D. overview, 120/180/240 ECTS curriculum, programme objectives), a 'catalogue being updated / in corso di aggiornamento' placeholder, professor's homepage, faculty directory, multi-course study-plan table/index without individual syllabi, commercial certification/bootcamp, or news feed, set `is_course_syllabus: false`.\n"
        "3. If it is a login screen, Shibboleth, CAS, or requires campus credentials, set `is_protected_or_login_wall: true`.\n"
        "4. Extract the official `course_name` printed on the page. Never use a professor's name or an entire degree programme name as the course name.\n"
        "5. Extract the credit weighting in `ects` as an integer (look for CFU, ECTS, AKTS, credits, crediti, LP, créditos).\n"
        "6. Extract comprehensive `detailed_learning_outcomes` in Standard Academic English: ONLY topics, learning objectives, and assessment actually present in the text. NEVER write 'likely covers' or guess missing syllabus details!\n"
        "7. Set `is_target_course: true` ONLY if this webpage genuinely describes the target course searched (or its direct translation/equivalent), NOT a different subject or different module level (e.g. Advanced vs Core). Otherwise set `is_target_course: false`.\n\n"
        "Output strictly according to the Pydantic schema."
    )

    truncated_text = clean_text[: cfg.max_text_characters_for_llm]
    token_budget = 900

    user_prompt_lines = [
        f"Target University: {target_university}",
        f"Page URL: {source_url}",
    ]
    if searched_course_name:
        target_info = f"Target Course Searched: '{searched_course_name}'"
        if english_name and english_name.lower() != searched_course_name.lower():
            target_info += f" (English: '{english_name}')"
        if local_name and local_name.lower() not in (searched_course_name.lower(), (english_name or "").lower()):
            target_info += f" (Local: '{local_name}')"
        user_prompt_lines.append(target_info)
    if page_title:
        user_prompt_lines.append(f"Page Heading / Title: {page_title}")
    if is_known_catalog_url:
        user_prompt_lines.append("Note: This URL belongs to an official university course catalog structure.")
    user_prompt_lines.append(f"\nWebpage Content:\n{truncated_text}")
    user_content = "\n".join(user_prompt_lines)

    ects_pattern = r"(?:(?:ECTS|AKTS|credits?|crediti(?: formativi)?|créditos|kredit[uůy]?|CFU)\s*[:=\-]?\s*(\d{1,2})|(\d{1,2})\s*(?:ECTS|AKTS|credits?|crediti|créditos|kredit[uůy]?|CFU)\b)"
    academic_markers = [
        "learning outcomes", "course contents", "obiettivi formativi", "programma del corso",
        "assessment methods", "prerequisites", "docente", "insegnamento", "sylabus", "ects", "akts",
        "cfu", "ssd", "unidade curricular", "conteúdos programáticos", "ficha de unidade",
        "ders izlencesi", "öğrenme çıktıları", "modulhandbuch",
    ]

    try:
        parsed: HostSyllabusExtraction = parse_structured_output(
            client=openai_client,
            model=cfg.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            response_format=HostSyllabusExtraction,
            temperature=0.0,
            max_tokens=token_budget,
        )

        if parsed.is_protected_or_login_wall:
            return HostCourse(
                course_name="Restricted Access Course",
                ects=1,
                learning_outcomes="Protected by University SSO authentication.",
                source_url=source_url,
                university=target_university,
                status="login_required",
                status_message="Page is gated behind university authentication.",
            )

        ects_match = re.search(ects_pattern, clean_text, re.IGNORECASE)
        has_academic_indicators = is_known_catalog_url or any(kw in clean_text.lower() for kw in academic_markers)

        if not parsed.is_course_syllabus or not parsed.course_name:
            if not is_study_plan_index and ects_match and has_academic_indicators and not is_degree_programme_title(parsed.course_name or ""):
                raw_val = int(ects_match.group(1) or ects_match.group(2))
                inferred_ects = raw_val if 1 <= raw_val <= 30 else 6

                resolved_name = parsed.course_name
                if not resolved_name or resolved_name.lower() in ("irrelevant webpage", "unknown"):
                    if page_title:
                        clean_t = re.sub(
                            r"\s*[-—|]\s*(?:Università|University|UniBo|Alma Mater|Politecnico|Didattica).*",
                            "",
                            page_title,
                            flags=re.IGNORECASE,
                        ).strip()
                        if len(clean_t) > 3:
                            resolved_name = clean_t
                    if not resolved_name:
                        resolved_name = urlparse(source_url).path.split("/")[-1] or "Curriculum Course Unit"

                if searched_course_name and not is_course_title_compatible(
                    candidate_title=resolved_name or "",
                    target_title=searched_course_name,
                    english_title=english_name or "",
                    local_title=local_name or "",
                ):
                    return HostCourse(
                        course_name=resolved_name or "Mismatched Academic Course",
                        ects=inferred_ects,
                        learning_outcomes=f"Webpage describes '{resolved_name}', which does not match '{searched_course_name}'.",
                        source_url=source_url,
                        university=target_university,
                        status="irrelevant",
                        status_message=f"Subject mismatch: page describes '{resolved_name}', not '{searched_course_name}'.",
                    )

                return HostCourse(
                    course_name=resolved_name or "Curriculum Course Unit",
                    ects=inferred_ects,
                    learning_outcomes=parsed.detailed_learning_outcomes or clean_text[:2000],
                    source_url=source_url,
                    university=target_university,
                    status="success",
                )

            return HostCourse(
                course_name="Irrelevant Webpage",
                ects=1,
                learning_outcomes="Webpage does not contain individual course syllabus information.",
                source_url=source_url,
                university=target_university,
                status="irrelevant",
                status_message=parsed.failure_reason or "Page is not an individual course syllabus.",
            )

        ects_val = parsed.ects if (parsed.ects is not None and 1 <= parsed.ects <= 30) else None
        if not ects_val:
            if ects_match:
                raw_val = int(ects_match.group(1) or ects_match.group(2))
                ects_val = raw_val if 1 <= raw_val <= 30 else 6
            elif is_known_catalog_url or has_academic_indicators:
                ects_val = 6
            else:
                return HostCourse(
                    course_name=parsed.course_name or "Irrelevant Webpage",
                    ects=1,
                    learning_outcomes="Page lacks ECTS credit indicators or official syllabus metadata.",
                    source_url=source_url,
                    university=target_university,
                    status="irrelevant",
                    status_message="Rejected page without ECTS or official syllabus structure.",
                )

        final_name = parsed.course_name
        if page_title and (not final_name or len(final_name) < 3 or "portal" in final_name.lower()):
            clean_t = re.sub(
                r"\s*[-—|]\s*(?:Università|University|UniBo|Alma Mater|Politecnico|Didattica).*",
                "",
                page_title,
                flags=re.IGNORECASE,
            ).strip()
            if len(clean_t) > 3:
                final_name = clean_t

        if is_degree_programme_title(final_name or ""):
            return HostCourse(
                course_name=final_name or "Degree Programme",
                ects=1,
                learning_outcomes="Webpage describes an entire degree programme rather than a single course syllabus.",
                source_url=source_url,
                university=target_university,
                status="irrelevant",
                status_message=f"Rejected entire degree programme: '{final_name}'.",
            )

        low_name = final_name.lower() if final_name else ""
        if any(bad in low_name for bad in ["(didattica)", "didattica docente", "home page", "curriculum vitae", "dottorato in"]):
            if not any(k in clean_text.lower() for k in academic_markers):
                return HostCourse(
                    course_name="Irrelevant Faculty Directory",
                    ects=1,
                    learning_outcomes="Webpage is a faculty directory, not a single course syllabus.",
                    source_url=source_url,
                    university=target_university,
                    status="irrelevant",
                    status_message=f"Rejected directory page: '{final_name}'.",
                )

        if searched_course_name:
            is_title_compat = is_course_title_compatible(
                candidate_title=final_name or "",
                target_title=searched_course_name,
                english_title=english_name or "",
                local_title=local_name or "",
            )
            if not parsed.is_target_course or not is_title_compat:
                return HostCourse(
                    course_name=final_name or "Mismatched Academic Course",
                    ects=ects_val,
                    learning_outcomes=f"Webpage describes '{final_name}', which does not correspond to '{searched_course_name}'.",
                    source_url=source_url,
                    university=target_university,
                    status="irrelevant",
                    status_message=f"Subject mismatch: page describes '{final_name}', not '{searched_course_name}'.",
                )

        learning_outcomes_val = parsed.detailed_learning_outcomes or f"Course covering topics in {final_name}."

        return HostCourse(
            course_name=final_name,
            ects=ects_val,
            learning_outcomes=learning_outcomes_val,
            source_url=source_url,
            university=target_university,
            status="success",
        )

    except (ValidationError, Exception) as exc:
        logger.warning("LLM extraction failed or validation error: %s; evaluating heuristic recovery.", exc)
        ects_match = re.search(ects_pattern, clean_text, re.IGNORECASE)
        has_academic_indicators = is_known_catalog_url or any(kw in clean_text.lower() for kw in academic_markers)
        if ects_match and has_academic_indicators:
            raw_val = int(ects_match.group(1) or ects_match.group(2))
            ects_inferred = raw_val if 1 <= raw_val <= 30 else 6
            resolved_name = None
            if page_title:
                clean_t = re.sub(
                    r"\s*[-—|]\s*(?:Università|University|UniBo|Alma Mater|Politecnico|Didattica).*",
                    "",
                    page_title,
                    flags=re.IGNORECASE,
                ).strip()
                if len(clean_t) > 3:
                    resolved_name = clean_t
            if not resolved_name:
                resolved_name = urlparse(source_url).path.split("/")[-1] or "Academic Course Unit"

            if searched_course_name and not is_course_title_compatible(
                candidate_title=resolved_name or "",
                target_title=searched_course_name,
                english_title=english_name or "",
                local_title=local_name or "",
            ):
                return HostCourse(
                    course_name=resolved_name or "Mismatched Academic Course",
                    ects=ects_inferred,
                    learning_outcomes=f"Webpage describes '{resolved_name}', not '{searched_course_name}'.",
                    source_url=source_url,
                    university=target_university,
                    status="irrelevant",
                    status_message=f"Subject mismatch: page describes '{resolved_name}', not '{searched_course_name}'.",
                )

            return HostCourse(
                course_name=resolved_name or "Academic Course Unit",
                ects=ects_inferred,
                learning_outcomes=clean_text[:2000] if clean_text else "University syllabus course covering core topics.",
                source_url=source_url,
                university=target_university,
                status="success",
                status_message=f"Heuristic extraction from verified academic webpage ({ects_inferred} ECTS)",
            )

        return HostCourse(
            course_name="Irrelevant Webpage",
            ects=1,
            learning_outcomes="Webpage does not contain syllabus content.",
            source_url=source_url,
            university=target_university,
            status="irrelevant",
            status_message=f"Extraction failed: {exc}",
        )


def scrape_syllabi_for_course(
    course_name: str,
    target_university: str,
    openai_client: OpenAI,
    tavily_api_key: Optional[str] = None,
    target_domain: Optional[str] = None,
    settings: PipelineSettings | None = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    is_home_university: bool = False,
) -> List[HostCourse]:
    """Domain-verified agentic search and scraper pipeline for a single course syllabus."""
    cfg = settings or get_default_settings()

    if progress_callback:
        progress_callback(f"Formulating academic multilingual queries for: {course_name}...")

    multilingual = formulate_multilingual_course_titles(
        course_name=course_name,
        target_university=target_university,
        target_domain=target_domain,
        openai_client=openai_client,
        settings=cfg,
        is_home_university=is_home_university,
    )
    eng_title = multilingual.english_title
    local_title = multilingual.local_title

    prof = get_university_profile(target_university)
    if not prof:
        strategy = plan_university_search_strategy(
            target_university=target_university,
            openai_client=openai_client,
            settings=cfg,
            tavily_api_key=tavily_api_key,
        )
        effective_domain = target_domain or strategy.official_domain
        prof = get_university_profile(target_university)
    else:
        effective_domain = target_domain or prof.official_domain
        strategy = UniversitySearchStrategy(
            official_domain=effective_domain,
            country=prof.country,
            local_syllabus_keywords=prof.syllabus_keywords or ["syllabus", "ECTS", "course"],
        )

    queries = build_search_queries(
        course_name=course_name,
        target_university=target_university,
        target_domain=effective_domain,
        english_name=eng_title,
        local_name=local_title,
        strategy=strategy,
        profile=prof,
        is_home_university=is_home_university,
        restrict_to_domain=cfg.restrict_to_official_domain,
    )

    host_courses: List[HostCourse] = []
    seen_urls: set[str] = set()
    found_success = False
    used_query = queries[0] if queries else ""

    IRRELEVANT_PATTERNS = [
        "pagina=pubblicazione",
        "pagina=ricerca",
        "pagina=avvisi",
        "pagina=curriculum",
        "/bandi/",
        "/verbale",
        "/rassegnastampa/",
        "/albo/",
        "/privacy",
        "/cookies",
        "/notizie/",
        "/eventi/",
        "/modulistica/",
        "/personale-docente/",
        "wpage.",
        "/wpage/",
        "/~",
        "didattica.htm",
        "didattica.html",
        "nettuno.unina.it",
    ]

    for q_idx, q in enumerate(queries[:5], start=1):
        if found_success:
            break

        used_query = q
        if progress_callback:
            progress_callback(f"🌐 Academic query [{q_idx}/5]: {q[:60]}...")

        raw_urls = search_web_urls(q, tavily_api_key=tavily_api_key, max_results=max(3, cfg.max_search_results))

        candidate_urls: List[str] = []
        for u in raw_urls:
            u_clean = u.strip()
            u_low = u_clean.lower()
            if not u_clean.startswith("http") or u_clean in seen_urls:
                continue
            if u_low.endswith(".pdf") or "iris." in u_low or "/retrieve/" in u_low:
                continue
            if any(bad in u_low for bad in IRRELEVANT_PATTERNS):
                continue

            host = urlparse(u_clean).netloc.lower()
            if any(b in host for b in BLOCKED_DOMAINS):
                continue
            if cfg.restrict_to_official_domain and effective_domain and not is_url_on_domain(u_clean, effective_domain):
                logger.debug("Filtered off-domain candidate %s (expected %s)", u_clean, effective_domain)
                continue

            seen_urls.add(u_clean)
            candidate_urls.append(u_clean)

        if not candidate_urls:
            continue

        def _candidate_priority(url_str: str) -> int:
            u_l = url_str.lower()
            if any(k in u_l for k in [
                "/insegnamenti/", "/insegnamenti-lm/", "/insegnamenti-lt/", "/teachings/",
                "/course-unit/", "/insegnamento/", "pagina=insegnamento", "/predmet/",
                "/module/", "/subject/", "/disciplinas/", "ucurr_geral", "izlence",
            ]):
                return 0
            if any(k in u_l for k in ["/scheda/", "/cds/"]):
                return 1
            return 2

        candidate_urls.sort(key=_candidate_priority)

        for idx, url in enumerate(candidate_urls, start=1):
            if progress_callback:
                parsed_domain = urlparse(url).netloc
                progress_callback(f"Scraping candidate [{idx}/{len(candidate_urls)}] from {parsed_domain}...")

            clean_text, failure_status, page_title = fetch_and_clean_webpage(url, settings=cfg)

            if failure_status == "login_required":
                host_courses.append(
                    HostCourse(
                        course_name=f"Protected Course ({urlparse(url).path.split('/')[-1] or 'Syllabus'})",
                        ects=1,
                        learning_outcomes="Protected by University SSO/Shibboleth login portal.",
                        source_url=url,
                        university=target_university,
                        status="login_required",
                        status_message=f"Access restricted by university SSO login wall at: {url}",
                    )
                )
                continue

            if failure_status in ("empty_content", "error") or not clean_text:
                continue

            if progress_callback:
                progress_callback(f"Extracting syllabus concepts via LLM from {urlparse(url).netloc}...")

            extracted_course = extract_host_course_from_text(
                clean_text=clean_text,
                source_url=url,
                target_university=target_university,
                openai_client=openai_client,
                settings=cfg,
                page_title=page_title,
                searched_course_name=course_name,
                english_name=eng_title,
                local_name=local_title,
            )

            if extracted_course.status == "success":
                host_courses = [c for c in host_courses if c.status == "success"]
                host_courses.append(extracted_course)
                found_success = True
                logger.info(
                    "Extracted valid syllabus '%s' (%d ECTS) on %s",
                    extracted_course.course_name,
                    extracted_course.ects,
                    url,
                )
                break
            elif extracted_course.status in ("login_required", "irrelevant"):
                if progress_callback and extracted_course.status == "irrelevant":
                    progress_callback(f"Candidate rejected ({extracted_course.course_name} != {course_name}). Checking next candidate...")
                if not any(c.source_url == extracted_course.source_url for c in host_courses):
                    host_courses.append(extracted_course)

    if found_success:
        host_courses = [c for c in host_courses if c.status == "success"]

    if not host_courses:
        search_query_url = f"https://www.google.com/search?q={quote_plus(f'site:{effective_domain or target_university} {course_name} syllabus')}"
        host_courses.append(
            HostCourse(
                course_name=f"No Live Syllabus Found ({course_name})",
                ects=1,
                learning_outcomes=f"Web search found no accessible public course syllabus pages on {effective_domain or target_university} for '{course_name}' ({eng_title}).",
                source_url=search_query_url,
                university=target_university,
                status="not_found",
                status_message=f"Web search yielded 0 verified candidate URLs. Last tried query: {used_query}",
            )
        )

    return host_courses
