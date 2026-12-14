"""Catalog-First University Harvester & Real Syllabus Verifier.

Resolves a target university's course catalog on demand via domain-restricted AI Web Search
(OpenAI / Gemini) or web scraping, verifies direct course syllabus URLs and authentic
syllabus contents before semantic matching, and persists verified catalogs to `data/catalogs/`.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Literal, Optional
from urllib.parse import urlparse

import httpx
from openai import OpenAI
from pydantic import BaseModel, Field, PrivateAttr

from src.config import (
    MAX_SELECTABLE_HOME_COURSES,
    PipelineSettings,
    clean_discovered_url,
    create_llm_client,
    get_default_settings,
    is_valid_api_key,
    parse_structured_output,
)
from src.models import DiscoveredHostCourseItem, HomeCourse, HostCourse
from src.registry import (
    BLOCKED_DOMAINS,
    UniversityProfile,
    discover_and_register_university,
    get_country_metadata_for_domain,
    get_university_profile,
    is_url_on_domain,
    register_university_profile,
)
from src.scraper import is_degree_programme_title, is_overview_or_degree_url

logger = logging.getLogger(__name__)

CATALOGS_DIR = Path(__file__).resolve().parent.parent / "data" / "catalogs"
CATALOGS_DIR.mkdir(parents=True, exist_ok=True)


class UniversityCatalog(BaseModel):
    """Persistent course catalog for a specific university and study field."""

    university_name: str
    official_domain: str
    department_or_field: str = ""
    portal_urls: List[str] = Field(default_factory=list)
    harvested_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source: Literal["gemini_grounded", "openai_web_search", "web_scraped", "migrated_verified", "manual"] = "gemini_grounded"
    courses: List[HostCourse] = Field(default_factory=list)


class GroundedCatalogDiscovery(BaseModel):
    """Structured output returned by AI catalog discovery."""

    _web_search_citations: list[tuple[str, str]] = PrivateAttr(default_factory=list)

    canonical_university_name: str = Field(..., description="Official university name.")
    official_domain: str = Field(..., description="Official root domain of the university (e.g. 'up.pt', 'ulisboa.pt', 'uc.pt').")
    portal_urls: List[str] = Field(default_factory=list, description="Official course catalog, study plan, or course unit URLs inspected.")
    courses: List[DiscoveredHostCourseItem] = Field(
        default_factory=list,
        description="List of authentic courses directly observed on retrieved official university pages.",
    )


class _VerifiedHostCourseSyllabus(BaseModel):
    """Single course syllabus verified directly from an official university webpage."""

    input_course_name: str = Field(..., description="Exact course name from the input list being verified.")
    official_course_name: str = Field(default="", description="Official title printed on the university's course page.")
    course_code: Optional[str] = Field(default=None, description="Official alphanumeric course code printed on the page, or null if absent.")
    ects: Optional[int] = Field(default=None, description="Exact integer ECTS credits stated on the course webpage (1 to 60).")
    verified_syllabus_url: str = Field(default="", description="Exact direct course/unit syllabus URL observed in search results (empty if not found).")
    learning_outcomes: str = Field(default="", description="Detailed authentic syllabus contents, topics, and learning outcomes read from the webpage in English.")
    found_real_page: bool = Field(default=False, description="True ONLY if an official course page on the university domain was genuinely found and read.")


class _BatchHostSyllabusVerification(BaseModel):
    """Batch response containing real syllabus details read from official course pages."""

    _web_search_citations: list[tuple[str, str]] = PrivateAttr(default_factory=list)

    courses: List[_VerifiedHostCourseSyllabus] = Field(default_factory=list)


def slugify_catalog_name(university_name: str, field: str = "") -> str:
    """Build a safe filesystem slug from university name (and optional field)."""
    uni_slug = re.sub(r"[^a-z0-9]+", "_", university_name.lower().strip()).strip("_")
    if not field or not field.strip():
        return uni_slug
    field_slug = re.sub(r"[^a-z0-9]+", "_", field.lower().strip()).strip("_")
    return f"{uni_slug}__{field_slug[:40]}"


def list_available_catalogs(catalogs_dir: Optional[Path] = None) -> List[UniversityCatalog]:
    """Return all cached university catalogs currently stored on disk."""
    target_dir = catalogs_dir or CATALOGS_DIR
    if not target_dir.exists():
        return []

    catalogs: List[UniversityCatalog] = []
    for path in sorted(target_dir.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            catalogs.append(UniversityCatalog.model_validate(data))
        except Exception as exc:
            logger.warning("Skipping invalid catalog file %s: %s", path.name, exc)
    return catalogs


def _catalog_field_matches(catalog_field: Optional[str], query_field: Optional[str]) -> bool:
    """Return True if a cached catalog's study field is compatible with the requested query field."""
    norm_q = (query_field or "").lower().strip()
    norm_c = (catalog_field or "").lower().strip()
    if not norm_q or not norm_c:
        return True
    if norm_q in norm_c or norm_c in norm_q:
        return True
    q_tokens = {tok for tok in re.findall(r"[a-zA-ZÀ-ÿ0-9]{4,}", norm_q)}
    c_tokens = {tok for tok in re.findall(r"[a-zA-ZÀ-ÿ0-9]{4,}", norm_c)}
    return bool(q_tokens & c_tokens)


def get_cached_catalog(
    university_name: str,
    field: Optional[str] = None,
    catalogs_dir: Optional[Path] = None,
) -> Optional[UniversityCatalog]:
    """Look up a persisted university catalog on disk (exact slug, alias, or domain match)."""
    if not university_name or not university_name.strip():
        return None

    target_dir = catalogs_dir or CATALOGS_DIR
    if not target_dir.exists():
        return None

    # 1. Exact slug check (with field first, then university-only if field-compatible)
    if field and field.strip():
        field_path = target_dir / f"{slugify_catalog_name(university_name, field)}.json"
        if field_path.exists():
            try:
                return UniversityCatalog.model_validate_json(field_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to parse catalog %s: %s", field_path.name, exc)

    uni_path = target_dir / f"{slugify_catalog_name(university_name)}.json"
    if uni_path.exists():
        try:
            uni_cat = UniversityCatalog.model_validate_json(uni_path.read_text(encoding="utf-8"))
            if _catalog_field_matches(uni_cat.department_or_field, field):
                return uni_cat
        except Exception as exc:
            logger.warning("Failed to parse catalog %s: %s", uni_path.name, exc)

    # 2. Match via registry profile (aliases / official_domain) or catalog metadata
    prof = get_university_profile(university_name)
    norm_query = university_name.lower().strip()
    norm_field = (field or "").lower().strip()

    all_catalogs = list_available_catalogs(target_dir)
    candidates: List[UniversityCatalog] = []
    for cat in all_catalogs:
        if cat.university_name.lower().strip() == norm_query:
            candidates.append(cat)
        elif prof and cat.official_domain.lower() == prof.official_domain.lower():
            candidates.append(cat)
        elif prof and any(a.lower() == cat.university_name.lower().strip() for a in prof.aliases):
            candidates.append(cat)
        elif norm_query in cat.university_name.lower() or cat.official_domain.lower() == norm_query:
            candidates.append(cat)

    if not candidates:
        return None

    if norm_field:
        candidates = [cat for cat in candidates if _catalog_field_matches(cat.department_or_field, norm_field)]
        if not candidates:
            return None

    # Prefer verified or most recently harvested catalog
    def _cat_rank(cat: UniversityCatalog) -> tuple[int, str]:
        verified_count = sum(1 for c in cat.courses if _is_course_syllabus_verified(c, cat.official_domain))
        return (verified_count, cat.harvested_at)

    candidates.sort(key=_cat_rank, reverse=True)
    return candidates[0]


def save_catalog(catalog: UniversityCatalog, catalogs_dir: Optional[Path] = None) -> Path:
    """Persist a UniversityCatalog to disk as JSON, removing duplicate slugs for the same (domain, field)."""
    target_dir = catalogs_dir or CATALOGS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify_catalog_name(catalog.university_name, catalog.department_or_field)
    out_path = target_dir / f"{slug}.json"

    norm_dom = catalog.official_domain.lower().strip()
    norm_field = catalog.department_or_field.lower().strip()
    for existing_path in list(target_dir.glob("*.json")):
        if existing_path == out_path:
            continue
        try:
            existing_cat = UniversityCatalog.model_validate_json(existing_path.read_text(encoding="utf-8"))
            if (
                existing_cat.source != "migrated_verified"
                and norm_dom
                and existing_cat.official_domain.lower().strip() == norm_dom
                and existing_cat.department_or_field.lower().strip() == norm_field
            ):
                existing_path.unlink(missing_ok=True)
                logger.info("Removed duplicate catalog slug: %s", existing_path.name)
        except Exception:
            pass

    def _clean_field(val: Optional[str]) -> Optional[str]:
        return val.replace("\x00", "").replace("\ufffd", "") if isinstance(val, str) else val

    serializable = catalog.model_copy(
        update={
            "courses": [
                c.model_copy(
                    update={
                        "embedding": None,
                        "course_name": _clean_field(c.course_name) or "",
                        "learning_outcomes": _clean_field(c.learning_outcomes) or "",
                        "course_code": _clean_field(c.course_code),
                    }
                )
                for c in catalog.courses
            ]
        }
    )
    out_path.write_text(serializable.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Persisted %d courses to catalog: %s", len(catalog.courses), out_path.name)
    return out_path


_SOFT_404_MARKERS = (
    "404 not found",
    "page not found",
    "página não encontrada",
    "pagina non trovata",
    "sayfa bulunamadı",
    "não existem dados",
    "no data found",
)


def _normalize_domain(domain: str) -> str:
    clean = (domain or "").lower().strip()
    return clean[4:] if clean.startswith("www.") else clean


def _is_root_homepage_url(url: str, official_domain: str) -> bool:
    """Return True if URL points to a bare institutional homepage (not a course catalog/unit)."""
    raw = (url or "").strip()
    if not raw or not raw.startswith("http"):
        return True
    if "google.com/search" in raw.lower():
        return True
    try:
        parsed = urlparse(raw)
        host = parsed.netloc.lower().split(":")[0]
        bare_host = host[4:] if host.startswith("www.") else host
        clean_dom = _normalize_domain(official_domain)
        is_exact_root = (bare_host == clean_dom) if clean_dom else False
        return is_exact_root and parsed.path in ("", "/") and not parsed.query
    except Exception:
        return False


def _is_direct_syllabus_url(url: str, official_domain: str) -> bool:
    """Return True if URL is an official domain-verified course webpage distinct from study-plan/degree overviews and search links."""
    raw = (url or "").strip()
    if not raw or not raw.startswith("http") or "google.com/search" in raw.lower():
        return False
    if _is_root_homepage_url(raw, official_domain):
        return False
    if is_overview_or_degree_url(raw):
        return False
    clean_dom = _normalize_domain(official_domain)
    if clean_dom and not is_url_on_domain(raw, clean_dom):
        return False
    return True


def _is_course_syllabus_verified(course: HostCourse, official_domain: str = "") -> bool:
    """True when a HostCourse holds a direct official URL and substantive syllabus provenance."""
    if course.status != "success":
        return False
    outcomes = (course.learning_outcomes or "").strip()
    has_rich_text = len(outcomes) >= 180
    src = course.syllabus_source or ""
    if src == "manual_input":
        return len(outcomes) >= 20
    # Treat brief courseware wrapper pages (<650 chars) as needing deeper syllabus verification
    if "/courseware/" in (course.source_url or "").lower() and len(outcomes) < 650:
        return False
    if src in ("scraped_live", "web_search_verified", "migrated_verified"):
        return bool(course.source_url and "google.com/search" not in course.source_url and has_rich_text)
    if official_domain and _is_direct_syllabus_url(course.source_url, official_domain):
        return len(outcomes) >= 220
    return False


def _needs_verification_pass(course: HostCourse, official_domain: str = "") -> bool:
    """True if course has neither been verified yet nor already checked and confirmed summary-only."""
    if (course.syllabus_source or "") == "checked_summary_only":
        return False
    return not _is_course_syllabus_verified(course, official_domain)


def _is_url_grounded_in_citations(url: str, citations_or_urls: Any) -> bool:
    """Case- and trailing-slash-insensitive check whether a URL matches a grounded Web Search citation."""
    clean_target = clean_discovered_url(url).strip().rstrip("/").lower()
    if not clean_target:
        return False
    p_target = urlparse(clean_target)
    t_host = p_target.netloc[4:] if p_target.netloc.startswith("www.") else p_target.netloc
    t_path_q = f"{p_target.path.rstrip('/')}{'?' + p_target.query if p_target.query else ''}"

    for item in citations_or_urls:
        raw_cu = item[0] if isinstance(item, tuple) else item
        cu = clean_discovered_url(str(raw_cu or "")).strip().rstrip("/").lower()
        if not cu:
            continue
        if cu == clean_target:
            return True
        p_cu = urlparse(cu)
        c_host = p_cu.netloc[4:] if p_cu.netloc.startswith("www.") else p_cu.netloc
        c_path_q = f"{p_cu.path.rstrip('/')}{'?' + p_cu.query if p_cu.query else ''}"
        if t_host == c_host and t_path_q == c_path_q:
            return True
    return False


def _is_hard_dead_url_reason(reason: str) -> bool:
    """Distinguish dead/404/broken URLs from WAF TLS blocks (403/timeout) on grounded search links."""
    if not reason:
        return True
    if reason in ("invalid_scheme", "empty_body", "soft_404", "HTTP_404", "HTTP_410", "ConnectError"):
        return True
    if reason.startswith("HTTP_5"):
        return True
    return False


def _check_single_url_has_content(url: str, timeout: float = 8.0) -> tuple[bool, str]:
    """Verify an HTTP(S) URL is reachable (<400) and not an empty or soft-404 page."""
    if not url or not url.startswith("http"):
        return False, "invalid_scheme"
    cfg = get_default_settings()
    headers = {
        "User-Agent": cfg.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, verify=False) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code >= 400:
                return False, f"HTTP_{resp.status_code}"
            body = (resp.text or "").strip()
            if not body:
                return False, "empty_body"
            low = body[:4000].lower()
            if any(marker in low for marker in _SOFT_404_MARKERS):
                return False, "soft_404"
            return True, f"HTTP_{resp.status_code}"
    except Exception as exc:
        return False, type(exc).__name__


def _verify_urls_in_parallel(urls: List[str], max_workers: int = 8) -> dict[str, tuple[bool, str]]:
    """Verify a batch of unique URLs concurrently to filter out hallucinated or dead links."""
    unique_urls = [u for u in dict.fromkeys(u.strip() for u in urls if u and u.strip().startswith("http"))]
    if not unique_urls:
        return {}
    results: dict[str, tuple[bool, str]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_urls))) as pool:
        futures = {pool.submit(_check_single_url_has_content, u): u for u in unique_urls}
        for fut, u in futures.items():
            try:
                results[u] = fut.result()
            except Exception as exc:
                results[u] = (False, type(exc).__name__)
    return results


def _detect_sequential_hallucinated_codes(items: List[DiscoveredHostCourseItem]) -> set[str]:
    """Detect synthetic +1 sequential long numeric course codes generated by LLMs from memory."""
    numeric_codes: list[tuple[int, int]] = []
    for idx, item in enumerate(items):
        raw_c = (item.course_code or "").strip()
        if raw_c.isdigit() and len(raw_c) >= 5:
            numeric_codes.append((int(raw_c), idx))
            continue
        m = re.match(r"^(\d{5,})\s*[-–:]\s+.+$", (item.course_name or "").strip())
        if m:
            numeric_codes.append((int(m.group(1)), idx))

    if len(numeric_codes) < 4:
        return set()

    flagged_indices: set[int] = set()
    sorted_pairs = sorted(numeric_codes, key=lambda x: x[0])
    run: list[int] = [sorted_pairs[0][1]]
    prev_val = sorted_pairs[0][0]

    for val, item_idx in sorted_pairs[1:]:
        if val == prev_val + 1 or val == prev_val:
            run.append(item_idx)
        else:
            if len(run) >= 4:
                flagged_indices.update(run)
            run = [item_idx]
        prev_val = val

    if len(run) >= 4:
        flagged_indices.update(run)

    return {items[i].course_name.strip().lower() for i in flagged_indices}


_GENERIC_CODE_PREFIX_RE = re.compile(
    r"^(?:\d{4,}|[A-Z]{2,10}[-/][A-Z0-9]{1,6}(?:/[A-Z0-9]{1,4})?|[A-Z]{1,5}\d{2,6}[A-Z]?)\s*[-–:]\s+(.+)$"
)


def _clean_course_code(code: Optional[str]) -> Optional[str]:
    clean = (code or "").strip()
    if not clean or clean.lower() in {"null", "none", "n/a", "na", "-", "—"}:
        return None
    return clean


def _strip_code_prefix(title: str, code: Optional[str]) -> str:
    cleaned = " ".join((title or "").strip().split())
    eff_code = _clean_course_code(code)
    if eff_code and cleaned.lower().startswith(eff_code.lower()):
        cleaned = cleaned[len(eff_code) :].lstrip(" -–:").strip() or cleaned
    m = _GENERIC_CODE_PREFIX_RE.match(cleaned)
    if m and len(m.group(1).strip()) >= 3:
        return m.group(1).strip()
    return cleaned


def _format_course_full_name(title: str, code: Optional[str]) -> str:
    clean_title = " ".join((title or "").strip().split())
    clean_code = _clean_course_code(code) or ""
    if clean_code and not clean_title.lower().startswith(clean_code.lower()):
        return f"{clean_code} - {clean_title}"
    return clean_title


def _tokenize_title_for_match(text: str) -> set[str]:
    noise = {
        "the", "and", "for", "with", "from", "into", "course", "unit", "module", "syllabus",
        "fiche", "ficha", "unidade", "curricular", "universidade", "university", "coimbra",
        "courses", "ects", "cfu", "ram", "type", "common", "core",
    }
    words = re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", (text or "").lower())
    return {w for w in words if w not in noise and not w.isdigit()}


def _match_citation_url_for_course(
    course_name: str,
    course_code: Optional[str],
    citations: list[tuple[str, str]],
    official_domain: str,
) -> Optional[str]:
    """Find a grounded search citation URL specifically matching a course title or code."""
    clean_dom = _normalize_domain(official_domain)
    stripped_title = _strip_code_prefix(course_name, course_code).lower()
    course_tokens = _tokenize_title_for_match(stripped_title)

    best_url: Optional[str] = None
    best_score = 0

    for raw_u, raw_title in citations:
        u = clean_discovered_url(raw_u)
        if not _is_direct_syllabus_url(u, clean_dom):
            continue
        parsed_u = urlparse(u)
        if any(b in parsed_u.netloc.lower() for b in BLOCKED_DOMAINS):
            continue

        title_low = (raw_title or "").lower()
        url_low = u.lower()

        score = 0
        if course_code and len(course_code.strip()) >= 3 and (
            course_code.strip().lower() in title_low or course_code.strip().lower() in url_low
        ):
            score += 6

        if stripped_title and len(stripped_title) >= 5 and stripped_title in title_low:
            score += 8

        cit_tokens = _tokenize_title_for_match(f"{raw_title} {parsed_u.path.replace('/', ' ').replace('-', ' ')}")
        overlap = len(course_tokens & cit_tokens)
        if course_tokens and overlap >= max(2, len(course_tokens) - 1):
            score += overlap * 2

        if any(seg in url_low for seg in ("/unit/", "/course-unit/", "/disciplinas/", "/predmet/", "/insegnament", "ficha_uc", "izlence")):
            score += 2

        if score > best_score and score >= 5:
            best_score = score
            best_url = u

    return best_url


def filter_and_validate_catalog_items(
    items: List[DiscoveredHostCourseItem],
    official_domain: str,
    university_name: str,
    restrict_to_domain: bool = True,
) -> List[HostCourse]:
    """Convert raw discovered items into validated HostCourses, scrubbing synthetic codes and external domains."""
    validated: List[HostCourse] = []

    clean_domain = _normalize_domain(official_domain)
    suspected_fake_names = _detect_sequential_hallucinated_codes(items)

    for item in items:
        raw_title = item.course_name.strip()
        if is_degree_programme_title(raw_title):
            logger.info("Rejected entire degree/Ph.D. programme entry from course catalog: '%s'", raw_title)
            continue
        is_suspected_fake_code = raw_title.lower() in suspected_fake_names
        eff_code = None if is_suspected_fake_code else _clean_course_code(item.course_code)
        if is_suspected_fake_code:
            if item.course_code:
                raw_title = _strip_code_prefix(raw_title, item.course_code)
            raw_title = re.sub(r"^\d{5,}\s*[-–:]\s*", "", raw_title).strip() or raw_title

        full_name = _format_course_full_name(raw_title, eff_code)
        key = full_name.lower()
        if not key:
            continue

        raw_url = clean_discovered_url((item.source_url or "").strip())
        if raw_url:
            parsed = urlparse(raw_url)
            host = parsed.netloc.lower()
            if any(b in host for b in BLOCKED_DOMAINS):
                logger.info("Rejected blocked domain URL in catalog discovery: %s", raw_url)
                continue
            if restrict_to_domain and clean_domain and not is_url_on_domain(raw_url, clean_domain):
                logger.info(
                    "Rejected off-domain URL '%s' (expected domain '%s') for course '%s'",
                    raw_url,
                    clean_domain,
                    full_name,
                )
                continue
            final_url = raw_url if _is_direct_syllabus_url(raw_url, clean_domain) else ""
        else:
            final_url = ""

        outcomes = (item.learning_outcomes or "").strip()
        if is_suspected_fake_code:
            syl_source = "unverified_summary"
        elif final_url and len(outcomes) >= 220:
            syl_source = "web_search_verified"
        else:
            syl_source = "catalog_summary"

        bare_norm = _strip_code_prefix(raw_title, eff_code).lower()
        new_course = HostCourse(
            course_name=full_name,
            course_code=eff_code,
            ects=item.ects,
            learning_outcomes=outcomes,
            source_url=final_url,
            university=university_name,
            status="success",
            status_message=f"Catalog candidate on {clean_domain or university_name}",
            syllabus_source=syl_source,
        )
        # Collapse duplicate bare titles (e.g. multiple year UUIDs for the exact same subject)
        existing_idx = next(
            (i for i, v in enumerate(validated) if _strip_code_prefix(v.course_name, v.course_code).lower() == bare_norm),
            None,
        )
        if existing_idx is not None:
            prev = validated[existing_idx]
            prev_has_direct = _is_direct_syllabus_url(prev.source_url, clean_domain)
            new_has_direct = _is_direct_syllabus_url(final_url, clean_domain)
            if (new_has_direct and not prev_has_direct) or (len(outcomes) > len(prev.learning_outcomes) + 80):
                validated[existing_idx] = new_course
            continue

        validated.append(new_course)

    return validated


# Broad academic CS/Engineering stem mapping for cross-lingual pre-ranking before embeddings exist
_CROSS_LINGUAL_CLUSTERS: list[set[str]] = [
    {"deep", "neural", "neuronal", "rete", "reti", "redes", "profunda", "apprendimento", "aprendizagem", "machine", "learning", "automática", "automatica", "statist"},
    {"natural", "language", "linguaggio", "linguagem", "lingua", "nlp", "text", "texto", "speech", "computational", "linguistics", "llm", "transformer"},
    {"artificial", "intelligence", "intelligenza", "inteligencia", "inteligência", "agent", "reasoning", "search", "logic", "fuzzy", "difuso", "knowledge"},
    {"vision", "visione", "visao", "visão", "image", "immagini", "imagem", "graphics", "grafica", "gráfica", "perception"},
    {"data", "dati", "dados", "mining", "analytics", "science", "ciencia", "ciência", "big", "database", "basi", "bases", "sql"},
    {"distributed", "distribuiti", "distribuídos", "distribuidos", "cloud", "nuvem", "parallel", "parallelo", "concurrent", "concorrencia"},
    {"operating", "sistemi", "sistemas", "operativos", "kernel", "os", "architecture", "architettura", "arquitetura", "embedded"},
    {"network", "networks", "reti", "redes", "security", "sicurezza", "segurança", "cybersecurity", "cibersegurança", "crypto"},
    {"software", "ingegneria", "engenharia", "design", "architecture", "testing", "requirements", "agile", "web", "mobile", "móvel"},
    {"algorithm", "algorithms", "algoritmi", "algoritmos", "structures", "estruturas", "complexity", "complessità", "optimization", "graph"},
]


def _score_candidate_for_home_course(
    host_course: HostCourse,
    hc: HomeCourse,
    *,
    tolerance: int = 1,
    max_combo_size: int = 2,
) -> tuple[float, float]:
    """Return (total_relevance_score, topical_overlap_score) between a Host candidate and one Home course."""
    host_text = f"{host_course.course_name} {host_course.learning_outcomes}".lower()
    host_tokens = _tokenize_title_for_match(host_text)
    home_text = f"{hc.course_name} {hc.learning_outcomes}".lower()
    home_tokens = _tokenize_title_for_match(home_text)

    direct_overlap = len(home_tokens & host_tokens)
    cluster_hits = 0
    for cluster in _CROSS_LINGUAL_CLUSTERS:
        in_home = any(any(stem in t for t in home_tokens) for stem in cluster)
        in_host = any(any(stem in t for t in host_tokens) for stem in cluster)
        if in_home and in_host:
            cluster_hits += 1

    topical = direct_overlap * 3.0 + cluster_hits * 4.5
    single_tol = min(tolerance, 3)
    bonus = 2.0 if abs(host_course.ects - hc.ects) <= single_tol else 0.0
    return topical + bonus, topical


def _score_candidate_relevance(
    host_course: HostCourse,
    home_courses: Optional[List[HomeCourse]],
    discovery_index: int,
    tolerance: int = 1,
    max_combo_size: int = 2,
) -> float:
    """Rank unverified candidates by topical relevance to Home courses and ECTS feasibility."""
    score = max(0.0, 2.0 - discovery_index * 0.05)

    # Prefer courses that already look close to an actual webpage URL over totally missing links
    if host_course.source_url and "google.com/search" not in host_course.source_url:
        score += 1.5

    if not home_courses:
        return score

    single_tol = min(tolerance, 3)
    combo_tol = min(tolerance, 6)
    max_home_ects = max((h.ects for h in home_courses), default=6)
    if max_combo_size == 1:
        ects_ok = any(abs(host_course.ects - h.ects) <= single_tol for h in home_courses)
    else:
        ects_ok = host_course.ects <= max_home_ects + combo_tol
    if ects_ok:
        score += 3.0
    elif host_course.ects >= 18:
        # Thesis/internship blocks cannot match typical 3-12 ECTS courses
        score -= 8.0

    best_topic_score = max(
        _score_candidate_for_home_course(
            host_course, hc, tolerance=tolerance, max_combo_size=max_combo_size
        )[0]
        for hc in home_courses
    )
    return score + best_topic_score


def _select_candidates_for_enrichment(
    courses: List[HostCourse],
    official_domain: str,
    home_courses: Optional[List[HomeCourse]] = None,
    max_candidates: int = 12,
    tolerance: int = 1,
    max_combo_size: int = 2,
    min_relevance_score: float = 0.0,
) -> List[HostCourse]:
    """Identify courses lacking a verified official webpage/syllabus, balanced across Home courses."""
    needs_work = [c for c in courses if _needs_verification_pass(c, official_domain)]
    if not needs_work:
        return []

    global_scored = [
        (
            _score_candidate_relevance(c, home_courses, idx, tolerance=tolerance, max_combo_size=max_combo_size),
            c,
        )
        for idx, c in enumerate(needs_work)
    ]
    if min_relevance_score > 0.0:
        global_scored = [pair for pair in global_scored if pair[0] >= min_relevance_score]
    if not global_scored:
        return []

    eligible_ids = {id(c) for _, c in global_scored}
    eligible_courses = [c for _, c in sorted(global_scored, key=lambda pair: pair[0], reverse=True)]

    if not home_courses:
        return eligible_courses[:max_candidates]

    # Reserve candidates per Home course via round-robin so crowded AI/ML clusters cannot starve NLP/Graphics
    selected: List[HostCourse] = []
    selected_ids: set[int] = set()
    per_home_ranked: list[list[HostCourse]] = []
    for hc in home_courses:
        ranked_for_hc: list[tuple[float, HostCourse]] = []
        for idx, c in enumerate(needs_work):
            if id(c) not in eligible_ids:
                continue
            pair_score, topical = _score_candidate_for_home_course(
                c, hc, tolerance=tolerance, max_combo_size=max_combo_size
            )
            url_bonus = 1.5 if (c.source_url and "google.com/search" not in c.source_url) else 0.0
            if topical > 0:
                ranked_for_hc.append((pair_score + url_bonus - idx * 0.02, c))
        ranked_for_hc.sort(key=lambda item: item[0], reverse=True)
        per_home_ranked.append([c for _, c in ranked_for_hc])

    for round_idx in range(2):
        for hc_list in per_home_ranked:
            for c in hc_list:
                if id(c) not in selected_ids:
                    selected.append(c)
                    selected_ids.add(id(c))
                    break
            if len(selected) >= max_candidates:
                return selected[:max_candidates]

    for c in eligible_courses:
        if id(c) not in selected_ids:
            selected.append(c)
            selected_ids.add(id(c))
        if len(selected) >= max_candidates:
            break
    return selected[:max_candidates]


def _harvest_via_ai_web_search(
    university_name: str,
    official_domain: str,
    study_field: str,
    openai_client: OpenAI,
    settings: PipelineSettings,
    home_courses: Optional[List[HomeCourse]] = None,
) -> GroundedCatalogDiscovery:
    """Use native AI Web Search to discover genuine courses and real URLs on official domain."""
    domain_rule = (
        f"1. ONLY inspect and cite pages hosted on the official university domain '{official_domain}' "
        "(or its official academic subdomains such as apps.*, sigarra.*, fenix.*, ebs.*, portal.*, didattica.*).\n"
        if official_domain
        else f"1. First identify the OFFICIAL academic root domain of '{university_name}' (e.g. up.pt, ulisboa.pt, uc.pt, istanbul.edu.tr), "
        "and ONLY inspect and cite pages hosted on that official university domain or its official academic subdomains.\n"
    )

    home_targets_block = ""
    if home_courses:
        lines = [
            f"- {hc.course_name} ({hc.ects} ECTS)"
            + (f": {hc.learning_outcomes[:160].strip()}" if hc.learning_outcomes and hc.learning_outcomes.strip() else "")
            for hc in home_courses[:8]
        ]
        home_targets_block = (
            "\nPRIORITY SEARCH TARGETS (Student's Home Courses to match):\n"
            + "\n".join(lines)
            + "\nSearch explicitly on the university domain across BOTH Bachelor and Master/2nd-cycle degree catalogues "
            "for individual course HTML webpages closely matching these subjects (in English AND local language; NEVER return .pdf regulation documents).\n"
        )

    pool_instruction = (
        "3. Return **2 to 5 DISTINCT authentic courses** closely matching EACH requested target subject visible in your Web Search results "
        if home_courses
        else "3. Return a diverse pool of **12 to 20 DISTINCT authentic courses** visible in your Web Search results "
    )

    system_prompt = (
        "You are an expert European Academic Registrar and Erasmus Curriculum Indexer.\n"
        "Use Web Search to discover REAL, CURRENT academic courses offered by the target university "
        "in the requested study field.\n\n"
        "STRICT ANTI-HALLUCINATION RULES:\n"
        f"{domain_rule}"
        "2. NEVER include commercial websites, blogs, Coursera/Udemy, or unrelated degree faculties. "
        "NEVER return entire Degree Programmes / Ph.D. tracks (e.g. \"Bachelor's Degree in...\", \"Master's Degree in...\", "
        "\"Ph.D. in...\", `/objectives`, `/organization`, `/presentation`, 120/180 ECTS overviews) — return ONLY individual courses/exams (~3-12 ECTS each)!\n"
        f"{pool_instruction}"
        "(EVERY entry MUST have a UNIQUE course title — NEVER repeat the same course title twice even under different codes or editions!). "
        "Search BOTH Bachelor and Master study plans/catalogues when relevant, and prefer the latest academic year (2025/2026 or 2026/2027). "
        "NEVER pad from general memory and NEVER invent sequential numeric course codes (like 02023400, 02023401, ...). "
        "Leave `course_code` null if not explicitly printed.\n"
        "4. CRITICAL URL RULE: ONLY put a URL in `source_url` or `portal_urls` if that EXACT URL appeared in your Web Search "
        "results or citations (for example a specific course-unit page link). Leave `source_url` empty (`\"\"`) if you did NOT see "
        "that course's specific page URL; NEVER put the bare homepage root (like `https://uc.pt`) as a course's `source_url`.\n"
        "5. Keep `learning_outcomes` VERY BRIEF (at most 1 short sentence <= 120 chars of observed topics, or `\"\"` if only title/URL "
        "was seen) — detailed syllabi will be verified separately in the next step.\n"
        "6. Output strictly valid JSON matching the schema."
    )

    domain_hint = (
        f"Expected Official Domain: {official_domain}\n"
        f"Search official pages on site:{official_domain} for the {study_field} curriculum and matching courses.\n"
        if official_domain
        else f"Discover the official domain of {university_name} and search its official pages for the {study_field} curriculum.\n"
    )

    user_prompt = (
        f"Target University: {university_name}\n"
        f"{domain_hint}"
        f"Target Department / Study Field: {study_field}\n"
        f"{home_targets_block}\n"
        "Return only authentic observed courses."
    )

    return parse_structured_output(
        client=openai_client,
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=GroundedCatalogDiscovery,
        temperature=0.0,
        max_tokens=16384,
        use_web_search=True,
        allowed_domains=[official_domain] if official_domain else None,
    )


def _harvest_via_web_search_and_scrape(
    university_name: str,
    official_domain: str,
    study_field: str,
    openai_client: OpenAI,
    tavily_api_key: Optional[str],
    settings: PipelineSettings,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> GroundedCatalogDiscovery:
    """Domain-restricted web search + HTML extraction fallback for Local LLMs / non-web-search backends."""
    from src.scraper import fetch_and_clean_webpage, search_web_urls

    queries = [
        f'site:{official_domain} "{study_field}" ("study plan" OR "course catalogue" OR curriculum OR syllabus) -filetype:pdf',
        f'site:{official_domain} ("Computer Science" OR "Informatics" OR "Informatica") (ECTS OR syllabus OR courses) -filetype:pdf',
    ]

    candidate_urls: List[str] = []
    seen: set[str] = set()
    for q in queries:
        if progress_callback:
            progress_callback(f"Searching catalog pages on {official_domain}...")
        urls = search_web_urls(q, tavily_api_key=tavily_api_key, max_results=4)
        for u in urls:
            if u not in seen and is_url_on_domain(u, official_domain) and not u.lower().endswith(".pdf"):
                seen.add(u)
                candidate_urls.append(u)

    extracted_pages: List[str] = []
    valid_portals: List[str] = []
    for url in candidate_urls[:4]:
        clean_text, status, title = fetch_and_clean_webpage(url, settings=settings)
        if not status and clean_text:
            valid_portals.append(url)
            extracted_pages.append(f"URL: {url}\nTITLE: {title}\nCONTENT:\n{clean_text[:8000]}")

    if not extracted_pages:
        return GroundedCatalogDiscovery(
            canonical_university_name=university_name,
            official_domain=official_domain,
            portal_urls=[],
            courses=[],
        )

    combined_text = "\n\n---\n\n".join(extracted_pages)[: settings.max_text_characters_for_llm]
    system_prompt = (
        "You are an Academic Catalog Extractor. Given real webpage text from a university's official domain, "
        "extract all academic courses belonging to the requested study field. "
        "ONLY extract courses explicitly present in the provided text. Do NOT invent sequential codes or URLs."
    )
    user_prompt = (
        f"University: {university_name} ({official_domain})\n"
        f"Study Field: {study_field}\n\n"
        f"Webpage Extracts:\n{combined_text}"
    )

    parsed = parse_structured_output(
        client=openai_client,
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=GroundedCatalogDiscovery,
        temperature=0.0,
    )
    if not parsed.portal_urls:
        parsed.portal_urls = valid_portals
    return parsed


def _scrape_direct_course_page(
    course: HostCourse,
    university_name: str,
    openai_client: OpenAI,
    settings: PipelineSettings,
) -> bool:
    """Fetch a course's direct webpage via HTTP and parse genuine syllabus text if readable without JS."""
    from src.scraper import extract_host_course_from_text, fetch_best_syllabus_webpage

    clean_text, fail_status, page_title, resolved_url = fetch_best_syllabus_webpage(
        course.source_url,
        settings=settings,
        course_name=course.course_name,
        course_code=course.course_code,
    )
    if fail_status or not clean_text or len(clean_text.strip()) < 150:
        return False

    extracted = extract_host_course_from_text(
        clean_text=clean_text,
        source_url=resolved_url,
        target_university=university_name,
        openai_client=openai_client,
        settings=settings,
        page_title=page_title,
        searched_course_name=course.course_name,
    )
    if extracted.status == "success" and len((extracted.learning_outcomes or "").strip()) >= 100:
        if extracted.course_name and len(extracted.course_name.strip()) > 3:
            course.course_name = _format_course_full_name(
                _strip_code_prefix(extracted.course_name, course.course_code),
                course.course_code,
            )
        course.learning_outcomes = extracted.learning_outcomes.strip()
        course.source_url = resolved_url
        if 1 <= extracted.ects <= 30:
            course.ects = extracted.ects
        course.syllabus_source = "scraped_live"
        course.status_message = f"Live scraped official syllabus from {urlparse(resolved_url).netloc}"
        return True
    if extracted.status == "irrelevant":
        # Discovered URL pointed to the wrong course or a non-syllabus directory
        course.source_url = ""
    return False


def _uses_native_web_search(client: Optional[OpenAI], settings: PipelineSettings) -> bool:
    if client is None:
        return False
    base_url = str(getattr(client, "base_url", ""))
    if settings.provider == "gemini" or "generativelanguage.googleapis.com" in base_url:
        return True
    if settings.provider == "openai" and "localhost" not in base_url and "127.0.0.1" not in base_url:
        return True
    return False


def enrich_host_courses_with_verified_syllabi(
    courses: List[HostCourse],
    university_name: str,
    official_domain: str,
    openai_client: Optional[OpenAI],
    settings: Optional[PipelineSettings] = None,
    tavily_api_key: Optional[str] = None,
    home_courses: Optional[List[HomeCourse]] = None,
    max_candidates: int = 12,
    tolerance: int = 1,
    max_combo_size: int = 2,
    min_relevance_score: float = 0.0,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[List[HostCourse], List[str]]:
    """Read real official syllabus pages & resolve direct unit URLs for top candidate Host courses.

    Returns (updated_courses, discovered_direct_urls).
    """
    cfg = settings or get_default_settings()
    clean_dom = _normalize_domain(official_domain)
    discovered_direct_urls: List[str] = []

    if not courses or openai_client is None:
        return courses, discovered_direct_urls

    targets = _select_candidates_for_enrichment(
        courses=courses,
        official_domain=clean_dom,
        home_courses=home_courses,
        max_candidates=max_candidates,
        tolerance=tolerance,
        max_combo_size=max_combo_size,
        min_relevance_score=min_relevance_score,
    )
    if not targets:
        return courses, discovered_direct_urls

    # Step 3a: Free live HTTP scrape for candidates that already have direct non-homepage URLs
    remaining_for_search: List[HostCourse] = []
    direct_scrape_targets = [c for c in targets if _is_direct_syllabus_url(c.source_url, clean_dom)]
    if direct_scrape_targets:
        if progress_callback:
            progress_callback(f"Fetching {len(direct_scrape_targets)} candidate syllabus pages directly...")
        with ThreadPoolExecutor(max_workers=min(4, len(direct_scrape_targets))) as pool:
            futs = {
                pool.submit(_scrape_direct_course_page, c, university_name, openai_client, cfg): c
                for c in direct_scrape_targets
            }
            for fut, c in futs.items():
                try:
                    ok = fut.result()
                    if ok:
                        discovered_direct_urls.append(c.source_url)
                        continue
                except Exception as exc:
                    logger.debug("Direct scrape failed for '%s': %s", c.course_name, exc)
                remaining_for_search.append(c)

    for c in targets:
        if c not in direct_scrape_targets:
            remaining_for_search.append(c)

    if not remaining_for_search:
        return courses, discovered_direct_urls

    use_web_search = _uses_native_web_search(openai_client, cfg)
    if not use_web_search:
        # Local LLM fallback: domain-restricted search + direct HTML extraction
        from src.scraper import scrape_syllabi_for_course

        for c in remaining_for_search[:4]:
            try:
                res = scrape_syllabi_for_course(
                    course_name=_strip_code_prefix(c.course_name, c.course_code),
                    target_university=university_name,
                    target_domain=clean_dom,
                    openai_client=openai_client,
                    tavily_api_key=tavily_api_key,
                    settings=cfg,
                )
                valid = next((s for s in res if s.status == "success" and len(s.learning_outcomes.strip()) >= 80), None)
                if valid:
                    c.course_name = valid.course_name
                    c.ects = valid.ects
                    c.learning_outcomes = valid.learning_outcomes.strip()
                    c.source_url = valid.source_url
                    c.syllabus_source = "scraped_live"
                    c.status_message = f"Live scraped syllabus from {clean_dom}"
                    discovered_direct_urls.append(valid.source_url)
            except Exception as exc:
                logger.debug("Local syllabus verification skipped for '%s': %s", c.course_name, exc)
        return courses, discovered_direct_urls

    # Step 3b: Parallel 1-course-per-call AI Web Search + live HTML cross-verification (no batch URL recycling)
    from src.scraper import extract_host_course_from_text, fetch_best_syllabus_webpage, is_course_title_compatible

    sys_prompt = (
        "You are an Academic Syllabus Verifier. For the SINGLE target course at the university below, "
        f"use Web Search restricted to `site:{clean_dom}` (and its academic portals like apps.*, syllabus.*, web.*, sigarra.*, fenix.*, portal.*, didattica.*) "
        "to locate and open that specific course's official unit/syllabus webpage.\n\n"
        "STRICT VERIFICATION RULES:\n"
        "1. Verify THAT SPECIFIC COURSE ONLY (do NOT substitute an unrelated course from Economics or another department).\n"
        "2. Set `found_real_page: true` ONLY if you found and read a genuine official webpage for this specific course.\n"
        "3. Copy the EXACT direct unit/syllabus page URL from your search results into `verified_syllabus_url` (never guess IDs; never reuse an unrelated course's URL).\n"
        "4. Extract the exact `official_course_name`, printed `course_code` (or null), and exact integer `ects`.\n"
        "5. Write comprehensive `learning_outcomes` in Standard Academic English (250-650 chars) ONLY from what is stated on that course page. "
        "If no genuine syllabus page exists for this course, set `found_real_page: false` and leave `verified_syllabus_url` & `learning_outcomes` empty."
    )

    def _verify_single_course(c: HostCourse) -> Optional[str]:
        bare_name = _strip_code_prefix(c.course_name, c.course_code)
        excluded_urls: list[str] = []

        for attempt in range(2):
            excl_note = (
                f"\nIMPORTANT: Exclude these wrong/incomplete/degree-overview URLs found earlier (also avoid empty 'in corso di aggiornamento' "
                f"2026-2027 drafts; prefer published /archive/2025 or /archive/2024 or individual course-unit pages): {', '.join(excluded_urls)}"
                if excluded_urls
                else ""
            )
            hint_note = (
                f"\nCandidate hint URL: {c.source_url}"
                if attempt == 0 and _is_direct_syllabus_url(c.source_url, clean_dom) and c.source_url not in excluded_urls
                else ""
            )
            usr_prompt = (
                f"University: {university_name} (domain: {clean_dom})\n"
                f"Target Course: {bare_name} ({c.ects} ECTS)"
                f"{hint_note}{excl_note}\n"
                "Find the authentic official syllabus webpage for this specific course."
            )

            res = parse_structured_output(
                client=openai_client,
                model=cfg.chat_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ],
                response_format=_BatchHostSyllabusVerification,
                temperature=0.0,
                max_tokens=4096,
                use_web_search=True,
                allowed_domains=[clean_dom] if clean_dom else None,
            )
            if not isinstance(res, _BatchHostSyllabusVerification) or not getattr(res, "courses", None):
                return None

            citations = list(getattr(res, "_web_search_citations", []) or [])
            item = res.courses[0]
            if len(res.courses) > 1:
                bare_low = bare_name.lower()
                item = next(
                    (it for it in res.courses if bare_low in it.input_course_name.lower() or it.input_course_name.lower() in c.course_name.lower()),
                    res.courses[0],
                )

            excluded_set = set(excluded_urls)
            avail_citations = [pair for pair in citations if clean_discovered_url(pair[0]) not in excluded_set]

            verified_url = clean_discovered_url(item.verified_syllabus_url)
            if verified_url in excluded_set or not _is_direct_syllabus_url(verified_url, clean_dom):
                verified_url = _match_citation_url_for_course(
                    course_name=item.official_course_name or c.course_name,
                    course_code=item.course_code or c.course_code,
                    citations=avail_citations,
                    official_domain=clean_dom,
                ) or ""
            if verified_url in excluded_set:
                verified_url = ""

            url_grounded_in_citations = _is_url_grounded_in_citations(verified_url, citations)

            # Reject .pdf binary documents early and retry for an individual HTML course webpage
            if verified_url and urlparse(verified_url).path.lower().endswith(".pdf"):
                logger.info("Skipping PDF document URL '%s' when verifying '%s'", verified_url, bare_name)
                excluded_urls.append(verified_url)
                continue

            # Live HTML verification when page is server-rendered HTML (prevents deceptive URLs like Economics id=16349!)
            if verified_url:
                clean_html, fail_status, page_title, resolved_url = fetch_best_syllabus_webpage(
                    verified_url,
                    settings=cfg,
                    course_name=bare_name,
                    course_code=item.course_code or c.course_code,
                )
                if not fail_status and clean_html and len(clean_html.strip()) >= 150:
                    extracted = extract_host_course_from_text(
                        clean_text=clean_html,
                        source_url=resolved_url,
                        target_university=university_name,
                        openai_client=openai_client,
                        settings=cfg,
                        page_title=page_title,
                        searched_course_name=bare_name,
                    )
                    if extracted.status == "success" and len((extracted.learning_outcomes or "").strip()) >= 100:
                        eff_code = _clean_course_code(item.course_code) or _clean_course_code(c.course_code)
                        if extracted.course_name and len(extracted.course_name.strip()) > 3:
                            c.course_name = _format_course_full_name(_strip_code_prefix(extracted.course_name, eff_code), eff_code)
                        c.course_code = eff_code
                        if 1 <= extracted.ects <= 30:
                            c.ects = extracted.ects
                        c.learning_outcomes = extracted.learning_outcomes.strip()
                        c.source_url = resolved_url
                        c.syllabus_source = "scraped_live"
                        c.status = "success"
                        c.status_message = f"Live scraped & verified from {urlparse(resolved_url).netloc}"
                        return resolved_url
                    elif extracted.status == "irrelevant":
                        logger.warning(
                            "Rejected mismatched webpage '%s' (%s) when verifying '%s'",
                            resolved_url,
                            extracted.status_message or page_title,
                            bare_name,
                        )
                        excluded_urls.append(verified_url)
                        if resolved_url != verified_url:
                            excluded_urls.append(resolved_url)
                        continue
                else:
                    # JS-SPA (empty_content) or WAF 403: verify URL liveness + annotation title check
                    check_ok, check_reason = _verify_urls_in_parallel([verified_url]).get(verified_url, (False, "unknown"))
                    is_waf_or_timeout = not _is_hard_dead_url_reason(check_reason)
                    has_web_search_evidence = url_grounded_in_citations or (
                        item.found_real_page and len((item.learning_outcomes or "").strip()) >= 80 and _is_direct_syllabus_url(verified_url, clean_dom)
                    )
                    if not check_ok and (not is_waf_or_timeout or not has_web_search_evidence):
                        logger.info("Discarded unreachable verified URL %s (%s) for '%s'", verified_url, check_reason, c.course_name)
                        verified_url = ""
                    else:
                        cit_title = next((t for u, t in citations if _is_url_grounded_in_citations(verified_url, [(u, t)]) and t), "")
                        if cit_title and not is_course_title_compatible(cit_title, bare_name, english_title=item.official_course_name):
                            logger.warning("Rejected mismatched citation title '%s' for '%s'", cit_title, bare_name)
                            excluded_urls.append(verified_url)
                            continue

            if item.found_real_page and verified_url and _is_direct_syllabus_url(verified_url, clean_dom):
                eff_code = _clean_course_code(item.course_code) or _clean_course_code(c.course_code)
                if item.official_course_name and len(item.official_course_name.strip()) > 3:
                    c.course_name = _format_course_full_name(_strip_code_prefix(item.official_course_name, eff_code), eff_code)
                c.course_code = eff_code
                if item.ects and 1 <= item.ects <= 30:
                    c.ects = item.ects
                if item.learning_outcomes and len(item.learning_outcomes.strip()) >= 80:
                    c.learning_outcomes = item.learning_outcomes.strip()
                c.source_url = verified_url
                c.syllabus_source = "web_search_verified"
                c.status = "success"
                c.status_message = f"Verified live official syllabus on {clean_dom}"
                return verified_url
            break

        if c.syllabus_source == "unverified_summary":
            c.status = "not_found"
            c.status_message = f"No real syllabus page found on {clean_dom}."
        else:
            c.syllabus_source = "checked_summary_only"
            c.status_message = f"Checked on {clean_dom}; individual syllabus page not confirmed."
        return None

    verify_cap = max(12, min(24, max_candidates))
    verify_targets = remaining_for_search[:verify_cap]
    if progress_callback:
        progress_callback(f"Verifying {len(verify_targets)} individual course pages & syllabi on {clean_dom}...")

    with ThreadPoolExecutor(max_workers=min(4, len(verify_targets))) as pool:
        futures = {pool.submit(_verify_single_course, c): c for c in verify_targets}
        for fut, c in futures.items():
            try:
                v_url = fut.result()
                if v_url:
                    discovered_direct_urls.append(v_url)
            except Exception as exc:
                logger.warning("Single-course verification failed for '%s': %s", c.course_name, exc)

    # Anti-URL-recycling & duplicate-title collapse guard:
    # 1) Never stamp the exact same individual unit URL onto multiple distinct courses
    url_claims: dict[str, list[HostCourse]] = {}
    for c in courses:
        if c.source_url and _is_direct_syllabus_url(c.source_url, clean_dom):
            base_u = c.source_url.split("#", 1)[0]
            url_claims.setdefault(base_u, []).append(c)
    for base_u, claimants in url_claims.items():
        if len(claimants) > 1:
            claimants.sort(key=lambda x: (x.syllabus_source == "scraped_live", len(x.learning_outcomes)), reverse=True)
            winner_bare = _strip_code_prefix(claimants[0].course_name, claimants[0].course_code).lower()
            for dup in claimants[1:]:
                dup_bare = _strip_code_prefix(dup.course_name, dup.course_code).lower()
                logger.info("Stripping recycled URL '%s' from '%s'", dup.source_url, dup.course_name)
                dup.source_url = ""
                dup.learning_outcomes = "" if dup_bare != winner_bare else dup.learning_outcomes
                dup.status = "not_found"
                dup.syllabus_source = "unverified_summary"
                dup.status_message = "Duplicate/recycled syllabus URL excluded."

    # 2) Collapse any remaining duplicates sharing the exact same bare normalized title (keep highest quality)
    by_bare: dict[str, HostCourse] = {}
    for c in courses:
        if c.status != "success":
            continue
        bare_k = _strip_code_prefix(c.course_name, c.course_code).lower()
        prev = by_bare.get(bare_k)
        if prev is None:
            by_bare[bare_k] = c
        else:
            prev_score = (prev.syllabus_source == "scraped_live", _is_direct_syllabus_url(prev.source_url, clean_dom), len(prev.learning_outcomes))
            cur_score = (c.syllabus_source == "scraped_live", _is_direct_syllabus_url(c.source_url, clean_dom), len(c.learning_outcomes))
            if cur_score > prev_score:
                prev.status = "not_found"
                prev.status_message = f"Duplicate entry merged into '{c.course_name}'."
                by_bare[bare_k] = c
            else:
                c.status = "not_found"
                c.status_message = f"Duplicate entry merged into '{prev.course_name}'."

    return courses, list(dict.fromkeys(discovered_direct_urls))


def verify_matched_host_courses(
    matched_host_courses: List[HostCourse],
    university_name: str,
    official_domain: str,
    openai_client: Optional[OpenAI],
    settings: Optional[PipelineSettings] = None,
    tavily_api_key: Optional[str] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> bool:
    """Safety net ensuring final top-matched Host courses have real webpages & direct links.

    Returns True if any matched host course syllabus/URL was updated.
    """
    if not matched_host_courses or not openai_client:
        return False

    clean_dom = _normalize_domain(official_domain)
    unverified = [c for c in matched_host_courses if not _is_course_syllabus_verified(c, clean_dom)]
    if not unverified:
        return False

    before_snapshot = {id(c): (c.learning_outcomes, c.source_url, c.ects) for c in unverified}
    enrich_host_courses_with_verified_syllabi(
        courses=unverified,
        university_name=university_name,
        official_domain=clean_dom,
        openai_client=openai_client,
        settings=settings,
        tavily_api_key=tavily_api_key,
        max_candidates=len(unverified),
        progress_callback=progress_callback,
    )

    from src.scraper import canonicalize_host_course_url

    changed = False
    for c in unverified:
        if not c.source_url:
            c.source_url = canonicalize_host_course_url(
                course_code=c.course_code,
                domain=clean_dom,
                course_name=c.course_name,
                verify_live=False,
            )
        if before_snapshot[id(c)] != (c.learning_outcomes, c.source_url, c.ects):
            changed = True
    return changed


_SUMMARY_ONLY_SOURCES = {"catalog_summary", "checked_summary_only", "unverified_summary"}

_GENERIC_SUBJECT_TOKENS = {
    "learning", "language", "processing", "computer", "science", "engineering",
    "systems", "methods", "models", "core", "advanced", "fundamentals",
    "introduction", "laboratory", "laboratorio", "tecnologie", "sistemi",
    "fondamenti", "informatica", "theory", "teoria", "applied", "modelli", "metodi",
}


def _find_uncovered_home_courses(
    home_courses: List[HomeCourse],
    existing_courses: List[HostCourse],
) -> List[HomeCourse]:
    """Identify selected Home courses not yet genuinely covered by verified Host courses (cross-lingual aware)."""
    uncovered: List[HomeCourse] = []
    for hc in home_courses:
        hc_toks = _tokenize_title_for_match(_strip_code_prefix(hc.course_name, hc.course_code))
        hc_distinct = hc_toks - _GENERIC_SUBJECT_TOKENS
        covered = False
        for vc in existing_courses:
            if vc.status != "success":
                continue
            vc_title_toks = _tokenize_title_for_match(_strip_code_prefix(vc.course_name, vc.course_code))
            overlap = hc_toks & vc_title_toks
            distinct_overlap = hc_distinct & vc_title_toks
            required_hits = 2 if len(hc_toks) >= 2 else 1
            if len(overlap) >= required_hits or (len(hc_distinct) == 1 and len(distinct_overlap) == 1):
                covered = True
                break
            # Cross-lingual subject equivalence (e.g. Algoritmi <-> Algoritmos, NLP <-> Processamento de Linguagem)
            cross_cluster_hit = any(
                any(any(stem in t for t in hc_distinct) for stem in (cluster - _GENERIC_SUBJECT_TOKENS))
                and any(any(stem in t for t in (vc_title_toks - _GENERIC_SUBJECT_TOKENS)) for stem in (cluster - _GENERIC_SUBJECT_TOKENS))
                for cluster in _CROSS_LINGUAL_CLUSTERS
            )
            if cross_cluster_hit:
                covered = True
                break
        if not covered:
            uncovered.append(hc)
    return uncovered


def _discover_targeted_batches_for_home(
    targets: List[HomeCourse],
    university_name: str,
    official_domain: str,
    study_field: str,
    openai_client: OpenAI,
    settings: PipelineSettings,
) -> list[GroundedCatalogDiscovery]:
    """Run 1 focused Web Search discovery per requested Home course in parallel."""
    batches: list[GroundedCatalogDiscovery] = []
    if len(targets) <= 1:
        batches.append(
            _harvest_via_ai_web_search(
                university_name=university_name,
                official_domain=official_domain,
                study_field=study_field,
                openai_client=openai_client,
                settings=settings,
                home_courses=targets,
            )
        )
        return batches

    last_exc: Optional[Exception] = None
    with ThreadPoolExecutor(max_workers=min(4, len(targets))) as exp_pool:
        exp_futs = [
            exp_pool.submit(
                _harvest_via_ai_web_search,
                university_name=university_name,
                official_domain=official_domain,
                study_field=study_field,
                openai_client=openai_client,
                settings=settings,
                home_courses=[hc],
            )
            for hc in targets
        ]
        for fut in exp_futs:
            try:
                batches.append(fut.result())
            except Exception as sub_exc:
                last_exc = sub_exc
                logger.warning("Per-course targeted discovery failed: %s", sub_exc)

    if not batches:
        # Fallback to single combined discovery call if parallel targeted threads failed
        try:
            batches.append(
                _harvest_via_ai_web_search(
                    university_name=university_name,
                    official_domain=official_domain,
                    study_field=study_field,
                    openai_client=openai_client,
                    settings=settings,
                    home_courses=targets,
                )
            )
        except Exception as combined_exc:
            if last_exc is not None:
                raise last_exc
            raise combined_exc
    return batches


def harvest_university_catalog(
    university_name: str,
    study_field: str = "Computer Science / Informatics",
    target_domain: Optional[str] = None,
    openai_client: Optional[OpenAI] = None,
    tavily_api_key: Optional[str] = None,
    settings: Optional[PipelineSettings] = None,
    force_refresh: bool = False,
    catalogs_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
    verify_urls: bool = True,
    home_courses: Optional[List[HomeCourse]] = None,
    enrich_syllabi: bool = False,
) -> UniversityCatalog:
    """Cache-aside catalog resolution for any university with real-page syllabus verification.

    1. Returns cached catalog from `data/catalogs/*.json` immediately if present & valid.
    2. Otherwise resolves official university domain via Registry/Discovery.
    3. Discovers authentic courses using native AI Web Search (guided by Home subjects when given)
       or domain-restricted HTML scraping.
    4. Scrubs synthetic sequential codes & spam domains, attaches grounded citations, validates
       direct URLs, and optionally runs Phase 3 real-page syllabus enrichment.
    """
    cfg = settings or get_default_settings()
    clean_name = university_name.strip()

    existing_cached = get_cached_catalog(clean_name, field=study_field, catalogs_dir=catalogs_dir)

    if not force_refresh and existing_cached and existing_cached.courses:
        from src.scraper import canonicalize_host_course_url

        clean_cached_list: List[HostCourse] = []
        cache_cleaned = False
        strip_summaries = existing_cached.source != "migrated_verified" and enrich_syllabi and verify_urls
        for c in existing_cached.courses:
            if is_degree_programme_title(c.course_name) or is_overview_or_degree_url(c.source_url):
                cache_cleaned = True
                continue
            if strip_summaries and (c.syllabus_source or "") in _SUMMARY_ONLY_SOURCES:
                cache_cleaned = True
                continue
            u_low = (c.source_url or "").lower()
            if u_low and "google.com/search" not in u_low and not _is_direct_syllabus_url(c.source_url, existing_cached.official_domain):
                c.source_url = canonicalize_host_course_url(
                    course_code=c.course_code,
                    domain=existing_cached.official_domain,
                    course_name=c.course_name,
                    verify_live=False,
                )
                cache_cleaned = True
            clean_cached_list.append(c)

        if cache_cleaned:
            existing_cached.courses = clean_cached_list
            if clean_cached_list:
                save_catalog(existing_cached, catalogs_dir=catalogs_dir)

        if existing_cached.courses:
            logger.info(
                "Catalog cache HIT for '%s' (%d courses loaded from disk).",
                existing_cached.university_name,
                len(existing_cached.courses),
            )
            if progress_callback:
                progress_callback(f"Loaded {len(existing_cached.courses)} verified courses from local catalog cache.")

            # Incremental targeted discovery: if user selected new Home courses not yet covered in cache,
            # discover & verify ONLY those new subjects and persist them into the cached catalog!
            if (
                enrich_syllabi
                and verify_urls
                and home_courses
                and openai_client is not None
                and existing_cached.source != "migrated_verified"
                and _uses_native_web_search(openai_client, cfg)
            ):
                missing_from_cache = _find_uncovered_home_courses(home_courses, existing_cached.courses)
                if missing_from_cache:
                    if progress_callback:
                        lbl = ", ".join(h.course_name for h in missing_from_cache)
                        progress_callback(f"Incrementally discovering new selected subjects for cache: {lbl}...")
                    new_batches = _discover_targeted_batches_for_home(
                        targets=missing_from_cache[:6],
                        university_name=existing_cached.university_name,
                        official_domain=existing_cached.official_domain,
                        study_field=study_field,
                        openai_client=openai_client,
                        settings=cfg,
                    )
                    existing_bare = {_strip_code_prefix(c.course_name, c.course_code).lower() for c in existing_cached.courses}
                    candidate_new: List[HostCourse] = []
                    new_cits: list[tuple[str, str]] = []
                    for nb in new_batches:
                        filtered = filter_and_validate_catalog_items(
                            items=nb.courses,
                            official_domain=existing_cached.official_domain,
                            university_name=existing_cached.university_name,
                            restrict_to_domain=cfg.restrict_to_official_domain,
                        )
                        for fc in filtered:
                            bk = _strip_code_prefix(fc.course_name, fc.course_code).lower()
                            if bk not in existing_bare:
                                candidate_new.append(fc)
                                existing_bare.add(bk)
                        new_cits.extend(list(getattr(nb, "_web_search_citations", []) or []))
                    if new_cits:
                        for c_new in candidate_new:
                            if not _is_direct_syllabus_url(c_new.source_url, existing_cached.official_domain):
                                cm = _match_citation_url_for_course(
                                    course_name=c_new.course_name,
                                    course_code=c_new.course_code,
                                    citations=new_cits,
                                    official_domain=existing_cached.official_domain,
                                )
                                if cm:
                                    c_new.source_url = cm
                    if candidate_new:
                        _, new_urls = enrich_host_courses_with_verified_syllabi(
                            courses=candidate_new,
                            university_name=existing_cached.university_name,
                            official_domain=existing_cached.official_domain,
                            openai_client=openai_client,
                            settings=cfg,
                            tavily_api_key=tavily_api_key,
                            home_courses=missing_from_cache,
                            max_candidates=max(12, len(candidate_new)),
                            tolerance=cfg.default_ects_tolerance,
                            max_combo_size=cfg.max_combination_size,
                            progress_callback=progress_callback,
                        )
                        verified_new = [
                            c_new for c_new in candidate_new
                            if c_new.status == "success"
                            and (c_new.syllabus_source or "") not in _SUMMARY_ONLY_SOURCES
                            and _is_direct_syllabus_url(c_new.source_url, existing_cached.official_domain)
                        ]
                        if verified_new:
                            for vn in verified_new:
                                if not vn.source_url:
                                    vn.source_url = canonicalize_host_course_url(
                                        course_code=vn.course_code,
                                        domain=existing_cached.official_domain,
                                        course_name=vn.course_name,
                                        verify_live=False,
                                    )
                            existing_cached.courses.extend(verified_new)
                            existing_cached.portal_urls = list(dict.fromkeys([*existing_cached.portal_urls, *new_urls]))[:12]
                            save_catalog(existing_cached, catalogs_dir=catalogs_dir)

            return existing_cached

    active_client = openai_client
    base_url_str = str(getattr(active_client, "base_url", "")) if active_client else ""
    use_gemini_grounding = False
    use_openai_web_search = False

    if cfg.provider == "gemini" or "generativelanguage.googleapis.com" in base_url_str:
        use_gemini_grounding = True
    elif cfg.provider == "openai" and active_client is not None and "localhost" not in base_url_str and "127.0.0.1" not in base_url_str:
        use_openai_web_search = True
    elif cfg.provider == "openai" and is_valid_api_key(cfg.openai_api_key):
        active_client = create_llm_client("openai", cfg.openai_api_key or "")
        use_openai_web_search = True
    elif is_valid_api_key(cfg.gemini_api_key) and active_client is None:
        active_client = create_llm_client("gemini", cfg.gemini_api_key or "")
        use_gemini_grounding = True

    if not active_client:
        raise ValueError(
            f"No cached catalog found for '{clean_name}' and no LLM client available to index it."
        )

    use_native_web_search = use_gemini_grounding or use_openai_web_search

    prof = get_university_profile(clean_name)
    effective_domain = (target_domain or (prof.official_domain if prof else "")).strip().lower()

    if not effective_domain and not use_native_web_search:
        from src.scraper import search_web_urls

        if progress_callback:
            progress_callback(f"Discovering official domain for {clean_name}...")
        prof = discover_and_register_university(
            clean_name,
            search_func=lambda q, lim: search_web_urls(q, tavily_api_key=tavily_api_key, max_results=lim),
            openai_client=active_client,
            chat_model=cfg.chat_model,
        )
        effective_domain = prof.official_domain

    if progress_callback:
        if use_gemini_grounding:
            mode = "Gemini + Google Search Grounding"
        elif use_openai_web_search:
            mode = f"OpenAI ({cfg.chat_model}) + Native Web Search"
        else:
            mode = f"Domain-restricted web extraction ({effective_domain})"
        progress_callback(f"Discovering real courses at {clean_name} ({study_field}) via {mode}...")

    discovery: Optional[GroundedCatalogDiscovery] = None
    harvest_source: Literal["gemini_grounded", "openai_web_search", "web_scraped"] = "web_scraped"

    if use_native_web_search:
        try:
            if enrich_syllabi and home_courses:
                # Targeted discovery ONLY for user-selected Home courses (avoids unverified broad catalog filler)
                targeted_batches = _discover_targeted_batches_for_home(
                    targets=home_courses[:MAX_SELECTABLE_HOME_COURSES],
                    university_name=clean_name,
                    official_domain=effective_domain,
                    study_field=study_field,
                    openai_client=active_client,
                    settings=cfg,
                )
                if targeted_batches:
                    merged_portals: list[str] = []
                    merged_items: list[DiscoveredHostCourseItem] = []
                    merged_cits: list[tuple[str, str]] = []
                    first_b = targeted_batches[0]
                    for b in targeted_batches:
                        merged_portals.extend(b.portal_urls or [])
                        merged_items.extend(b.courses or [])
                        merged_cits.extend(list(getattr(b, "_web_search_citations", []) or []))
                    discovery = GroundedCatalogDiscovery(
                        canonical_university_name=first_b.canonical_university_name,
                        official_domain=first_b.official_domain or effective_domain,
                        portal_urls=list(dict.fromkeys(merged_portals)),
                        courses=merged_items,
                    )
                    discovery._web_search_citations = merged_cits
            else:
                discovery = _harvest_via_ai_web_search(
                    university_name=clean_name,
                    official_domain=effective_domain,
                    study_field=study_field,
                    openai_client=active_client,
                    settings=cfg,
                    home_courses=home_courses,
                )
            harvest_source = "gemini_grounded" if use_gemini_grounding else "openai_web_search"
        except Exception as native_exc:
            if use_openai_web_search and (tavily_api_key or cfg.tavily_api_key):
                logger.warning(
                    "OpenAI native web search failed (%s); falling back to Tavily domain-restricted extraction.",
                    native_exc,
                )
                if progress_callback:
                    progress_callback(f"OpenAI Web Search fallback ({native_exc}); using Tavily + GPT extraction...")
            else:
                raise

    if discovery is None or (not discovery.courses and use_openai_web_search and (tavily_api_key or cfg.tavily_api_key)):
        if not effective_domain:
            from src.scraper import search_web_urls

            prof = discover_and_register_university(
                clean_name,
                search_func=lambda q, lim: search_web_urls(q, tavily_api_key=tavily_api_key or cfg.tavily_api_key, max_results=lim),
                openai_client=active_client,
                chat_model=cfg.chat_model,
            )
            effective_domain = prof.official_domain
        discovery = _harvest_via_web_search_and_scrape(
            university_name=clean_name,
            official_domain=effective_domain,
            study_field=study_field,
            openai_client=active_client,
            tavily_api_key=tavily_api_key or cfg.tavily_api_key,
            settings=cfg,
            progress_callback=progress_callback,
        )
        harvest_source = "web_scraped"

    if discovery is None:
        discovery = GroundedCatalogDiscovery(
            canonical_university_name=clean_name,
            official_domain=effective_domain,
            portal_urls=[],
            courses=[],
        )

    resolved_domain = _normalize_domain(discovery.official_domain or effective_domain)
    canonical_name = discovery.canonical_university_name or (prof.university_name if prof else clean_name)

    validated_courses = filter_and_validate_catalog_items(
        items=discovery.courses,
        official_domain=resolved_domain,
        university_name=canonical_name,
        restrict_to_domain=cfg.restrict_to_official_domain,
    )

    citations = list(getattr(discovery, "_web_search_citations", []) or [])

    # Coverage check (fallback if targeted discovery left an uncovered Home course)
    if (
        enrich_syllabi
        and verify_urls
        and use_native_web_search
        and home_courses
        and resolved_domain
    ):
        uncovered_home = _find_uncovered_home_courses(home_courses, validated_courses)
        if uncovered_home:
            targets_to_expand = uncovered_home[:5]
            if progress_callback:
                missing_lbl = ", ".join(h.course_name for h in targets_to_expand)
                progress_callback(f"Expanding targeted discovery for: {missing_lbl}...")
            try:
                follow_batches = _discover_targeted_batches_for_home(
                    targets=targets_to_expand,
                    university_name=canonical_name,
                    official_domain=resolved_domain,
                    study_field=study_field,
                    openai_client=active_client,
                    settings=cfg,
                )
                existing_keys = {_strip_code_prefix(c.course_name, c.course_code).lower() for c in validated_courses}
                for follow_up in follow_batches:
                    extra_courses = filter_and_validate_catalog_items(
                        items=follow_up.courses,
                        official_domain=resolved_domain,
                        university_name=canonical_name,
                        restrict_to_domain=cfg.restrict_to_official_domain,
                    )
                    for ec in extra_courses:
                        bare_ec = _strip_code_prefix(ec.course_name, ec.course_code).lower()
                        if bare_ec not in existing_keys:
                            validated_courses.append(ec)
                            existing_keys.add(bare_ec)
                    citations.extend(list(getattr(follow_up, "_web_search_citations", []) or []))
                    discovery.portal_urls = list(dict.fromkeys([*discovery.portal_urls, *follow_up.portal_urls]))
            except Exception as follow_exc:
                logger.debug("Follow-up coverage discovery skipped: %s", follow_exc)
    if citations:
        for course in validated_courses:
            if not _is_direct_syllabus_url(course.source_url, resolved_domain):
                cit_match = _match_citation_url_for_course(
                    course_name=course.course_name,
                    course_code=course.course_code,
                    citations=citations,
                    official_domain=resolved_domain,
                )
                if cit_match:
                    course.source_url = cit_match

    candidate_portals = [
        clean_discovered_url(u)
        for u in discovery.portal_urls
        if is_url_on_domain(u, resolved_domain) and not _is_root_homepage_url(u, resolved_domain)
    ]
    cited_url_set = {clean_discovered_url(u) for u, _ in citations}

    urls_to_check = candidate_portals + [
        c.source_url for c in validated_courses if c.source_url and _is_direct_syllabus_url(c.source_url, resolved_domain)
    ]
    if verify_urls and urls_to_check:
        if progress_callback:
            progress_callback(f"Verifying reachability of {len(set(urls_to_check))} discovered URLs...")
        url_status = _verify_urls_in_parallel(urls_to_check)
        if progress_callback:
            for checked_u, (ok, reason) in url_status.items():
                progress_callback(f"URL check [{'OK' if ok else 'FAILED:' + reason}]: {checked_u}")
        valid_portals = [u for u in candidate_portals if url_status.get(u, (False, ""))[0]]

        for course in validated_courses:
            if course.source_url:
                ok, reason = url_status.get(course.source_url, (True, ""))
                if not ok:
                    if _is_url_grounded_in_citations(course.source_url, cited_url_set) and not _is_hard_dead_url_reason(reason):
                        logger.info("Preserving grounded search citation URL behind WAF (%s): %s", reason, course.source_url)
                        continue
                    logger.info("Clearing unreachable URL '%s' (%s) for '%s'", course.source_url, reason, course.course_name)
                    course.source_url = ""
    else:
        valid_portals = candidate_portals

    # Phase 3: Read real syllabus pages & resolve missing direct URLs for all discovered candidates
    dynamic_max_candidates = max(
        12,
        min(24, max(len(validated_courses), len(home_courses) * 3 if home_courses else 0)),
    )
    if enrich_syllabi and verify_urls and validated_courses:
        _, enriched_urls = enrich_host_courses_with_verified_syllabi(
            courses=validated_courses,
            university_name=canonical_name,
            official_domain=resolved_domain,
            openai_client=active_client,
            settings=cfg,
            tavily_api_key=tavily_api_key,
            home_courses=home_courses,
            max_candidates=dynamic_max_candidates,
            tolerance=cfg.default_ects_tolerance,
            max_combo_size=cfg.max_combination_size,
            progress_callback=progress_callback,
        )
        valid_portals = list(dict.fromkeys([*valid_portals, *enriched_urls]))[:12]

    # Drop confirmed phantom entries and exclude summary-only stubs whenever verified courses exist
    confirmed_courses = [c for c in validated_courses if c.status == "success"]
    if enrich_syllabi and verify_urls:
        verified_only = [
            c for c in confirmed_courses
            if (c.syllabus_source or "") not in _SUMMARY_ONLY_SOURCES
            and _is_direct_syllabus_url(c.source_url, resolved_domain)
        ]
        if verified_only:
            confirmed_courses = verified_only
    if confirmed_courses:
        validated_courses = confirmed_courses

    # Post-filter coverage rescue: if a Home course still has zero verified Host coverage (e.g. dropped by cap/WAF),
    # run one targeted discovery & verification pass specifically for those missing Home subjects.
    if (
        enrich_syllabi
        and verify_urls
        and use_native_web_search
        and home_courses
        and resolved_domain
        and active_client is not None
    ):
        post_uncovered = _find_uncovered_home_courses(home_courses[:MAX_SELECTABLE_HOME_COURSES], validated_courses)
        if post_uncovered:
            if progress_callback:
                rec_lbl = ", ".join(h.course_name for h in post_uncovered)
                progress_callback(f"Recovering missing Host coverage for: {rec_lbl}...")
            try:
                rec_batches = _discover_targeted_batches_for_home(
                    targets=post_uncovered,
                    university_name=canonical_name,
                    official_domain=resolved_domain,
                    study_field=study_field,
                    openai_client=active_client,
                    settings=cfg,
                )
                rec_items: list[DiscoveredHostCourseItem] = []
                rec_cits: list[tuple[str, str]] = []
                for rb in rec_batches:
                    rec_items.extend(rb.courses or [])
                    rec_cits.extend(list(getattr(rb, "_web_search_citations", []) or []))
                rec_courses = filter_and_validate_catalog_items(
                    items=rec_items,
                    official_domain=resolved_domain,
                    university_name=canonical_name,
                    restrict_to_domain=cfg.restrict_to_official_domain,
                )
                for rc in rec_courses:
                    if not _is_direct_syllabus_url(rc.source_url, resolved_domain) and rec_cits:
                        cit_m = _match_citation_url_for_course(rc.course_name, rc.course_code, rec_cits, resolved_domain)
                        if cit_m:
                            rc.source_url = cit_m
                if rec_courses:
                    _, rec_urls = enrich_host_courses_with_verified_syllabi(
                        courses=rec_courses,
                        university_name=canonical_name,
                        official_domain=resolved_domain,
                        openai_client=active_client,
                        settings=cfg,
                        tavily_api_key=tavily_api_key,
                        home_courses=post_uncovered,
                        max_candidates=max(6, len(post_uncovered) * 3),
                        tolerance=cfg.default_ects_tolerance,
                        max_combo_size=cfg.max_combination_size,
                        progress_callback=progress_callback,
                    )
                    valid_portals = list(dict.fromkeys([*valid_portals, *rec_urls]))[:12]
                    existing_bare = {_strip_code_prefix(c.course_name, c.course_code).lower() for c in validated_courses}
                    for rc in rec_courses:
                        if rc.status == "success" and _is_course_syllabus_verified(rc, resolved_domain):
                            bare_rc = _strip_code_prefix(rc.course_name, rc.course_code).lower()
                            if bare_rc not in existing_bare:
                                validated_courses.append(rc)
                                existing_bare.add(bare_rc)
            except Exception as rec_exc:
                logger.debug("Post-filter coverage rescue skipped: %s", rec_exc)

    if cfg.enable_frontier_crawler:
        from src.frontier_crawler import crawl_university_frontier

        frontier_targets = [h.course_name for h in (home_courses or [])] or None
        if progress_callback:
            progress_callback(f"Running experimental BFS domain/subdomain frontier crawler on *.{resolved_domain}...")
        frontier_res = crawl_university_frontier(
            university_name=canonical_name,
            target_subjects=frontier_targets,
            target_domain=resolved_domain,
            max_pages=16,
            max_depth=2,
            use_selenium=True,
            openai_client=active_client,
            settings=cfg,
            progress_callback=progress_callback,
        )
        if frontier_res.extracted_courses:
            existing_names = {_strip_code_prefix(c.course_name, c.course_code).lower() for c in validated_courses}
            for fc in frontier_res.extracted_courses:
                bare_fc = _strip_code_prefix(fc.course_name, fc.course_code).lower()
                if bare_fc not in existing_names:
                    validated_courses.append(fc)
                    existing_names.add(bare_fc)
        for v_url in frontier_res.visited_urls:
            if v_url not in valid_portals and len(valid_portals) < 12:
                valid_portals.append(v_url)

    from src.scraper import canonicalize_host_course_url

    for course in validated_courses:
        if not course.source_url:
            course.source_url = canonicalize_host_course_url(
                course_code=course.course_code,
                domain=resolved_domain,
                course_name=course.course_name,
                verify_live=False,
            )

    # Merge protection: preserve previously verified courses if refresh returned 0 or dropped <50% of >=10 verified
    if force_refresh and existing_cached:
        existing_verified = [c for c in existing_cached.courses if _is_course_syllabus_verified(c, resolved_domain)]
        if existing_verified and (
            not validated_courses
            or (len(existing_verified) >= 10 and len(validated_courses) < len(existing_verified) // 2)
        ):
            logger.warning(
                "Refresh returned %d courses vs %d verified cached for '%s'; merging verified entries.",
                len(validated_courses),
                len(existing_verified),
                canonical_name,
            )
            by_name = {c.course_name.lower().strip(): c for c in existing_verified}
            for c in validated_courses:
                by_name[c.course_name.lower().strip()] = c
            validated_courses = list(by_name.values())

    catalog = UniversityCatalog(
        university_name=canonical_name,
        official_domain=resolved_domain,
        department_or_field=study_field,
        portal_urls=valid_portals,
        source=harvest_source,
        courses=validated_courses,
    )

    if validated_courses:
        save_catalog(catalog, catalogs_dir=catalogs_dir)

        country, credits_terms, syllabus_kws = get_country_metadata_for_domain(resolved_domain)
        prefix = urlparse(valid_portals[0]).netloc.lower() if valid_portals else resolved_domain
        register_university_profile(
            UniversityProfile(
                university_name=canonical_name,
                aliases=[clean_name.lower(), canonical_name.lower()],
                country=country,
                official_domain=resolved_domain,
                catalog_portal_url=valid_portals[0] if valid_portals else f"https://{resolved_domain}",
                syllabus_url_patterns=[f"https://{prefix}/*"],
                credit_terminology=credits_terms,
                syllabus_keywords=syllabus_kws,
                catalog_search_prefix=prefix,
            )
        )

    return catalog
