"""PDF Ingestion and Structured Academic Study Plan Extraction Module.

Extracts text from uploaded study plan / transcript PDFs using PyMuPDF, pdfplumber,
or PyPDF, and parses structured course records using LLM Structured Outputs (Pydantic).
Uses generic MD5-based disk caching under `data/cache/`.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, List, Optional, Union
from urllib.parse import urlparse

from openai import OpenAI
from pydantic import ValidationError

from src.config import PipelineSettings, clean_discovered_url, get_default_settings, parse_structured_output
from src.models import HomeCourse, HomeStudyPlan

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
HOME_SYLLABI_CACHE_FILE = CACHE_DIR / "home_syllabi_cache.json"


def _home_syllabus_cache_key(home_university: str, course_name: str) -> str:
    uni = " ".join((home_university or "").lower().split())
    title = " ".join((course_name or "").lower().split())
    return f"{uni}::{title}"


def load_home_syllabi_cache(cache_dir: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Load persisted Home course syllabi cache from disk."""
    path = (cache_dir / "home_syllabi_cache.json") if cache_dir else HOME_SYLLABI_CACHE_FILE
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Failed to load Home syllabi cache %s: %s", path.name, exc)
        return {}


def hydrate_home_courses_from_cache(
    home_courses: List[HomeCourse],
    home_university: str,
    cache_dir: Optional[Path] = None,
) -> int:
    """Populate missing Home course syllabi from disk cache. Returns number of hydrated courses."""
    if not home_university or not home_university.strip() or not home_courses:
        return 0
    cache = load_home_syllabi_cache(cache_dir=cache_dir)
    if not cache:
        return 0

    hydrated = 0
    for c in home_courses:
        if c.has_syllabus:
            continue
        key = _home_syllabus_cache_key(home_university, c.course_name)
        entry = cache.get(key)
        if not isinstance(entry, dict):
            continue
        outcomes = (entry.get("learning_outcomes") or "").strip()
        if len(outcomes) >= 20:
            c.learning_outcomes = outcomes
            if entry.get("source_url"):
                c.source_url = entry["source_url"]
            c.syllabus_source = entry.get("syllabus_source") or "cached"
            hydrated += 1
    return hydrated


def save_home_syllabi_to_cache(
    home_courses: List[HomeCourse],
    home_university: str,
    cache_dir: Optional[Path] = None,
) -> int:
    """Persist valid scraped/manual Home course syllabi to disk cache. Returns count saved."""
    if not home_university or not home_university.strip() or not home_courses:
        return 0
    target_dir = cache_dir or CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "home_syllabi_cache.json"

    cache = load_home_syllabi_cache(cache_dir=target_dir)
    saved = 0
    now_iso = datetime.now(timezone.utc).isoformat()
    for c in home_courses:
        if not c.has_syllabus:
            continue
        if c.syllabus_source not in ("scraped_live", "manual_input", "cached"):
            continue
        key = _home_syllabus_cache_key(home_university, c.course_name)
        cache[key] = {
            "home_university": home_university.strip(),
            "course_name": c.course_name,
            "learning_outcomes": c.learning_outcomes.strip(),
            "source_url": c.source_url or "",
            "syllabus_source": "manual_input" if c.syllabus_source == "manual_input" else "scraped_live",
            "updated_at": now_iso,
        }
        saved += 1

    if saved:
        try:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            logger.warning("Could not persist Home syllabi cache: %s", exc)
            return 0
    return saved


def extract_raw_text_from_pdf(pdf_source: Union[str, Path, bytes, BinaryIO]) -> str:
    """Extract raw textual content from a PDF file across all pages.

    Employs a resilient fallback strategy: PyMuPDF -> pdfplumber -> pypdf.
    """
    stream: io.BytesIO
    if isinstance(pdf_source, (str, Path)):
        path = Path(pdf_source)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found at: {path}")
        with open(path, "rb") as f:
            stream = io.BytesIO(f.read())
    elif isinstance(pdf_source, bytes):
        stream = io.BytesIO(pdf_source)
    elif hasattr(pdf_source, "read"):
        content = pdf_source.read()
        if hasattr(pdf_source, "seek"):
            try:
                pdf_source.seek(0)
            except Exception as seek_err:
                logger.debug("Could not seek PDF stream: %s", seek_err)
        stream = io.BytesIO(content)
    else:
        raise TypeError(f"Unsupported PDF source type: {type(pdf_source)}")

    extracted_pages: List[str] = []

    try:
        import pymupdf

        stream.seek(0)
        doc = pymupdf.open(stream=stream.getvalue(), filetype="pdf")
        for page_idx in range(len(doc)):
            page_text = doc[page_idx].get_text("text")
            if page_text and page_text.strip():
                extracted_pages.append(f"--- Page {page_idx + 1} ---\n{page_text.strip()}")
        doc.close()
        if extracted_pages:
            logger.info("Successfully extracted %d pages using PyMuPDF.", len(extracted_pages))
            return "\n\n".join(extracted_pages)
    except ImportError:
        logger.debug("PyMuPDF not available, falling back to pdfplumber.")
    except Exception as exc:
        logger.warning("PyMuPDF extraction failed: %s. Falling back.", exc)

    try:
        import pdfplumber

        stream.seek(0)
        with pdfplumber.open(stream) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    extracted_pages.append(f"--- Page {page_idx + 1} ---\n{page_text.strip()}")
        if extracted_pages:
            logger.info("Successfully extracted %d pages using pdfplumber.", len(extracted_pages))
            return "\n\n".join(extracted_pages)
    except ImportError:
        logger.debug("pdfplumber not available, falling back to pypdf.")
    except Exception as exc:
        logger.warning("pdfplumber extraction failed: %s. Falling back.", exc)

    try:
        import pypdf

        stream.seek(0)
        reader = pypdf.PdfReader(stream)
        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                extracted_pages.append(f"--- Page {page_idx + 1} ---\n{page_text.strip()}")
        if extracted_pages:
            logger.info("Successfully extracted %d pages using pypdf.", len(extracted_pages))
            return "\n\n".join(extracted_pages)
    except ImportError:
        logger.error("No PDF parsing library available (pymupdf, pdfplumber, or pypdf).")
    except Exception as exc:
        logger.error("pypdf extraction failed: %s", exc)

    if not extracted_pages:
        raise ValueError(
            "Could not extract any readable text from the provided PDF. "
            "The document might be scanned/image-only or password-protected."
        )

    return "\n\n".join(extracted_pages)


def parse_study_plan_with_llm(
    pdf_text: str,
    openai_client: OpenAI,
    settings: PipelineSettings | None = None,
) -> HomeStudyPlan:
    """Use an LLM with Pydantic structured output to extract structured courses from PDF text."""
    cfg = settings or get_default_settings()

    system_prompt = (
        "You are an expert Academic Registrar and International Credit Transfer Officer "
        "evaluating Erasmus student study plans and transcripts.\n\n"
        "Your task is to analyze the provided document text and extract all individual courses "
        "or subjects listed for the student, plus `student_program` if mentioned.\n\n"
        "For each course:\n"
        "1. Extract the official `course_name` and `course_code` (if present).\n"
        "2. Extract the allocated `ects` credits as an integer (e.g. 3, 5, 6, 9).\n"
        "3. Extract `learning_outcomes`: If the document explicitly contains syllabus descriptions, topics, "
        "   or learning outcomes for a course, extract them faithfully. If the document only lists course titles "
        "   and credits without syllabi, leave `learning_outcomes` as an empty string (\"\"). "
        "   DO NOT invent or hallucinate course contents that do not appear in the document.\n"
        "4. Extract only academic courses, subjects, or exams. Ignore administrative signatures or headers.\n\n"
        "Return ONLY the validated structured data adhering to the schema."
    )

    truncated_text = pdf_text[: cfg.max_text_characters_for_llm * 2]

    try:
        parsed_plan: HomeStudyPlan = parse_structured_output(
            client=openai_client,
            model=cfg.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Document text to extract courses from:\n\n{truncated_text}",
                },
            ],
            response_format=HomeStudyPlan,
            temperature=0.1,
            max_tokens=4096,
        )
        if not parsed_plan or not parsed_plan.courses:
            logger.warning("LLM returned empty courses list from PDF text.")
            return HomeStudyPlan(courses=[])

        for c in parsed_plan.courses:
            if c.learning_outcomes and len(c.learning_outcomes.strip()) >= 20:
                c.syllabus_source = "pdf_extracted"
            else:
                c.learning_outcomes = ""
                c.syllabus_source = "not_found"

        return parsed_plan
    except ValidationError as val_err:
        logger.error("Pydantic validation error during study plan parsing: %s", val_err)
        raise
    except Exception as exc:
        logger.error("LLM API error during study plan parsing: %s", exc)
        raise RuntimeError(f"Failed to parse study plan with LLM: {exc}") from exc


def get_pdf_identifier(pdf_source: Union[str, Path, bytes, BinaryIO]) -> str:
    """Generate a content-based MD5 fingerprint for caching any PDF document generically."""
    if isinstance(pdf_source, (str, Path)):
        p = Path(pdf_source)
        if p.exists():
            with open(p, "rb") as f:
                return hashlib.md5(f.read()).hexdigest()
    elif isinstance(pdf_source, bytes):
        return hashlib.md5(pdf_source).hexdigest()
    elif hasattr(pdf_source, "read"):
        content = pdf_source.read()
        if hasattr(pdf_source, "seek"):
            try:
                pdf_source.seek(0)
            except Exception:
                pass
        return hashlib.md5(content).hexdigest()

    return "default_plan"


def ingest_study_plan_pdf(
    pdf_source: Union[str, Path, bytes, BinaryIO],
    openai_client: Optional[OpenAI] = None,
    settings: PipelineSettings | None = None,
    force_refresh: bool = False,
    cache_dir: Optional[Path] = None,
) -> List[HomeCourse]:
    """High-level ingestion pipeline with generic MD5 disk cache."""
    ident = get_pdf_identifier(pdf_source)
    target_cache_dir = cache_dir or CACHE_DIR
    target_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = target_cache_dir / f"plan_{ident}.json"

    if not force_refresh and cache_path.exists():
        try:
            cached_plan = HomeStudyPlan.model_validate_json(cache_path.read_text(encoding="utf-8"))
            if cached_plan.courses:
                logger.info("Loaded %d courses from disk cache (%s).", len(cached_plan.courses), cache_path.name)
                return cached_plan.courses
        except Exception as exc:
            logger.warning("Failed to load cached plan %s: %s", cache_path.name, exc)

    if not openai_client:
        raise ValueError("LLM client required to parse uncached PDF.")

    raw_text = extract_raw_text_from_pdf(pdf_source)
    study_plan = parse_study_plan_with_llm(raw_text, openai_client, settings)

    try:
        cache_path.write_text(study_plan.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved parsed study plan to cache: %s", cache_path.name)
    except Exception as exc:
        logger.warning("Could not persist study plan cache: %s", exc)

    return study_plan.courses


def infer_study_field_from_courses(courses: List[HomeCourse]) -> str:
    """Infer a concise academic field label from a list of course titles (generic heuristic)."""
    if not courses:
        return "Computer Science / Informatics"

    joined = " ".join(c.course_name.lower() for c in courses)
    field_rules = [
        ("Computer Science / Informatics", ["algorithm", "algoritm", "machine learning", "deep learning", "natural language", "database", "basi di dati", "distributed", "software", "sistemi operativi", "operating system", "computer graphics", "artificial intelligence", "neural", "informatica"]),
        ("Electronic & Electrical Engineering", ["circuit", "elettrotecnica", "elettronica", "signal", "control system", "telecommunications", "power system"]),
        ("Civil & Environmental Engineering", ["structural", "hydraulics", "geotechnical", "environmental", "transport", "urban"]),
        ("Mechanical & Aerospace Engineering", ["thermodynamics", "fluid mechanics", "aerodynamics", "machine design", "mechatronics", "robotics"]),
        ("Mathematics & Physics", ["calculus", "algebra", "analysis", "quantum", "topology", "probability", "statistics"]),
        ("Economics & Management", ["microeconomics", "macroeconomics", "finance", "accounting", "marketing", "econometrics", "management"]),
        ("Medicine & Life Sciences", ["anatomy", "physiology", "biochemistry", "genetics", "pharmacology", "pathology"]),
        ("Law & Political Science", ["constitutional", "civil law", "criminal law", "international law", "administrative"]),
    ]

    best_field = "Computer Science / Informatics"
    best_hits = 0
    for field_name, keywords in field_rules:
        hits = sum(1 for kw in keywords if kw in joined)
        if hits > best_hits:
            best_hits = hits
            best_field = field_name

    if best_hits == 0:
        return courses[0].course_name

    return best_field


def enrich_home_courses_with_live_scraping(
    home_courses: List[HomeCourse],
    home_university: str,
    openai_client: OpenAI,
    tavily_api_key: Optional[str] = None,
    home_domain: Optional[str] = None,
    settings: Optional[PipelineSettings] = None,
    progress_callback: Optional[Any] = None,
    study_field: Optional[str] = None,
    force_refresh: bool = False,
) -> List[HomeCourse]:
    """Enrich home courses with official syllabi when missing from PDF (or forced refresh).

    Uses 1-shot AI Web Search (Gemini Grounding or OpenAI Native Web Search) when available,
    falling back to per-course web scraping only for local/unsupported providers.
    """
    from concurrent.futures import ThreadPoolExecutor
    from pydantic import BaseModel, Field

    cfg = settings or get_default_settings()
    base_url_str = str(getattr(openai_client, "base_url", ""))
    is_gemini = cfg.provider == "gemini" or "generativelanguage.googleapis.com" in base_url_str
    is_openai = cfg.provider == "openai" and "localhost" not in base_url_str and not is_gemini

    missing = list(home_courses) if force_refresh else [c for c in home_courses if not c.has_syllabus]
    if (is_gemini or is_openai) and missing:
        class _EnrichedHomeItem(BaseModel):
            course_name: str
            learning_outcomes: str = ""
            source_url: str = ""

        class _SingleHomeEnrichment(BaseModel):
            courses: List[_EnrichedHomeItem] = Field(default_factory=list)

        engine_label = "Gemini + Google Search Grounding" if is_gemini else f"OpenAI ({cfg.chat_model}) + Web Search"
        if progress_callback:
            progress_callback(f"Verifying {len(missing)} Home syllabi individually via {engine_label}...")

        from src.scraper import (
            canonicalize_host_course_url,
            extract_host_course_from_text,
            fetch_best_syllabus_webpage,
            is_course_title_compatible,
            is_url_alive,
        )

        domain_hint = f" across site:{home_domain} (including official department/course subdomains)" if home_domain else ""
        sys_prompt = (
            "You are an Academic Syllabus Indexer. Use Web Search to find the official syllabus / learning outcomes "
            f"for the SINGLE target course at {home_university}{domain_hint}.\n"
            "STRICT RULES:\n"
            "1. Return data ONLY for this exact target course (NEVER copy a URL from a different course!).\n"
            "2. Prefer the most recent academic year syllabus (e.g. 2025/2026 or 2026/2027) when multiple editions exist.\n"
            "3. Copy the EXACT HTML individual course syllabus webpage URL from Web Search results into `source_url` "
            "(NEVER return `.pdf` regulation documents or general overview index pages).\n"
            "4. Write concise `learning_outcomes` in Standard Academic English summarizing real topics/methods."
        )

        def _enrich_single_home(c: HomeCourse) -> None:
            excluded: list[str] = []
            title_words = [w for w in c.course_name.lower().split() if len(w) >= 4]
            for _ in range(3):
                excl_txt = (
                    f"\nExclude ALL `.pdf` URLs and these rejected URLs: {', '.join(excluded)}"
                    if excluded
                    else ""
                )
                field_hint = f"Department / Field: {study_field}\n" if study_field and study_field.strip() else ""
                usr_prompt = (
                    f"University: {home_university}\n"
                    f"{field_hint}"
                    f"Target Course: {c.course_name} ({c.ects} ECTS)\n"
                    "Search for the individual HTML course unit syllabus webpage (e.g. syllabus.*, web.*, didattica.*, "
                    "insegnamenti, scheda-insegnamento, course-units, -filetype:pdf; NEVER return `.pdf` files)."
                    + excl_txt
                )
                try:
                    res = parse_structured_output(
                        client=openai_client,
                        model=cfg.chat_model,
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": usr_prompt},
                        ],
                        response_format=_SingleHomeEnrichment,
                        temperature=0.0,
                        max_tokens=4096,
                        use_web_search=True,
                        allowed_domains=[home_domain] if home_domain else None,
                    )
                except Exception as exc:
                    logger.warning("Single-course Home enrichment failed for '%s': %s", c.course_name, exc)
                    break

                if not res or not res.courses:
                    continue
                match = res.courses[0]
                candidate_url = clean_discovered_url((match.source_url or "").strip())

                is_pdf_candidate = bool(candidate_url and urlparse(candidate_url).path.lower().endswith(".pdf"))
                if not candidate_url or is_pdf_candidate:
                    citations = list(getattr(res, "_web_search_citations", []) or [])
                    alt_cit_url = ""
                    for raw_cu, raw_ct in citations:
                        cu = clean_discovered_url(raw_cu)
                        if not cu or cu in excluded or urlparse(cu).path.lower().endswith(".pdf"):
                            continue
                        low_cu = cu.lower()
                        if home_domain and home_domain not in low_cu and not cu.startswith("https://"):
                            continue
                        ct_low = (raw_ct or "").lower()
                        if any(seg in low_cu for seg in ("insegnament", "scheda", "course-unit", "syllabus", "unit", "ficha")) or (
                            title_words and sum(1 for w in title_words if w in ct_low) >= min(2, len(title_words))
                        ):
                            alt_cit_url = cu
                            break
                    if alt_cit_url:
                        if candidate_url and is_pdf_candidate:
                            excluded.append(candidate_url)
                        candidate_url = alt_cit_url
                        is_pdf_candidate = False

                if candidate_url and is_pdf_candidate:
                    logger.info("Skipping PDF regulation URL '%s' for Home course '%s'; retrying for HTML page", candidate_url, c.course_name)
                    if candidate_url not in excluded:
                        excluded.append(candidate_url)
                    continue

                if candidate_url and is_url_alive(candidate_url, timeout=4.0):
                    clean_html_txt, fail_status, page_title, resolved_home_url = fetch_best_syllabus_webpage(
                        candidate_url,
                        settings=cfg,
                        course_name=c.course_name,
                        course_code=c.course_code,
                    )
                    if not fail_status and clean_html_txt and len(clean_html_txt.strip()) >= 150:
                        extracted_home = extract_host_course_from_text(
                            clean_text=clean_html_txt,
                            source_url=resolved_home_url,
                            target_university=home_university,
                            openai_client=openai_client,
                            settings=cfg,
                            page_title=page_title,
                            searched_course_name=c.course_name,
                        )
                        if extracted_home.status == "irrelevant":
                            logger.warning(
                                "Rejected mismatched Home URL '%s' (%s) for '%s'",
                                resolved_home_url,
                                extracted_home.status_message or page_title,
                                c.course_name,
                            )
                            excluded.append(candidate_url)
                            continue
                        if extracted_home.status == "success" and len((extracted_home.learning_outcomes or "").strip()) >= 80:
                            c.source_url = resolved_home_url
                            c.learning_outcomes = extracted_home.learning_outcomes.strip()
                            c.syllabus_source = "scraped_live"
                            return
                    elif page_title and not is_course_title_compatible(page_title, c.course_name):
                        excluded.append(candidate_url)
                        continue
                    elif len((match.learning_outcomes or "").strip()) > 30:
                        c.source_url = candidate_url
                        c.learning_outcomes = match.learning_outcomes.strip()
                        c.syllabus_source = "scraped_live"
                        return

                if len((match.learning_outcomes or "").strip()) > 60 and not candidate_url:
                    c.learning_outcomes = match.learning_outcomes.strip()
                    if home_domain:
                        c.source_url = canonicalize_host_course_url(
                            course_code=c.course_code,
                            domain=home_domain,
                            course_name=c.course_name,
                            verify_live=False,
                        )
                    c.syllabus_source = "scraped_live"
                    return

        with ThreadPoolExecutor(max_workers=min(4, len(missing))) as pool:
            futs = [pool.submit(_enrich_single_home, c) for c in missing]
            for fut in futs:
                try:
                    fut.result()
                except Exception as exc:
                    logger.warning("Home enrichment worker failed: %s", exc)
        return home_courses

    from src.scraper import scrape_syllabi_for_course

    enriched_courses: List[HomeCourse] = []

    for idx, c in enumerate(home_courses, start=1):
        if not force_refresh and c.has_syllabus:
            enriched_courses.append(c)
            continue
        if progress_callback:
            progress_callback(f"Scraping Home syllabus [{idx}/{len(home_courses)}]: {c.course_name} ({home_university})...")

        try:
            scraped = scrape_syllabi_for_course(
                course_name=c.course_name,
                target_university=home_university,
                openai_client=openai_client,
                tavily_api_key=tavily_api_key,
                target_domain=home_domain,
                settings=settings,
                progress_callback=progress_callback,
                is_home_university=True,
            )

            valid = next((s for s in scraped if s.status == "success" and len(s.learning_outcomes) > 30), None)
            if valid:
                logger.info(
                    "Enriched Home course '%s' with live syllabus from %s",
                    c.course_name,
                    valid.source_url,
                )
                c.learning_outcomes = valid.learning_outcomes
                c.source_url = valid.source_url
                c.syllabus_source = "scraped_live"
            else:
                if c.learning_outcomes and len(c.learning_outcomes.strip()) >= 20:
                    c.syllabus_source = "pdf_extracted"
                else:
                    c.learning_outcomes = ""
                    c.syllabus_source = "not_found"
        except Exception as exc:
            logger.warning("Live scraping for Home course '%s' failed: %s", c.course_name, exc)
            if c.learning_outcomes and len(c.learning_outcomes.strip()) >= 20:
                c.syllabus_source = "pdf_extracted"
            else:
                c.learning_outcomes = ""
                c.syllabus_source = "not_found"

        enriched_courses.append(c)

    return enriched_courses
