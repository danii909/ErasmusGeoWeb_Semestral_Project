"""Autonomous Academic University Registry and Catalog Frontier Manager.

Maintains a verified knowledge base of European partner universities, official domains,
course catalog roots, country terminology, and syllabus URL patterns.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from src.config import get_default_settings

logger = logging.getLogger(__name__)

REGISTRY_FILE = Path(__file__).resolve().parent.parent / "data" / "university_registry.json"


class UniversityProfile(BaseModel):
    """Verified academic identity and catalog frontier profile for an institution."""

    university_name: str = Field(..., description="Canonical official name of the university.")
    aliases: List[str] = Field(default_factory=list, description="Common abbreviations, local names, and search terms.")
    country: Optional[str] = Field(default=None, description="Country of the institution.")
    official_domain: str = Field(..., description="Root official domain (e.g. 'unibo.it', 'up.pt', 'zcu.cz').")
    catalog_portal_url: Optional[str] = Field(default=None, description="URL of the central course catalog or study plan portal.")
    syllabus_url_patterns: List[str] = Field(default_factory=list, description="Glob/URL prefixes for individual course syllabi.")
    credit_terminology: List[str] = Field(default_factory=lambda: ["ECTS", "credits"], description="Academic credit terms (e.g. CFU, ECTS, AKTS).")
    syllabus_keywords: List[str] = Field(default_factory=list, description="Local academic keywords for course descriptions.")
    catalog_search_prefix: Optional[str] = Field(default=None, description="Focused domain/path prefix for site: dorking.")


_REGISTRY_CACHE: Optional[Dict[str, UniversityProfile]] = None

BLOCKED_DOMAINS = {
    "tavily.com",
    "bing.com",
    "duckduckgo.com",
    "google.com",
    "yahoo.com",
    "instagram.com",
    "facebook.com",
    "linkedin.com",
    "twitter.com",
    "x.com",
    "cbinsights.com",
    "wikipedia.org",
    "timeshighereducation.com",
    "topuniversities.com",
    "youtube.com",
    "play.google.com",
    "apple.com",
    "europa.eu",
    "rocketreach.co",
    "reddit.com",
    "tiktok.com",
    "scaler.com",
    "excelr.com",
    "coursera.org",
    "udemy.com",
    "edx.org",
    "simplilearn.com",
    "geeksforgeeks.org",
    "medium.com",
}

# TLD -> (country, credit_terminology, syllabus_keywords)
DOMAIN_ACADEMIC_METADATA: Dict[str, Tuple[str, List[str], List[str]]] = {
    ".it": ("Italy", ["CFU", "crediti", "credits"], ["insegnamento", "programma", "obiettivi formativi", "syllabus"]),
    ".pt": ("Portugal", ["ECTS", "créditos", "credits"], ["ficha de unidade curricular", "unidade curricular", "conteúdos programáticos", "programa", "syllabus"]),
    ".tr": ("Turkey", ["ECTS", "AKTS", "credits"], ["izlence", "ders izlencesi", "müfredat", "learning outcomes", "syllabus"]),
    ".cz": ("Czech Republic", ["ECTS", "kredity", "credits"], ["sylabus", "predmet", "anotace", "learning outcomes"]),
    ".de": ("Germany", ["ECTS", "CP", "LP", "Leistungspunkte", "credits"], ["modulhandbuch", "modulbeschreibung", "learning outcomes", "syllabus"]),
    ".at": ("Austria", ["ECTS", "credits"], ["lehrveranstaltung", "course contents", "learning outcomes", "syllabus"]),
    ".ch": ("Switzerland", ["ECTS", "KP", "Kreditpunkte", "credits"], ["vorlesungsverzeichnis", "learning objectives", "syllabus"]),
    ".es": ("Spain", ["ECTS", "créditos", "credits"], ["guía docente", "asignatura", "resultados de aprendizaje", "syllabus"]),
    ".fr": ("France", ["ECTS", "crédits", "credits"], ["programme", "unité d'enseignement", "descriptif", "syllabus"]),
    ".pl": ("Poland", ["ECTS", "punkty ECTS", "credits"], ["sylabus", "przedmiot", "karta przedmiotu", "learning outcomes"]),
    ".nl": ("Netherlands", ["ECTS", "EC", "credits"], ["studiegids", "course description", "learning outcomes", "syllabus"]),
    ".be": ("Belgium", ["ECTS", "studiepunten", "credits"], ["course description", "learning outcomes", "competences", "syllabus"]),
    ".fi": ("Finland", ["ECTS", "op", "credits"], ["course description", "learning outcomes", "syllabus"]),
    ".se": ("Sweden", ["ECTS", "hp", "credits"], ["kursplan", "syllabus", "learning outcomes"]),
    ".dk": ("Denmark", ["ECTS", "credits"], ["kursusbeskrivelse", "course description", "syllabus"]),
    ".no": ("Norway", ["ECTS", "studiepoeng", "credits"], ["emnebeskrivelse", "course description", "syllabus"]),
}


def get_country_metadata_for_domain(domain: str) -> Tuple[Optional[str], List[str], List[str]]:
    """Return (country, credit_terminology, syllabus_keywords) inferred from university TLD."""
    dom = (domain or "").lower().strip()
    for tld, meta in DOMAIN_ACADEMIC_METADATA.items():
        if dom.endswith(tld):
            return meta
    return (None, ["ECTS", "credits"], ["syllabus", "course contents", "learning outcomes"])


def is_url_on_domain(url: str, official_domain: str) -> bool:
    """Verify that a URL belongs to the university's official domain or one of its subdomains."""
    if not url or not official_domain:
        return False
    try:
        host = urlparse(url).netloc.lower().strip()
        if ":" in host:
            host = host.split(":", 1)[0]
        if host.startswith("www."):
            host = host[4:]
        target = official_domain.lower().strip()
        if target.startswith("www."):
            target = target[4:]
        return host == target or host.endswith(f".{target}")
    except Exception:
        return False


def load_registry(force_reload: bool = False) -> Dict[str, UniversityProfile]:
    """Load the university registry from JSON file into memory with caching."""
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is not None and not force_reload:
        return _REGISTRY_CACHE

    registry: Dict[str, UniversityProfile] = {}
    if REGISTRY_FILE.exists():
        try:
            with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for key, item in data.items():
                    try:
                        registry[key] = UniversityProfile(**item)
                    except Exception as e:
                        logger.warning("Failed to parse registry entry '%s': %s", key, e)
        except Exception as exc:
            logger.error("Failed to load university registry from %s: %s", REGISTRY_FILE, exc)

    _REGISTRY_CACHE = registry
    return registry


def save_registry(registry: Dict[str, UniversityProfile]) -> None:
    """Save the registry back to data/university_registry.json."""
    global _REGISTRY_CACHE
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        raw_data = {k: v.model_dump() for k, v in registry.items()}
        with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
            json.dump(raw_data, f, indent=2, ensure_ascii=False)
        _REGISTRY_CACHE = registry
        logger.info("Saved %d university profiles to %s", len(registry), REGISTRY_FILE)
    except Exception as exc:
        logger.error("Failed to write university registry: %s", exc)


def get_university_profile(query: str) -> Optional[UniversityProfile]:
    """Look up a university profile by key, canonical name, alias, or domain."""
    if not query:
        return None

    registry = load_registry()
    norm = query.lower().strip()

    if norm in registry:
        return registry[norm]

    for prof in registry.values():
        if norm == prof.university_name.lower():
            return prof
        if any(norm == a.lower() for a in prof.aliases):
            return prof

    for prof in registry.values():
        if norm == prof.official_domain.lower() or f".{prof.official_domain.lower()}" in norm:
            return prof

    for prof in registry.values():
        if any(a.lower() in norm or norm in a.lower() for a in prof.aliases if len(a) > 3):
            return prof
        if prof.university_name.lower() in norm or norm in prof.university_name.lower():
            return prof

    return None


def register_university_profile(profile: UniversityProfile) -> None:
    """Add or update a university profile in the persistent registry without overwriting unrelated keys."""
    registry = load_registry()
    target_dom = profile.official_domain.lower().strip()

    # Check if a profile with this exact official_domain already exists
    existing_key = next(
        (k for k, p in registry.items() if p.official_domain.lower().strip() == target_dom),
        None,
    )
    if existing_key:
        existing = registry[existing_key]
        merged_aliases = list(dict.fromkeys([*existing.aliases, *profile.aliases]))
        profile.aliases = merged_aliases
        if not profile.country and existing.country:
            profile.country = existing.country
        registry[existing_key] = profile
        save_registry(registry)
        return

    base_key = re.sub(r"[^a-z0-9]+", "-", target_dom.split(".")[0]).strip("-") or "university"
    key = base_key
    if key in registry and registry[key].official_domain.lower() != target_dom:
        key = re.sub(r"[^a-z0-9]+", "-", profile.university_name.lower()).strip("-") or f"{base_key}-alt"

    registry[key] = profile
    save_registry(registry)


def discover_and_register_university(
    university_name: str,
    search_func: Callable[[str, int], List[str]],
    openai_client: Optional[Any] = None,
    chat_model: Optional[str] = None,
) -> UniversityProfile:
    """Agentic discovery: finds the official domain and catalog structure via LLM & live search."""
    clean_name = university_name.strip()
    existing = get_university_profile(clean_name)
    if existing:
        return existing

    logger.info("Registry cache miss for '%s'. Starting Agentic University Discovery...", clean_name)

    discovered_domain = ""
    effective_model = chat_model or get_default_settings().chat_model

    # Step 1: Direct LLM Domain Deduction
    if openai_client:
        try:
            resp = openai_client.chat.completions.create(
                model=effective_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an academic web registrar. Return ONLY the official root web domain "
                            "of the given university (e.g. unibo.it, tum.de, up.pt, ulisboa.pt, istanbul.edu.tr, zcu.cz). "
                            "Reply with ONLY the domain name in lowercase without punctuation or explanation."
                        ),
                    },
                    {"role": "user", "content": clean_name},
                ],
                temperature=0.0,
                max_tokens=25,
            )
            raw_d = (
                (resp.choices[0].message.content or "")
                .strip()
                .lower()
                .replace("https://", "")
                .replace("http://", "")
                .split("/")[0]
            )
            if raw_d.startswith("www."):
                raw_d = raw_d[4:]
            if "." in raw_d and not any(b in raw_d for b in BLOCKED_DOMAINS) and len(raw_d) > 4:
                discovered_domain = raw_d
                logger.info("Autonomous Agent deduced domain '%s' for '%s'", discovered_domain, clean_name)
        except Exception as exc:
            logger.debug("LLM domain deduction skipped (%s); using live search.", exc)

    # Step 2: Live Search fallback if LLM was unavailable or rejected
    if not discovered_domain:
        domain_query = f'"{clean_name}" ("official website" OR courses OR catalogue OR academics) -filetype:pdf'
        urls = search_func(domain_query, 5)

        for u in urls:
            parsed = urlparse(u)
            host = parsed.netloc.lower()
            if host.startswith("www."):
                host = host[4:]
            if any(b in host for b in BLOCKED_DOMAINS):
                continue
            if "." in host:
                discovered_domain = host
                break

    if not discovered_domain:
        urls = search_func(f"{clean_name} university official portal", 3)
        for u in urls:
            parsed = urlparse(u)
            host = parsed.netloc.lower()
            if host.startswith("www."):
                host = host[4:]
            if "." in host and not any(b in host for b in BLOCKED_DOMAINS):
                discovered_domain = host
                break

    if not discovered_domain:
        raise ValueError(f"Could not resolve an official domain for university '{clean_name}'.")

    logger.info("Discovered official domain '%s' for '%s'", discovered_domain, clean_name)

    country, credits_terms, syllabus_kws = get_country_metadata_for_domain(discovered_domain)

    # Step 3: Discover generic course catalog portal URL (avoiding PDFs or unrelated sub-programs)
    catalog_query = f'site:{discovered_domain} ("course catalogue" OR "study plan" OR "curriculum" OR syllabus) -filetype:pdf'
    catalog_urls = search_func(catalog_query, 4)
    catalog_urls = [u for u in catalog_urls if is_url_on_domain(u, discovered_domain) and not u.lower().endswith(".pdf")]

    catalog_portal = catalog_urls[0] if catalog_urls else f"https://{discovered_domain}"
    patterns: List[str] = []
    prefix = discovered_domain

    for cu in catalog_urls:
        parsed_c = urlparse(cu)
        path = parsed_c.path
        netloc = parsed_c.netloc.lower()
        if any(k in path.lower() for k in ["/course", "/catalogue", "/syllabus", "/disciplinas", "/predmet", "/izlence", "/didattica"]):
            parent_path = "/".join(path.rstrip("/").split("/")[:-1])
            if parent_path and len(parent_path) > 1:
                patterns.append(f"https://{parsed_c.netloc}{parent_path}/*")
                if not re.search(r"\b(?:lm|l|cds|phd|bwl|env)[-_]?\d*\b", parent_path, re.IGNORECASE):
                    prefix = netloc if netloc != discovered_domain else discovered_domain

    if not patterns:
        patterns = [f"https://{discovered_domain}/*"]

    profile = UniversityProfile(
        university_name=clean_name,
        aliases=[clean_name.lower()],
        country=country,
        official_domain=discovered_domain,
        catalog_portal_url=catalog_portal,
        syllabus_url_patterns=patterns,
        credit_terminology=credits_terms,
        syllabus_keywords=syllabus_kws,
        catalog_search_prefix=prefix,
    )

    register_university_profile(profile)
    return profile
