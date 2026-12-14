"""FastAPI Web Map Backend for the Erasmus Automated Syllabus Correlation System.

Exposes REST & GeoJSON endpoints reusing the existing `src/` pipeline without modifying `app.py`.
Serves the interactive Leaflet Web GIS frontend located under `web/`.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.catalog_harvester import (
    UniversityCatalog,
    get_cached_catalog,
    list_available_catalogs,
    save_catalog,
)
from src.config import (
    MAX_SELECTABLE_HOME_COURSES,
    PipelineSettings,
    create_llm_client,
    get_default_settings,
    get_embedding_dimension,
    is_valid_api_key,
)
from src.embeddings import embed_courses
from src.exporter import generate_learning_agreement_pdf
from src.ingestion import (
    extract_raw_text_from_pdf,
    hydrate_home_courses_from_cache,
    infer_study_field_from_courses,
    ingest_study_plan_pdf,
)
from src.models import ErasmusCorrelationReport, HomeCourse, HostCourse
from src.pipeline import DEFAULT_LOGS_DIR, EmptyHostPoolError, run_correlation_pipeline, strip_report_embeddings
from src.registry import get_country_metadata_for_domain, get_university_profile
from src.scraper import detect_university_domain

logger = logging.getLogger("web_api")

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
UNIVERSITIES_GEOJSON = ROOT_DIR / "data" / "universities.geojson"
TEST_STUDY_PLAN_PDF = ROOT_DIR / "Piano_Magistrale_Daniele_Barbagallo_1000015334.pdf"

app = FastAPI(
    title="Erasmus GeoWeb Mobility & Syllabus Correlation API",
    description="3-tier Web Map API (REST + GeoJSON) connecting Leaflet GIS with the Erasmus AI Syllabus Pipeline.",
    version="1.0.0",
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class AIConfigPayload(BaseModel):
    provider: str = "openai"
    api_key: str = ""
    tavily_api_key: str = ""
    chat_model: str = ""
    embedding_model: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    ects_tolerance: int = Field(default=9, ge=0, le=30)
    max_combination_size: int = Field(default=2, ge=1, le=3)
    top_k_matches: int = Field(default=3, ge=1, le=6)
    similarity_green_threshold: float = Field(default=75.0, ge=0.0, le=100.0)
    enable_llm_reranker: bool = True
    restrict_to_official_domain: bool = True
    max_scraped_chars: int = Field(default=20000, ge=4000, le=60000)


class CorrelateRequest(BaseModel):
    config: AIConfigPayload = Field(default_factory=AIConfigPayload)
    home_courses: List[HomeCourse]
    home_university: str = ""
    home_study_field: str = ""
    home_domain_override: str = ""
    enrich_home_live: bool = True
    force_refresh_home: bool = False
    target_university: str
    study_field: str = ""
    target_domain_override: str = ""
    force_refresh_catalog: bool = False
    manual_host_courses: List[HostCourse] = Field(default_factory=list)
    manual_host_only: bool = False
    home_coords: Optional[List[float]] = None  # [lon, lat]
    host_coords: Optional[List[float]] = None  # [lon, lat]


class SaveUniversityPointRequest(BaseModel):
    university_name: str = Field(..., min_length=2)
    city: str = ""
    country: str = ""
    official_domain: str = ""
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class ManualHostCourseSaveRequest(BaseModel):
    university_name: str = Field(..., min_length=2)
    official_domain: str = ""
    study_field: str = "Computer Science / Informatics"
    course: HostCourse
    persist_to_catalog: bool = True


class ExportPDFRequest(BaseModel):
    report: ErasmusCorrelationReport
    student_name: str = "Student Candidate"
    sending_institution: str = "Home University"
    academic_year: str = "2025/2026"


class HydrateHomeRequest(BaseModel):
    home_university: str
    home_courses: List[HomeCourse]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _resolve_runtime_settings(cfg_in: AIConfigPayload) -> tuple[PipelineSettings, Any]:
    """Build PipelineSettings and OpenAI-compatible client using request overrides or server .env."""
    env_defaults = get_default_settings()
    prov = (cfg_in.provider or env_defaults.provider).strip().lower()
    if prov in ("local", "ollama"):
        prov = "ollama"
    elif prov == "gemini":
        prov = "gemini"
    else:
        prov = "openai"

    if prov == "gemini":
        chat_model = cfg_in.chat_model.strip() or (
            env_defaults.chat_model if env_defaults.provider == "gemini" else "gemini-2.5-flash"
        )
        embed_model = cfg_in.embedding_model.strip() or (
            env_defaults.embedding_model if env_defaults.provider == "gemini" else "gemini-embedding-001"
        )
        raw_key = cfg_in.api_key.strip() or (env_defaults.gemini_api_key or "")
    elif prov == "openai":
        chat_model = cfg_in.chat_model.strip() or (
            env_defaults.chat_model if env_defaults.provider == "openai" else "gpt-4.1-mini"
        )
        embed_model = cfg_in.embedding_model.strip() or (
            env_defaults.embedding_model if env_defaults.provider == "openai" else "text-embedding-3-small"
        )
        raw_key = cfg_in.api_key.strip() or (env_defaults.openai_api_key or "")
    else:
        chat_model = cfg_in.chat_model.strip() or "qwen2.5:7b"
        embed_model = cfg_in.embedding_model.strip() or "nomic-embed-text"
        raw_key = "ollama-local"

    if prov != "ollama" and not is_valid_api_key(raw_key):
        raise HTTPException(
            status_code=400,
            detail=f"Missing valid API key for provider '{prov}'. Configure it in Setup AI or server .env.",
        )

    tavily_key = cfg_in.tavily_api_key.strip() or env_defaults.tavily_api_key
    settings = PipelineSettings(
        provider=prov,  # type: ignore[arg-type]
        chat_model=chat_model,
        embedding_model=embed_model,
        embedding_dimension=get_embedding_dimension(embed_model, prov),
        ollama_base_url=cfg_in.ollama_base_url.strip() or env_defaults.ollama_base_url,
        gemini_api_key=raw_key if prov == "gemini" else env_defaults.gemini_api_key,
        openai_api_key=raw_key if prov == "openai" else env_defaults.openai_api_key,
        tavily_api_key=tavily_key,
        default_ects_tolerance=cfg_in.ects_tolerance,
        max_combination_size=cfg_in.max_combination_size,
        top_k_matches=cfg_in.top_k_matches,
        similarity_green_threshold=cfg_in.similarity_green_threshold,
        restrict_to_official_domain=cfg_in.restrict_to_official_domain,
        max_search_results=env_defaults.max_search_results,
        max_text_characters_for_llm=cfg_in.max_scraped_chars,
    )
    client = create_llm_client(prov, raw_key, base_url=settings.ollama_base_url if prov == "ollama" else None)
    return settings, client


def _load_universities_geojson_raw() -> dict[str, Any]:
    if not UNIVERSITIES_GEOJSON.exists():
        return {"type": "FeatureCollection", "name": "european_partner_universities", "features": []}
    return json.loads(UNIVERSITIES_GEOJSON.read_text(encoding="utf-8"))


def _match_catalog_for_feature(props: dict[str, Any], catalogs: List[UniversityCatalog]) -> Optional[UniversityCatalog]:
    dom = (props.get("official_domain") or "").lower().strip()
    name = (props.get("university_name") or "").lower().strip()
    uid = (props.get("id") or "").lower().strip()
    prof = get_university_profile(name) if name else None

    for cat in catalogs:
        cat_dom = (cat.official_domain or "").lower().strip()
        cat_name = (cat.university_name or "").lower().strip()
        if dom and cat_dom == dom:
            return cat
        if name and (cat_name == name or name in cat_name or cat_name in name):
            return cat
        if prof and any(a.lower() == cat_name for a in prof.aliases):
            return cat
        if uid and uid in cat_dom.split("."):
            return cat
    return None


def _find_university_coords(name: str, domain: str = "") -> Optional[List[float]]:
    """Look up [lon, lat] for a university from data/universities.geojson."""
    if not name and not domain:
        return None
    geo = _load_universities_geojson_raw()
    norm_name = (name or "").lower().strip()
    norm_dom = (domain or "").lower().strip()
    prof = get_university_profile(name) if name else None
    prof_dom = prof.official_domain.lower() if prof else ""
    prof_name = prof.university_name.lower() if prof else ""

    for feat in geo.get("features", []):
        props = feat.get("properties") or {}
        f_dom = (props.get("official_domain") or "").lower().strip()
        f_name = (props.get("university_name") or "").lower().strip()
        if (norm_dom and f_dom == norm_dom) or (prof_dom and f_dom == prof_dom):
            return feat.get("geometry", {}).get("coordinates")
        if (norm_name and (norm_name == f_name or norm_name in f_name or f_name in norm_name)) or (
            prof_name and prof_name == f_name
        ):
            return feat.get("geometry", {}).get("coordinates")
    return None


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r_earth * math.asin(math.sqrt(a)), 1)


def _great_circle_arc_coords(lon1: float, lat1: float, lon2: float, lat2: float, steps: int = 24) -> List[List[float]]:
    """Interpolate a smooth curved arc on a 2D map between Home and Host coordinates."""
    coords: List[List[float]] = []
    dx = lon2 - lon1
    dy = lat2 - lat1
    dist = math.hypot(dx, dy) or 1.0
    # Slight northward cartographic arc offset proportional to distance
    offset_scale = min(3.5, dist * 0.12)
    nx, ny = -dy / dist, dx / dist
    if ny < 0:
        nx, ny = -nx, -ny
    for i in range(steps + 1):
        t = i / steps
        arc = math.sin(math.pi * t) * offset_scale
        coords.append([round(lon1 + dx * t + nx * arc, 5), round(lat1 + dy * t + ny * arc, 5)])
    return coords


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_index() -> Response:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend web/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/config/defaults")
def get_config_defaults() -> dict[str, Any]:
    s = get_default_settings()
    return {
        "provider": s.provider,
        "chat_model": s.chat_model,
        "embedding_model": s.embedding_model,
        "ollama_base_url": s.ollama_base_url,
        "ects_tolerance": s.default_ects_tolerance,
        "max_combination_size": s.max_combination_size,
        "max_selectable_home_courses": MAX_SELECTABLE_HOME_COURSES,
        "top_k_matches": s.top_k_matches,
        "similarity_green_threshold": s.similarity_green_threshold,
        "restrict_to_official_domain": s.restrict_to_official_domain,
        "max_scraped_chars": s.max_text_characters_for_llm,
        "has_server_openai_key": is_valid_api_key(s.openai_api_key),
        "has_server_gemini_key": is_valid_api_key(s.gemini_api_key),
        "has_server_tavily_key": is_valid_api_key(s.tavily_api_key),
        "test_pdf_available": TEST_STUDY_PLAN_PDF.exists(),
        "test_pdf_name": TEST_STUDY_PLAN_PDF.name if TEST_STUDY_PLAN_PDF.exists() else None,
    }


@app.get("/api/geo/universities.geojson")
def get_universities_geojson() -> JSONResponse:
    """Serve live RFC 7946 GeoJSON merging data/universities.geojson with data/catalogs/ & registry."""
    geo = _load_universities_geojson_raw()
    catalogs = list_available_catalogs()

    enriched_features: list[dict[str, Any]] = []
    for feat in geo.get("features", []):
        props = dict(feat.get("properties") or {})
        cat = _match_catalog_for_feature(props, catalogs)
        prof = get_university_profile(props.get("university_name", "")) or get_university_profile(
            props.get("official_domain", "")
        )
        dom = props.get("official_domain") or (prof.official_domain if prof else "")
        _, credits_terms, _ = get_country_metadata_for_domain(dom)

        if cat and cat.courses:
            verified_cnt = sum(
                1
                for c in cat.courses
                if getattr(c, "syllabus_source", None) in ("scraped_live", "web_search_verified", "migrated_verified", "manual_input")
            )
            props["cached"] = True
            props["cached_courses"] = len(cat.courses)
            props["verified_courses"] = verified_cnt
            props["catalog_source"] = cat.source
            props["catalog_field"] = cat.department_or_field
            props["harvested_at"] = cat.harvested_at
            props["sample_courses"] = [f"{c.course_name} ({c.ects} ECTS)" for c in cat.courses[:6]]
        else:
            props["cached"] = False
            props["cached_courses"] = 0
            props["verified_courses"] = 0
            props["catalog_source"] = None
            props["catalog_field"] = ""
            props["sample_courses"] = []

        props["portal_url"] = (prof.catalog_portal_url if prof else None) or (f"https://{dom}" if dom else "")
        props["credit_terminology"] = credits_terms[:2]
        enriched_features.append(
            {
                "type": "Feature",
                "geometry": feat.get("geometry"),
                "properties": props,
            }
        )

    return JSONResponse(
        content={
            "type": "FeatureCollection",
            "name": "european_partner_universities_live",
            "features": enriched_features,
        },
        media_type="application/geo+json",
    )


@app.get("/api/geo/countries.geojson")
def get_countries_summary_geojson() -> JSONResponse:
    """Serve country-level cartographic aggregation centroids (Proportional Diagram overlay)."""
    uni_fc = json.loads(get_universities_geojson().body.decode("utf-8"))
    by_country: dict[str, dict[str, Any]] = {}
    for feat in uni_fc.get("features", []):
        props = feat.get("properties") or {}
        coords = feat.get("geometry", {}).get("coordinates") or []
        country = props.get("country") or "Other"
        if len(coords) != 2:
            continue
        entry = by_country.setdefault(
            country,
            {
                "country": country,
                "country_code": props.get("country_code", ""),
                "university_count": 0,
                "cached_universities": 0,
                "total_cached_courses": 0,
                "lons": [],
                "lats": [],
            },
        )
        entry["university_count"] += 1
        if props.get("cached"):
            entry["cached_universities"] += 1
            entry["total_cached_courses"] += int(props.get("cached_courses") or 0)
        entry["lons"].append(float(coords[0]))
        entry["lats"].append(float(coords[1]))

    features = []
    for country, data in sorted(by_country.items()):
        avg_lon = round(sum(data["lons"]) / len(data["lons"]), 4)
        avg_lat = round(sum(data["lats"]) / len(data["lats"]), 4)
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [avg_lon, avg_lat]},
                "properties": {
                    "country": country,
                    "country_code": data["country_code"],
                    "university_count": data["university_count"],
                    "cached_universities": data["cached_universities"],
                    "total_cached_courses": data["total_cached_courses"],
                },
            }
        )

    return JSONResponse(
        content={"type": "FeatureCollection", "name": "europe_country_erasmus_summary", "features": features},
        media_type="application/geo+json",
    )


@app.get("/api/geo/geocode")
def geocode_university(q: str = Query(..., min_length=2)) -> dict[str, Any]:
    """Search a university geographically via local GeoJSON + OpenStreetMap Nominatim REST service."""
    query = q.strip()
    low_q = query.lower()
    local_matches: list[dict[str, Any]] = []

    geo = _load_universities_geojson_raw()
    for feat in geo.get("features", []):
        props = feat.get("properties") or {}
        coords = feat.get("geometry", {}).get("coordinates") or []
        hay = " ".join(
            str(props.get(k, "")).lower() for k in ("university_name", "city", "country", "official_domain", "id")
        )
        if low_q in hay and len(coords) == 2:
            local_matches.append(
                {
                    "source": "local_geojson",
                    "display_name": f"{props.get('university_name')} ({props.get('city')}, {props.get('country')})",
                    "university_name": props.get("university_name"),
                    "city": props.get("city", ""),
                    "country": props.get("country", ""),
                    "official_domain": props.get("official_domain", ""),
                    "lon": coords[0],
                    "lat": coords[1],
                }
            )

    remote_matches: list[dict[str, Any]] = []
    try:
        headers = {"User-Agent": "ErasmusGeoWebApp/1.0 (KGM-GW Academic Project)"}
        params = {
            "q": query,
            "format": "jsonv2",
            "limit": 5,
            "addressdetails": 1,
        }
        with httpx.Client(timeout=6.0, headers=headers) as client:
            resp = client.get("https://nominatim.openstreetmap.org/search", params=params)
            if resp.status_code == 200:
                for item in resp.json():
                    addr = item.get("address") or {}
                    title = (item.get("name") or item.get("display_name", "").split(",")[0]).strip()
                    prof = get_university_profile(title) or get_university_profile(query)
                    dom = prof.official_domain if prof else (detect_university_domain(title) or "")
                    remote_matches.append(
                        {
                            "source": "nominatim_osm",
                            "display_name": item.get("display_name", title),
                            "university_name": prof.university_name if prof else title,
                            "city": addr.get("city") or addr.get("town") or addr.get("village") or "",
                            "country": addr.get("country", ""),
                            "official_domain": dom,
                            "lon": float(item["lon"]),
                            "lat": float(item["lat"]),
                        }
                    )
    except Exception as exc:
        logger.info("Nominatim lookup unavailable (%s); returning local matches.", exc)

    return {"query": query, "results": [*local_matches[:3], *remote_matches[:5]]}


@app.post("/api/geo/universities")
def save_university_point(req: SaveUniversityPointRequest) -> dict[str, Any]:
    """Persist a custom/geocoded university coordinates into data/universities.geojson."""
    geo = _load_universities_geojson_raw()
    slug = re.sub(r"[^a-z0-9]+", "-", req.university_name.lower().strip()).strip("-")
    dom = req.official_domain.strip().lower() or (detect_university_domain(req.university_name) or "")
    features = geo.get("features", [])
    updated = False
    for feat in features:
        props = feat.get("properties") or {}
        if props.get("university_name", "").lower().strip() == req.university_name.lower().strip():
            feat["geometry"] = {"type": "Point", "coordinates": [round(req.lon, 5), round(req.lat, 5)]}
            props.update(
                {
                    "city": req.city.strip() or props.get("city", ""),
                    "country": req.country.strip() or props.get("country", ""),
                    "official_domain": dom or props.get("official_domain", ""),
                }
            )
            updated = True
            break

    if not updated:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(req.lon, 5), round(req.lat, 5)]},
                "properties": {
                    "id": slug,
                    "university_name": req.university_name.strip(),
                    "city": req.city.strip(),
                    "country": req.country.strip(),
                    "official_domain": dom,
                },
            }
        )
    geo["features"] = features
    UNIVERSITIES_GEOJSON.write_text(json.dumps(geo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"status": "saved", "id": slug, "university_name": req.university_name.strip(), "official_domain": dom}


@app.get("/api/catalogs")
def api_list_catalogs() -> dict[str, Any]:
    cats = list_available_catalogs()
    return {
        "catalogs": [
            {
                "university_name": c.university_name,
                "official_domain": c.official_domain,
                "department_or_field": c.department_or_field,
                "source": c.source,
                "harvested_at": c.harvested_at,
                "courses": [hc.model_copy(update={"embedding": None}).model_dump() for hc in c.courses],
            }
            for c in cats
        ]
    }


@app.post("/api/catalogs/manual-course")
def api_save_manual_host_course(req: ManualHostCourseSaveRequest) -> dict[str, Any]:
    """Save or update a manually edited Host course into the university's local catalog."""
    course = req.course.model_copy(
        update={
            "embedding": None,
            "university": req.university_name.strip(),
            "status": "success",
            "status_message": "Manually added/updated via Web GIS",
            "syllabus_source": "manual_input",
        }
    )
    if req.persist_to_catalog:
        existing = get_cached_catalog(req.university_name.strip(), field=req.study_field)
        prof = get_university_profile(req.university_name.strip())
        eff_dom = (req.official_domain.strip() or (prof.official_domain if prof else "") or "manual.local").lower()
        cat = existing or UniversityCatalog(
            university_name=req.university_name.strip(),
            official_domain=eff_dom,
            department_or_field=req.study_field.strip() or "Computer Science / Informatics",
            source="manual",
            courses=[],
        )
        cat.courses = [c for c in cat.courses if c.course_name.lower() != course.course_name.lower()] + [course]
        save_catalog(cat)
    return {"status": "saved", "course": course.model_dump()}


@app.post("/api/study-plan/load-test")
def api_load_test_study_plan() -> dict[str, Any]:
    if not TEST_STUDY_PLAN_PDF.exists():
        raise HTTPException(status_code=404, detail=f"Test PDF not found: {TEST_STUDY_PLAN_PDF.name}")
    defaults = get_default_settings()
    prov = defaults.provider
    raw_key = defaults.gemini_api_key if prov == "gemini" else defaults.openai_api_key
    client = create_llm_client(prov, raw_key or "local-key", base_url=defaults.ollama_base_url if prov == "ollama" else None) if (prov == "ollama" or is_valid_api_key(raw_key)) else None
    courses = ingest_study_plan_pdf(pdf_source=TEST_STUDY_PLAN_PDF, openai_client=client, settings=defaults)
    default_home_uni = "Università degli Studi di Catania"
    hydrate_home_courses_from_cache(courses, default_home_uni)
    inferred_field = infer_study_field_from_courses(courses)
    preselected_names = {
        "deep learning: core models and methods",
        "natural language processing",
    }
    return {
        "pdf_source_name": TEST_STUDY_PLAN_PDF.name,
        "home_university_default": default_home_uni,
        "inferred_field": inferred_field,
        "courses": [
            {
                **c.model_copy(update={"embedding": None}).model_dump(),
                "selected": c.course_name.lower().strip() in preselected_names,
            }
            for c in courses
        ],
    }


@app.post("/api/study-plan/hydrate-home")
def api_hydrate_home_syllabi(req: HydrateHomeRequest) -> dict[str, Any]:
    """Hydrate missing Home course syllabi from local disk cache."""
    courses = [c.model_copy(update={"embedding": None}) for c in req.home_courses]
    hydrated = hydrate_home_courses_from_cache(courses, req.home_university.strip())
    return {
        "hydrated": hydrated,
        "courses": [c.model_dump() for c in courses],
    }


@app.post("/api/study-plan/upload")
def api_upload_study_plan(
    file: UploadFile = File(...),
    provider: str = Form("openai"),
    api_key: str = Form(""),
    chat_model: str = Form(""),
    ollama_base_url: str = Form("http://localhost:11434/v1"),
) -> dict[str, Any]:
    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    cfg_payload = AIConfigPayload(
        provider=provider,
        api_key=api_key,
        chat_model=chat_model,
        ollama_base_url=ollama_base_url,
    )
    settings, client = _resolve_runtime_settings(cfg_payload)
    courses = ingest_study_plan_pdf(pdf_source=raw_bytes, openai_client=client, settings=settings)
    inferred_field = infer_study_field_from_courses(courses)
    return {
        "pdf_source_name": file.filename or "study_plan.pdf",
        "inferred_field": inferred_field,
        "courses": [
            {
                **c.model_copy(update={"embedding": None}).model_dump(),
                "selected": idx < MAX_SELECTABLE_HOME_COURSES,
            }
            for idx, c in enumerate(courses)
        ],
    }


@app.post("/api/syllabus/extract-text")
def api_extract_syllabus_file(file: UploadFile = File(...)) -> dict[str, str]:
    raw_bytes = file.file.read()
    name = (file.filename or "syllabus.txt").lower()
    if name.endswith(".pdf"):
        text = extract_raw_text_from_pdf(raw_bytes)
    else:
        text = raw_bytes.decode("utf-8", errors="ignore")
    cleaned = text.replace("\x00", "").replace("\ufffd", "").strip()
    return {"filename": file.filename or "syllabus", "text": cleaned}


@app.post("/api/correlate")
def api_run_correlation(req: CorrelateRequest) -> dict[str, Any]:
    """Run the shared 4-step Erasmus pipeline and build GeoJSON flow data."""
    if not req.home_courses:
        raise HTTPException(status_code=400, detail="Select at least one Home course.")
    if len(req.home_courses) > MAX_SELECTABLE_HOME_COURSES:
        raise HTTPException(
            status_code=400,
            detail=f"Select at most {MAX_SELECTABLE_HOME_COURSES} Home courses per run.",
        )
    if not req.target_university.strip():
        raise HTTPException(status_code=400, detail="Specify a target Host university.")

    settings, client = _resolve_runtime_settings(req.config)
    home_uni = req.home_university.strip()
    home_prof = get_university_profile(home_uni) if home_uni else None
    home_domain = req.home_domain_override.strip() or (
        home_prof.official_domain if home_prof else (detect_university_domain(home_uni) if home_uni else None)
    )
    target_uni = req.target_university.strip()

    try:
        pipe_res = run_correlation_pipeline(
            home_courses=req.home_courses,
            target_university=target_uni,
            openai_client=client,
            settings=settings,
            home_university=home_uni,
            home_study_field=req.home_study_field.strip(),
            home_domain=home_domain,
            enrich_home_live=req.enrich_home_live,
            force_refresh_home=req.force_refresh_home,
            study_field=req.study_field.strip(),
            target_domain=req.target_domain_override.strip() or None,
            force_refresh_catalog=req.force_refresh_catalog,
            manual_host_courses=req.manual_host_courses,
            manual_host_only=req.manual_host_only,
            enable_llm_reranker=req.config.enable_llm_reranker,
            log_dir=DEFAULT_LOGS_DIR,
            embed_fn=embed_courses,
        )
    except EmptyHostPoolError as empty_err:
        tail = " | ".join(empty_err.trace_lines[-4:]) if empty_err.trace_lines else ""
        msg = f"{empty_err} ({tail})" if tail else str(empty_err)
        raise HTTPException(status_code=422, detail=msg) from empty_err

    clean_report = strip_report_embeddings(pipe_res.report)
    clean_home = [c.model_copy(update={"embedding": None}).model_dump() for c in pipe_res.home_courses]
    clean_host_pool = [h.model_copy(update={"embedding": None}).model_dump() for h in pipe_res.host_pool]
    catalog_domain_used = pipe_res.resolved_domain
    catalog_source_used = pipe_res.catalog_source
    discovered_portals = pipe_res.portal_urls
    trace_lines = pipe_res.trace_lines

    # Spatial corridor GeoJSON for Web Map flow visualization & export
    resolved_home_coords = req.home_coords or _find_university_coords(home_uni, home_domain or "")
    resolved_host_coords = req.host_coords or _find_university_coords(target_uni, catalog_domain_used)
    mobility_features: list[dict[str, Any]] = []
    distance_km: Optional[float] = None
    avg_pct = round(clean_report.average_similarity * 100.0, 1)

    if resolved_home_coords and len(resolved_home_coords) == 2:
        mobility_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": resolved_home_coords},
                "properties": {
                    "role": "home",
                    "university_name": home_uni or "Home University",
                    "official_domain": home_domain or "",
                    "ects": clean_report.total_home_ects,
                },
            }
        )
    if resolved_host_coords and len(resolved_host_coords) == 2:
        mobility_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": resolved_host_coords},
                "properties": {
                    "role": "host",
                    "university_name": target_uni,
                    "official_domain": catalog_domain_used,
                    "matched_courses": clean_report.matched_courses_count,
                    "total_courses": clean_report.total_home_courses,
                    "average_similarity_pct": avg_pct,
                    "matched_ects": clean_report.total_matched_host_ects,
                },
            }
        )
    if (
        resolved_home_coords
        and resolved_host_coords
        and len(resolved_home_coords) == 2
        and len(resolved_host_coords) == 2
    ):
        distance_km = _haversine_km(
            resolved_home_coords[0],
            resolved_home_coords[1],
            resolved_host_coords[0],
            resolved_host_coords[1],
        )
        arc_coords = _great_circle_arc_coords(
            resolved_home_coords[0],
            resolved_home_coords[1],
            resolved_host_coords[0],
            resolved_host_coords[1],
        )
        mobility_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": arc_coords},
                "properties": {
                    "role": "mobility_flow",
                    "from": home_uni or "Home University",
                    "to": target_uni,
                    "distance_km": distance_km,
                    "average_similarity_pct": avg_pct,
                    "matched_courses": clean_report.matched_courses_count,
                    "total_courses": clean_report.total_home_courses,
                    "total_home_ects": clean_report.total_home_ects,
                    "total_matched_host_ects": clean_report.total_matched_host_ects,
                },
            }
        )

    mobility_geojson = {
        "type": "FeatureCollection",
        "name": "erasmus_mobility_corridor",
        "features": mobility_features,
    }

    return {
        "report": clean_report.model_dump(),
        "evaluated_home_courses": clean_home,
        "host_pool": clean_host_pool,
        "catalog_source": catalog_source_used,
        "resolved_domain": catalog_domain_used,
        "portal_urls": discovered_portals,
        "trace_lines": trace_lines,
        "distance_km": distance_km,
        "mobility_geojson": mobility_geojson,
    }


@app.post("/api/export/pdf")
def api_export_learning_agreement_pdf(req: ExportPDFRequest) -> Response:
    pdf_bytes = generate_learning_agreement_pdf(
        report=req.report,
        student_name=req.student_name.strip() or "Student Candidate",
        sending_institution=req.sending_institution.strip() or "Home University",
        academic_year=req.academic_year.strip() or "2025/2026",
    )
    safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", req.report.target_university).strip("_") or "Erasmus"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="Learning_Agreement_{safe_slug}.pdf"'},
    )


@app.get("/api/logs/latest")
def api_get_latest_log() -> Response:
    """Return the most recent persistent pipeline run log (`logs/latest_run.log`)."""
    latest_path = DEFAULT_LOGS_DIR / "latest_run.log"
    if not latest_path.exists():
        return Response(
            content="No pipeline run log recorded yet. Run a correlation first.\n",
            media_type="text/plain; charset=utf-8",
        )
    return Response(
        content=latest_path.read_text(encoding="utf-8"),
        media_type="text/plain; charset=utf-8",
    )
