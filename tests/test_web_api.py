"""Offline integration tests for the GeoWeb FastAPI + Leaflet backend (`web_api.py`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import web_api
from src.models import HomeCourse, HostCourse

client = TestClient(web_api.app)


def test_web_index_and_config_defaults() -> None:
    """Verify landing HTML and config defaults endpoint."""
    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "erasmus-map" in res_html.text
    assert "leaflet" in res_html.text.lower()

    res_cfg = client.get("/api/config/defaults")
    assert res_cfg.status_code == 200
    data = res_cfg.json()
    assert "provider" in data
    assert "ects_tolerance" in data


def test_geojson_universities_and_countries_endpoints() -> None:
    """Verify RFC 7946 GeoJSON endpoints enrich registry universities with cached catalog status."""
    res_uni = client.get("/api/geo/universities.geojson")
    assert res_uni.status_code == 200
    fc = res_uni.json()
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) >= 35

    zcu = next(f for f in fc["features"] if f["properties"]["official_domain"] == "zcu.cz")
    assert zcu["geometry"]["type"] == "Point"
    assert len(zcu["geometry"]["coordinates"]) == 2
    assert isinstance(zcu["properties"]["cached"], bool)
    assert isinstance(zcu["properties"]["cached_courses"], int)

    res_ctry = client.get("/api/geo/countries.geojson")
    assert res_ctry.status_code == 200
    c_fc = res_ctry.json()
    assert c_fc["type"] == "FeatureCollection"
    assert any(f["properties"]["country"] == "Czech Republic" for f in c_fc["features"])


def test_geocode_local_fallback_offline() -> None:
    """Verify local GeoJSON lookup works cleanly even when Nominatim is unreachable offline."""
    with patch("web_api.httpx.Client", side_effect=RuntimeError("offline")):
        res = client.get("/api/geo/geocode", params={"q": "Porto"})
    assert res.status_code == 200
    body = res.json()
    assert any("Porto" in item["university_name"] for item in body["results"])


def test_correlate_pipeline_with_manual_host_and_pdf_export() -> None:
    """Run full /api/correlate end-to-end offline (manual Host courses + embeddings + LLM Judge) and export PDF."""
    home_c = HomeCourse(
        course_name="Natural Language Processing",
        ects=6,
        learning_outcomes="Transformers, BERT, tokenization, language modeling, parsing.",
        syllabus_source="manual_input",
    )
    host_c = HostCourse(
        course_name="KIV/ANLP - Advanced Natural Language Processing",
        ects=6,
        learning_outcomes="Neural language models, transformers, BERT, semantic parsing.",
        source_url="https://portal.zcu.cz/ects/predmet/ANLP",
        university="University of West Bohemia in Pilsen",
        status="success",
        syllabus_source="manual_input",
    )

    def fake_embed(courses, **kwargs):
        for c in courses:
            c.embedding = [1.0, 0.0, 0.0]

    def fake_rerank(*, response_format, **kwargs):
        return response_format(
            judgments=[
                {
                    "candidate_index": 0,
                    "equivalence_score": 94,
                    "reasoning": "Direct overlap covering transformers, BERT, and neural NLP parsing.",
                }
            ]
        )

    payload = {
        "config": {
            "provider": "ollama",
            "ects_tolerance": 9,
            "max_combination_size": 2,
            "top_k_matches": 3,
            "enable_llm_reranker": True,
        },
        "home_courses": [home_c.model_dump()],
        "home_university": "Università degli Studi di Catania",
        "enrich_home_live": False,
        "target_university": "University of West Bohemia in Pilsen",
        "manual_host_courses": [host_c.model_dump()],
        "manual_host_only": True,
    }

    with (
        patch("web_api.embed_courses", side_effect=fake_embed),
        patch("src.matcher.parse_structured_output", side_effect=fake_rerank),
    ):
        res = client.post("/api/correlate", json=payload)

    assert res.status_code == 200, res.text
    out = res.json()
    rep = out["report"]
    assert rep["matched_courses_count"] == 1
    assert out["catalog_source"] == "manual"
    assert out["distance_km"] and out["distance_km"] > 1000
    corridor = out["mobility_geojson"]
    assert corridor["type"] == "FeatureCollection"
    assert any(f["geometry"]["type"] == "LineString" for f in corridor["features"])

    pdf_res = client.post(
        "/api/export/pdf",
        json={
            "report": rep,
            "student_name": "Daniele Barbagallo",
            "sending_institution": "Università degli Studi di Catania",
            "academic_year": "2025/2026",
        },
    )
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF")


def test_syllabus_text_extract_and_catalog_manual_save(tmp_path: Path) -> None:
    """Verify multipart .txt syllabus extraction endpoint and /api/catalogs listing."""
    ext_res = client.post(
        "/api/syllabus/extract-text",
        files={"file": ("nlp.txt", b"Neural network architectures, BERT, self-attention.\x00", "text/plain")},
    )
    assert ext_res.status_code == 200
    assert "Neural network architectures" in ext_res.json()["text"]
    assert "\x00" not in ext_res.json()["text"]

    cat_res = client.get("/api/catalogs")
    assert cat_res.status_code == 200
    assert isinstance(cat_res.json()["catalogs"], list)


def test_hydrate_home_syllabi_endpoint(tmp_path: Path) -> None:
    """Verify /api/study-plan/hydrate-home populates cached Home syllabi without LLM calls."""
    from src.ingestion import save_home_syllabi_to_cache

    saved_c = HomeCourse(
        course_name="Natural Language Processing",
        ects=6,
        learning_outcomes="Transformers, BERT, tokenization, parsing.",
        source_url="https://syllabus.unict.it/nlp",
        syllabus_source="scraped_live",
    )
    save_home_syllabi_to_cache([saved_c], "Test Home Uni", cache_dir=tmp_path)

    bare = HomeCourse(course_name="Natural Language Processing", ects=6, learning_outcomes="")
    with patch("web_api.hydrate_home_courses_from_cache", side_effect=lambda cs, u: __import__("src.ingestion", fromlist=["hydrate_home_courses_from_cache"]).hydrate_home_courses_from_cache(cs, u, cache_dir=tmp_path)):
        res = client.post(
            "/api/study-plan/hydrate-home",
            json={"home_university": "Test Home Uni", "home_courses": [bare.model_dump()]},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["hydrated"] == 1
    assert "Transformers" in body["courses"][0]["learning_outcomes"]
