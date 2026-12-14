"""Streamlit Frontend Application for the Erasmus Automated Syllabus Correlation System.

Provides an interactive interface for uploading study plan PDFs, selecting courses,
resolving host university catalogs (Cache-Aside + AI Grounded Discovery),
running semantic & ECTS subset-sum matching, and exporting official Learning Agreements.
"""

from __future__ import annotations

import html
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import httpx
import pandas as pd
import streamlit as st

from src.catalog_harvester import (
    get_cached_catalog,
    list_available_catalogs,
    save_catalog,
    UniversityCatalog,
)
from src.config import (
    MAX_SELECTABLE_HOME_COURSES,
    PipelineSettings,
    create_llm_client,
    get_default_settings,
    get_embedding_dimension,
    is_valid_api_key,
)
from src.exporter import generate_learning_agreement_pdf
from src.ingestion import (
    extract_raw_text_from_pdf,
    hydrate_home_courses_from_cache,
    infer_study_field_from_courses,
    ingest_study_plan_pdf,
    save_home_syllabi_to_cache,
)
from src.matcher import _is_thin_overview_syllabus
from src.models import ErasmusCorrelationReport, HomeCourse, HostCourse
from src.pipeline import (
    DEFAULT_LOGS_DIR,
    EmptyHostPoolError,
    PipelineStageError,
    run_correlation_pipeline,
    strip_report_embeddings,
)
from src.registry import get_university_profile
from src.scraper import detect_university_domain

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("app")

st.set_page_config(
    page_title="Erasmus Syllabus Correlation System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: var(--text-color, #FFFFFF);
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .candidate-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.1rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .candidate-card-best {
        background: #F0FDF4;
        border: 1px solid #86EFAC;
        border-radius: 8px;
        padding: 1.1rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 2px 4px rgba(34,197,94,0.1);
    }
    .badge-single {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-pair {
        background-color: #F3E8FF;
        color: #6B21A8;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-ects {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .home-header {
        margin-bottom: 10px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
    }
    .home-title {
        font-size: 1.12rem;
        font-weight: 700;
        line-height: 1.3;
        margin-bottom: 6px;
    }
    .home-meta {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        font-size: 0.8rem;
    }
    .pill-muted {
        background: rgba(148, 163, 184, 0.16);
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .pill-ects {
        background: rgba(245, 158, 11, 0.16);
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .pill-bundle {
        background: rgba(168, 85, 247, 0.16);
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .pill-warn {
        background: rgba(234, 179, 8, 0.18);
        padding: 1px 6px;
        border-radius: 8px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .match-subcard {
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.26);
        border-radius: 8px;
        padding: 9px 11px;
        margin: 8px 0;
    }
    .match-subcard-best {
        background: rgba(34, 197, 94, 0.08);
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-left: 4px solid #22C55E;
    }
    .match-subcard-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 6px;
    }
    .match-rank-score {
        font-size: 0.92rem;
        font-weight: 700;
    }
    .match-meta-pills {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 5px;
    }
    .host-item {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 10px;
        padding: 4px 0;
        font-size: 0.86rem;
        line-height: 1.35;
        border-top: 1px dashed rgba(148, 163, 184, 0.22);
    }
    .host-item.first {
        border-top: none;
        padding-top: 2px;
    }
    .host-name-wrap {
        flex: 1 1 auto;
        min-width: 0;
    }
    .host-link {
        flex: 0 0 auto;
        white-space: nowrap;
        font-size: 0.8rem;
        text-decoration: none;
    }
    .llm-note-details {
        margin-top: 7px;
        padding-top: 6px;
        border-top: 1px solid rgba(148, 163, 184, 0.22);
    }
    .llm-note-summary {
        cursor: pointer;
        font-size: 0.79rem;
        font-weight: 600;
        opacity: 0.82;
        user-select: none;
    }
    .llm-note-body {
        margin-top: 5px;
        font-size: 0.79rem;
        line-height: 1.4;
        opacity: 0.9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _clean_display_text(text: str | None) -> str:
    """Strip broken null/replacement glyphs and escape HTML for safe rendering."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "").replace("\ufffd", "").strip()
    return html.escape(cleaned, quote=True)


def _compact_llm_note(rationale: str | None, max_chars: int = 160) -> str:
    """Extract a short, clean single-note sentence from Stage-2 LLM rationale."""
    if not rationale:
        return ""
    note = rationale.split(" (LLM Judge:", 1)[0].replace("\x00", "").replace("\ufffd", "").strip()
    if len(note) > max_chars:
        cut = note[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
        note = f"{cut}…"
    return html.escape(note, quote=True)


def _read_uploaded_syllabus_text(uploaded_file: Any) -> str:
    """Extract clean text from an uploaded .txt, .md, or .pdf syllabus file."""
    if uploaded_file is None:
        return ""
    raw_bytes = uploaded_file.getvalue()
    if uploaded_file.name.lower().endswith(".pdf"):
        text = extract_raw_text_from_pdf(raw_bytes)
    else:
        text = raw_bytes.decode("utf-8", errors="ignore")
    return text.replace("\x00", "").replace("\ufffd", "").strip()


def initialize_session_state() -> None:
    """Initialize persistent Streamlit session state keys."""
    defaults = {
        "correlation_report": None,
        "home_courses": [],
        "host_courses_pool": [],
        "manual_host_courses": [],
        "last_uploaded_pdf_hash": None,
        "pdf_source_name": None,
        "home_university_input": "",
        "target_university_input": "",
        "last_catalog_preset": "— Custom / Type University Name —",
        "target_field_input": "",
        "student_name_input": "",
        "academic_year_input": "2025/2026",
        "debug_run_log": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _build_debug_run_log(
    *,
    provider: str,
    chat_model: str,
    embedding_model: str,
    ects_tolerance: int,
    max_combo_size: int,
    home_uni: str,
    home_domain: str | None,
    target_uni: str,
    target_domain: str,
    study_field: str,
    force_refresh: bool,
    trace_lines: List[str],
    home_courses: List[HomeCourse],
    host_pool: List[HostCourse],
    portal_urls: List[str],
    catalog_source: str,
    resolved_domain: str,
    report: ErasmusCorrelationReport | None = None,
) -> str:
    """Format a copy-pasteable plain-text debug summary with all syllabus links and trace info."""
    lines: List[str] = [
        "=== ERASMUS CORRELATION DEBUG LOG ===",
        f"Timestamp: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Provider: {provider} | Chat Model: {chat_model} | Embeddings: {embedding_model}",
        f"Constraints: Study Plan ECTS +/-{ects_tolerance} | Max Bundle: {max_combo_size}",
        f"Home: {home_uni or 'N/A'} (domain={home_domain or 'N/A'})",
        f"Host: {target_uni} (override_domain={target_domain or 'auto'}, resolved_domain={resolved_domain or 'N/A'}, field={study_field or 'N/A'}, force_refresh={force_refresh})",
        f"Catalog Source: {catalog_source or 'N/A'} | Total Host Resources: {len(host_pool)}",
        "",
        "--- EXECUTION TRACE ---",
    ]
    lines.extend(trace_lines or ["(no trace recorded)"])

    lines.append("")
    lines.append(f"--- HOME COURSES ({len(home_courses)}) ---")
    for idx, c in enumerate(home_courses, start=1):
        out_len = len((c.learning_outcomes or "").strip())
        src_tag = getattr(c, "syllabus_source", "unknown")
        url = getattr(c, "source_url", "") or "N/A"
        lines.append(f"[{idx}] {c.course_name} ({c.ects} ECTS, code={c.course_code or 'N/A'}) | syllabus={src_tag} ({out_len} chars) | url={url}")

    if portal_urls:
        lines.append("")
        lines.append(f"--- VERIFIED PORTAL URLS ({len(portal_urls)}) ---")
        for pu in portal_urls:
            lines.append(f"- {pu}")

    lines.append("")
    lines.append(f"--- ALL HOST COURSES & SYLLABUS LINKS ({len(host_pool)}) ---")
    for idx, h in enumerate(host_pool, start=1):
        out_len = len((h.learning_outcomes or "").strip())
        url = h.source_url or "N/A"
        url_kind = "GOOGLE_SEARCH" if "google.com/search" in url else "DIRECT_URL"
        syl_src = getattr(h, "syllabus_source", None) or "unknown"
        lines.append(
            f"[{idx}] {h.course_name} ({h.ects} ECTS) | status={h.status} | syllabus={syl_src} | outcomes={out_len} chars | [{url_kind}] {url}"
        )

    if report and report.results:
        lines.append("")
        lines.append(f"--- MATCHING RESULTS ({report.matched_courses_count}/{report.total_home_courses} matched, avg={round(report.average_similarity * 100, 1)}%) ---")
        for r in report.results:
            hc = r.home_course
            if r.has_valid_match and r.top_matches:
                best = r.top_matches[0]
                matched_str = " + ".join(f"{m.course_name} ({m.ects} ECTS)" for m in best.host_courses)
                urls_str = " | ".join(m.source_url for m in best.host_courses)
                lines.append(
                    f"[OK] {hc.course_name} ({hc.ects} ECTS) => {matched_str} | sim={best.similarity_percentage}% | delta={best.ects_difference:+d} | urls={urls_str}"
                )
            else:
                lines.append(f"[NO MATCH] {hc.course_name} ({hc.ects} ECTS) => {r.diagnostic_note or 'No valid combination'}")

    lines.append("=== END DEBUG LOG ===")
    return "\n".join(lines)


initialize_session_state()
env_defaults = get_default_settings()

# ---------------------------------------------------------
# SIDEBAR: Configuration & Credentials
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ AI & Matching Setup")
    st.caption("Choose your AI provider and basic credit matching rules.")

    provider_options = ["OpenAI", "Local LLM (Ollama / Qwen)", "Google Gemini (AI Studio)"]
    default_prov_idx = 0 if env_defaults.provider == "openai" else (1 if env_defaults.provider in ("ollama", "local") else 2)

    provider_choice = st.radio(
        "AI Provider",
        options=provider_options,
        index=default_prov_idx,
        help="Primary active engine: OpenAI (native Web Search + embeddings). Ollama/Gemini kept only as legacy/offline options.",
    )

    is_gemini = "Gemini" in provider_choice
    is_local = "Local" in provider_choice or "Ollama" in provider_choice
    active_provider = "gemini" if is_gemini else ("local" if is_local else "openai")

    ollama_url = env_defaults.ollama_base_url

    if is_gemini:
        st.caption("ℹ️ *Legacy provider:* OpenAI is the primary maintained backend.")
        gemini_key_default = env_defaults.gemini_api_key or ""
        if not is_valid_api_key(gemini_key_default):
            gemini_key_default = ""
        active_api_key = st.text_input(
            "Google AI Studio API Key",
            value=gemini_key_default,
            type="password",
            placeholder="AIzaSy...",
        )
        gemini_models = ["gemini-2.5-flash", "gemini-2.5-pro"]
        env_g_model = os.getenv("GEMINI_MODEL", env_defaults.chat_model)
        if env_g_model not in gemini_models:
            gemini_models.insert(0, env_g_model)
        chat_model = st.selectbox(
            "Gemini Model",
            options=gemini_models,
            index=gemini_models.index(env_g_model) if env_g_model in gemini_models else 0,
        )
    elif is_local:
        ollama_url = st.text_input(
            "Ollama Endpoint",
            value=env_defaults.ollama_base_url,
        )
        active_api_key = "ollama"
        chat_model = st.text_input(
            "Local LLM Model",
            value=os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b"),
        )
        try:
            with httpx.Client(timeout=1.5) as check_client:
                r = check_client.get(ollama_url.replace("/v1", "/api/tags"))
                if r.status_code == 200:
                    installed = [m.get("name", "") for m in r.json().get("models", [])]
                    st.caption(f"🟢 *Ollama Online:* {len(installed)} models found")
                else:
                    st.caption("🟡 *Ollama running*, non-200 status.")
        except Exception:
            st.caption("ℹ️ *Local Ollama:* Start Ollama locally to inspect models.")
    else:
        openai_key_default = env_defaults.openai_api_key or ""
        if not is_valid_api_key(openai_key_default):
            openai_key_default = ""
        active_api_key = st.text_input(
            "OpenAI API Key",
            value=openai_key_default,
            type="password",
            placeholder="sk-...",
        )
        openai_models = ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini", "gpt-4o"]
        env_o_model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        if env_o_model not in openai_models:
            openai_models.insert(0, env_o_model)
        chat_model = st.selectbox(
            "OpenAI Model",
            options=openai_models,
            index=openai_models.index(env_o_model) if env_o_model in openai_models else 0,
        )

    st.divider()
    st.markdown("#### ⚖️ Credit Matching")

    ects_tolerance = st.slider(
        "Study Plan ECTS Tolerance (±)",
        min_value=0,
        max_value=24,
        value=min(24, max(0, env_defaults.default_ects_tolerance)),
        help="Maximum total ECTS deviation allowed across your entire selected study plan (default: ±9 ECTS).",
    )
    max_combo_size = st.slider(
        "Max Host Courses per Bundle",
        min_value=1,
        max_value=3,
        value=env_defaults.max_combination_size,
        help="1 = 1-to-1 only, 2 = combine up to 2 host courses to match ECTS.",
    )
    enable_llm_reranker = st.checkbox(
        "Enable Stage-2 LLM Academic Reranker",
        value=True,
        help="Re-evaluates top vector candidates with the AI chat model for genuine syllabus equivalence (~$0.002/course).",
    )

    with st.expander("🛠️ Advanced Settings", expanded=False):
        if is_gemini:
            gemini_emb_models = ["gemini-embedding-001", "embedding-001", "text-embedding-004", "gemini-embedding-2"]
            env_g_emb = os.getenv("GEMINI_EMBEDDING_MODEL", env_defaults.embedding_model)
            embedding_model = st.selectbox(
                "Embedding Model",
                options=gemini_emb_models,
                index=gemini_emb_models.index(env_g_emb) if env_g_emb in gemini_emb_models else 0,
            )
        elif is_local:
            embedding_model = st.text_input(
                "Local Embedding Model",
                value=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            )
        else:
            openai_emb = ["text-embedding-3-small", "text-embedding-3-large"]
            env_o_emb = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            embedding_model = st.selectbox(
                "Embedding Model",
                options=openai_emb,
                index=openai_emb.index(env_o_emb) if env_o_emb in openai_emb else 0,
            )

        top_k_matches = st.slider(
            "Top Matches per Course",
            min_value=1,
            max_value=10,
            value=env_defaults.top_k_matches,
        )
        similarity_green_threshold = st.slider(
            "High-Confidence Threshold (%)",
            min_value=50,
            max_value=95,
            value=int(env_defaults.similarity_green_threshold),
        )
        restrict_to_domain = st.checkbox(
            "Restrict to Official University Domain",
            value=env_defaults.restrict_to_official_domain,
        )
        enable_frontier_crawler = st.checkbox(
            "🕸️ Enable Selenium Domain/Subdomain Frontier Crawler",
            value=env_defaults.enable_frontier_crawler,
            help="Disabled by default. When enabled, runs a BFS domain/subdomain frontier crawler (e.g. Catania unict.it & Porto up.pt for NLP & Advanced Computer Graphics).",
        )

        tavily_key_default = env_defaults.tavily_api_key or ""
        if not is_valid_api_key(tavily_key_default):
            tavily_key_default = ""
        tavily_api_key = st.text_input(
            "Tavily Search API Key (Non-Gemini Fallback)",
            value=tavily_key_default,
            type="password",
            placeholder="tvly-...",
        )

        max_scraped_chars = st.slider(
            "Max Characters per Syllabus Page",
            min_value=5000,
            max_value=30000,
            value=env_defaults.max_text_characters_for_llm,
            step=1000,
            help="Maximum text length extracted from each official syllabus webpage for analysis.",
        )


# ---------------------------------------------------------
# CLIENT & PIPELINE SETTINGS INITIALIZATION
# ---------------------------------------------------------
clean_k = (active_api_key or "").strip()
has_valid_key = is_local or is_valid_api_key(clean_k)
client = None
custom_settings = None

if has_valid_key:
    try:
        client = create_llm_client(active_provider, clean_k, base_url=ollama_url if is_local else None)
        custom_settings = PipelineSettings(
            provider=active_provider,  # type: ignore[arg-type]
            chat_model=chat_model,
            embedding_model=embedding_model,
            embedding_dimension=get_embedding_dimension(embedding_model, active_provider),
            ollama_base_url=ollama_url,
            gemini_api_key=clean_k if is_gemini else env_defaults.gemini_api_key,
            openai_api_key=clean_k if not is_gemini and not is_local else env_defaults.openai_api_key,
            tavily_api_key=tavily_api_key.strip() if tavily_api_key else None,
            default_ects_tolerance=ects_tolerance,
            max_combination_size=max_combo_size,
            top_k_matches=top_k_matches,
            similarity_green_threshold=float(similarity_green_threshold),
            restrict_to_official_domain=restrict_to_domain,
            enable_frontier_crawler=enable_frontier_crawler,
            max_search_results=env_defaults.max_search_results,
            max_text_characters_for_llm=max_scraped_chars,
        )
    except Exception as exc:
        logger.warning("Could not pre-initialize LLM client: %s", exc)

# ---------------------------------------------------------
# MAIN CONTENT AREA - PROGRESSIVE STEP-BY-STEP WORKFLOW
# ---------------------------------------------------------
st.markdown('<div class="main-title">Erasmus Automated Syllabus Correlation System</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# STEP 1: PDF Study Plan Ingestion or Sample Plan
# ---------------------------------------------------------
st.markdown("### 1️⃣ Upload Your Study Plan")
st.caption("Upload your official university transcript of records (PDF) or click **Test** to load the saved study plan with Deep Learning and NLP pre-selected.")

col_up_left, col_up_right = st.columns([1.8, 1.2], gap="large")

with col_up_left:
    uploaded_pdf = st.file_uploader(
        "Upload your official university transcript or study plan (PDF):",
        type=["pdf"],
        help="Upload any university study plan PDF (cached automatically by MD5 content hash).",
    )

TEST_STUDY_PLAN_PDF = Path(__file__).resolve().parent / "Piano_Magistrale_Daniele_Barbagallo_1000015334.pdf"

with col_up_right:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("🧪 Test", use_container_width=True, help="Load Piano_Magistrale_Daniele_Barbagallo_1000015334.pdf and select Deep Learning & NLP."):
        if not TEST_STUDY_PLAN_PDF.exists():
            st.error(f"❌ Study plan PDF not found: {TEST_STUDY_PLAN_PDF.name}")
        else:
            with st.spinner("📄 Loading test study plan..."):
                try:
                    test_courses = ingest_study_plan_pdf(
                        pdf_source=TEST_STUDY_PLAN_PDF,
                        openai_client=client,
                        settings=custom_settings,
                    )
                    st.session_state.home_courses = test_courses
                    st.session_state.last_uploaded_pdf_hash = None
                    st.session_state.pdf_source_name = TEST_STUDY_PLAN_PDF.name
                    inferred_field = infer_study_field_from_courses(test_courses)
                    st.session_state.target_field_input = inferred_field
                    st.session_state["target_field_widget"] = inferred_field
                    st.session_state["home_field_widget"] = inferred_field
                    if not st.session_state.get("home_university_input"):
                        st.session_state.home_university_input = "Università degli Studi di Catania"
                    for idx, c in enumerate(test_courses):
                        low_name = c.course_name.lower().strip()
                        st.session_state[f"cb_{c.course_name}_{idx}"] = low_name in (
                            "deep learning: core models and methods",
                            "natural language processing",
                        )
                    st.session_state.correlation_report = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"❌ Error loading test study plan: {exc}")

if uploaded_pdf:
    pdf_bytes = uploaded_pdf.getvalue()
    pdf_hash = hash(pdf_bytes)
    if st.session_state.get("last_uploaded_pdf_hash") != pdf_hash:
        with st.spinner("📄 Processing PDF document..."):
            try:
                parsed_courses = ingest_study_plan_pdf(
                    pdf_source=pdf_bytes,
                    openai_client=client,
                    settings=custom_settings,
                )
                st.session_state.home_courses = parsed_courses
                st.session_state.last_uploaded_pdf_hash = pdf_hash
                st.session_state.pdf_source_name = uploaded_pdf.name
                inferred_field = infer_study_field_from_courses(parsed_courses)
                st.session_state.target_field_input = inferred_field
                st.session_state["target_field_widget"] = inferred_field
                st.session_state["home_field_widget"] = inferred_field
                for idx, c in enumerate(parsed_courses):
                    st.session_state[f"cb_{c.course_name}_{idx}"] = idx < MAX_SELECTABLE_HOME_COURSES
                st.session_state.correlation_report = None
                st.success(f"✅ Document processed successfully! Detected {len(parsed_courses)} courses.")
                st.rerun()
            except ValueError as val_err:
                provider_label = "Google AI Studio" if is_gemini else ("Ollama" if is_local else "OpenAI")
                st.error(f"⚠️ {val_err} Configure your {provider_label} settings in the sidebar.")
            except Exception as exc:
                st.error(f"❌ Error during PDF extraction: {exc}")

if st.session_state.home_courses:
    source_label = st.session_state.get("pdf_source_name", "Study Plan")
    st.success(f"✅ **{source_label}**: {len(st.session_state.home_courses)} courses loaded into memory.")

with st.expander("✍️ Or add a Home course manually (without PDF)", expanded=False):
    m_hc1, m_hc2 = st.columns([3, 1])
    with m_hc1:
        quick_home_name = st.text_input("Course Title", key="quick_home_name", placeholder="e.g. Natural Language Processing")
    with m_hc2:
        quick_home_ects = st.number_input("ECTS", min_value=1, max_value=30, value=6, step=1, key="quick_home_ects")
    quick_home_syl = st.text_area(
        "Syllabus / Learning Outcomes (Optional)",
        key="quick_home_syl",
        height=90,
        placeholder="Paste topics or learning outcomes here...",
    )
    if st.button("➕ Add Home Course", key="btn_quick_add_home"):
        clean_q_name = quick_home_name.strip()
        clean_q_syl = quick_home_syl.strip()
        if len(clean_q_name) < 2:
            st.warning("Enter a course title (at least 2 characters).")
        else:
            new_hc = HomeCourse(
                course_name=clean_q_name,
                ects=int(quick_home_ects),
                learning_outcomes=clean_q_syl,
                syllabus_source="manual_input" if len(clean_q_syl) >= 20 else "not_found",
            )
            new_idx = len(st.session_state.home_courses)
            already_sel = sum(
                1
                for i, hc_item in enumerate(st.session_state.home_courses)
                if bool(st.session_state.get(f"cb_{hc_item.course_name}_{i}", False))
            )
            st.session_state.home_courses.append(new_hc)
            st.session_state[f"cb_{new_hc.course_name}_{new_idx}"] = already_sel < MAX_SELECTABLE_HOME_COURSES
            if not st.session_state.get("pdf_source_name"):
                st.session_state.pdf_source_name = "Manual Study Plan"
            st.session_state.correlation_report = None
            st.rerun()

# ---------------------------------------------------------
# STEP 2: Interactive Course Selection (Checkboxes)
# ---------------------------------------------------------
selected_courses: List[HomeCourse] = []

if st.session_state.home_courses:
    st.markdown("---")
    st.markdown("### 2️⃣ Select Courses for Erasmus Mobility")
    st.caption(
        f"Check **up to {MAX_SELECTABLE_HOME_COURSES} courses** you intend to validate and replace abroad during your mobility:"
    )

    btn_sel_all, btn_desel_all, col_reset = st.columns([1, 1, 2])
    with btn_sel_all:
        if st.button(f"☑️ Select Max ({MAX_SELECTABLE_HOME_COURSES})", use_container_width=True):
            for idx, c in enumerate(st.session_state.home_courses):
                st.session_state[f"cb_{c.course_name}_{idx}"] = idx < MAX_SELECTABLE_HOME_COURSES
            st.rerun()
    with btn_desel_all:
        if st.button("⬜ Deselect All", use_container_width=True):
            for idx, c in enumerate(st.session_state.home_courses):
                st.session_state[f"cb_{c.course_name}_{idx}"] = False
            st.rerun()
    with col_reset:
        if st.button("🔄 Reset / Change Study Plan", use_container_width=True):
            st.session_state.home_courses = []
            st.session_state.last_uploaded_pdf_hash = None
            st.session_state.pdf_source_name = None
            st.session_state.correlation_report = None
            st.rerun()

    for idx, c in enumerate(st.session_state.home_courses):
        st.session_state.setdefault(f"cb_{c.course_name}_{idx}", idx < MAX_SELECTABLE_HOME_COURSES)

    checked_count = sum(
        1
        for idx, c in enumerate(st.session_state.home_courses)
        if bool(st.session_state.get(f"cb_{c.course_name}_{idx}", False))
    )

    c_col1, c_col2 = st.columns(2, gap="medium")
    for idx, c in enumerate(st.session_state.home_courses):
        target_col = c_col1 if idx % 2 == 0 else c_col2
        cb_key = f"cb_{c.course_name}_{idx}"
        is_checked_now = bool(st.session_state.get(cb_key, False))
        disable_cb = (not is_checked_now) and (checked_count >= MAX_SELECTABLE_HOME_COURSES)

        label_parts = f"**{c.course_name}** ({c.ects} ECTS)"
        if c.course_code:
            label_parts += f" — `{c.course_code}`"

        checked = target_col.checkbox(
            label_parts,
            key=cb_key,
            disabled=disable_cb,
        )
        if checked:
            selected_courses.append(c)

    if len(selected_courses) > MAX_SELECTABLE_HOME_COURSES:
        st.error(
            f"⚠️ You selected {len(selected_courses)} courses; at most {MAX_SELECTABLE_HOME_COURSES} are allowed per run. Uncheck extra courses."
        )
        selected_courses = selected_courses[:MAX_SELECTABLE_HOME_COURSES]

    tot_ects = sum(c.ects for c in selected_courses)
    if selected_courses:
        limit_note = (
            f" · *Limit of {MAX_SELECTABLE_HOME_COURSES} reached (uncheck one to change)*"
            if len(selected_courses) >= MAX_SELECTABLE_HOME_COURSES
            else ""
        )
        st.info(
            f"📋 **{len(selected_courses)} courses selected** (max {MAX_SELECTABLE_HOME_COURSES}) | "
            f"Total credits to validate abroad: **{tot_ects} ECTS**{limit_note}"
        )
    else:
        st.warning("⚠️ Select at least one course to unlock the next step.")

# ---------------------------------------------------------
# STEP 3: Mobility Institutions (Home & Host)
# ---------------------------------------------------------
home_university_name = ""
target_university_name = ""
target_university_domain = ""
home_domain = None
study_field = ""
force_refresh_catalog = False
manual_host_only = False

if st.session_state.home_courses and selected_courses:
    st.markdown("---")
    st.markdown("### 3️⃣ Specify Mobility Institutions & Study Field")
    st.caption("Specify your home institution, destination university, and target department/study field.")

    available_catalogs = list_available_catalogs()
    if available_catalogs:
        catalog_labels = ["— Custom / Type University Name —"] + [
            f"{cat.university_name} ({cat.official_domain}) • {len(cat.courses)} courses"
            for cat in available_catalogs
        ]
        chosen_preset = st.selectbox(
            "⚡ Quick-Select from Cached Host Catalogs (Optional)",
            options=catalog_labels,
            index=0,
            help="Catalogs already stored in data/catalogs/ run instantaneously without web calls.",
        )
        if chosen_preset != st.session_state.get("last_catalog_preset"):
            st.session_state.last_catalog_preset = chosen_preset
            if chosen_preset != catalog_labels[0]:
                chosen_idx = catalog_labels.index(chosen_preset) - 1
                chosen_cat = available_catalogs[chosen_idx]
                st.session_state.target_university_input = chosen_cat.university_name
                if chosen_cat.study_field:
                    st.session_state.target_field_input = chosen_cat.study_field
                    st.session_state["target_field_widget"] = chosen_cat.study_field

    inferred_default_field = st.session_state.get("target_field_input") or infer_study_field_from_courses(selected_courses)

    col_home, col_host = st.columns(2, gap="large")
    with col_home:
        st.markdown("##### 🏛️ Home Institution (Origin)")
        home_university_name = st.text_input(
            "Home University Name (Optional)",
            key="home_university_input",
            placeholder="e.g. Università degli Studi di Catania, Politecnico di Milano",
            help="Used to enrich Home syllabi if missing from the PDF and to populate Learning Agreement.",
        )
        st.session_state.setdefault("home_field_widget", inferred_default_field)
        home_study_field = st.text_input(
            "Home Study Field / Department",
            key="home_field_widget",
            placeholder="e.g. Computer Science / Informatics, Mechanical Engineering",
            help="Guides Home syllabus lookup to the right faculty/degree.",
        )
        home_prof = get_university_profile(home_university_name) if home_university_name.strip() else None
        detected_home_domain = home_prof.official_domain if home_prof else (
            detect_university_domain(home_university_name) if home_university_name.strip() else None
        )
        norm_home_input = home_university_name.strip().lower()
        if st.session_state.get("last_home_domain_sync_uni") != norm_home_input:
            st.session_state["last_home_domain_sync_uni"] = norm_home_input
            st.session_state["home_domain_widget"] = detected_home_domain or ""
        with st.expander("🌐 Domain Filter Override (Optional)", expanded=False):
            home_university_domain = st.text_input(
                "Home Domain Filter",
                key="home_domain_widget",
                placeholder="e.g. unict.it, polimi.it, uniroma1.it",
                help="Auto-detected from Registry or search. Override only if needed.",
            )
        home_domain = home_university_domain.strip() or detected_home_domain

        force_refresh_home = st.checkbox(
            "🔄 Re-scrape / Refresh Home Syllabi",
            value=False,
            help="Check to discard existing Home course text and fetch fresh syllabi online.",
        ) if home_university_name.strip() else False

        if home_university_name.strip() and not force_refresh_home:
            hydrate_home_courses_from_cache(selected_courses, home_university_name.strip())

        if home_university_name.strip():
            home_syl_cnt = sum(1 for c in selected_courses if c.has_syllabus)
            dom_note = f"`{home_domain}` • " if home_domain else ""
            if home_syl_cnt == len(selected_courses):
                st.caption(f"🟢 *Home syllabi ready:* **{home_syl_cnt}/{len(selected_courses)} courses** ({dom_note}source: `PDF / cached`)")
            else:
                st.caption(
                    f"🟡 *Home syllabi:* **{home_syl_cnt}/{len(selected_courses)} in PDF / cache** "
                    f"({dom_note}missing will be fetched online)"
                )
        else:
            st.caption("🟡 *Optional:* Enter Home University to enable online syllabus scraping.")

        enrich_home_live = st.checkbox(
            "Scrape Home University Syllabi Online (when missing in PDF)",
            value=bool(home_university_name.strip()),
            help="Disable if your PDF already includes syllabi or you want faster execution.",
        )

        with st.expander("📝 Add / Edit Home Syllabi (Optional)", expanded=False):
            home_options = [f"{i + 1}. {c.course_name} ({c.ects} ECTS)" for i, c in enumerate(selected_courses)]
            sel_home_lbl = st.selectbox(
                "Select Home Course",
                options=home_options,
                key="manual_home_select",
            )
            sel_home_idx = home_options.index(sel_home_lbl)
            sel_home_course = selected_courses[sel_home_idx]

            if st.session_state.get("last_manual_home_choice") != sel_home_lbl:
                st.session_state["last_manual_home_choice"] = sel_home_lbl
                st.session_state["manual_home_url"] = getattr(sel_home_course, "source_url", None) or ""
                st.session_state["manual_home_text"] = sel_home_course.learning_outcomes or ""

            manual_home_url = st.text_input(
                "Official Syllabus URL (Optional)",
                key="manual_home_url",
                placeholder="https://...",
            )
            manual_home_text = st.text_area(
                "Paste Syllabus / Learning Outcomes",
                key="manual_home_text",
                height=110,
                placeholder="Paste topics, contents, or learning outcomes for this Home course...",
            )
            manual_home_file = st.file_uploader(
                "Or upload Home syllabus (.txt, .md, .pdf)",
                type=["txt", "md", "pdf"],
                key="manual_home_file",
            )
            save_home_to_cache = st.checkbox(
                "Also save to Local Home Cache",
                value=False,
                key="manual_home_save_cache",
            )
            if st.button("💾 Save Home Syllabus", key="btn_save_manual_home"):
                try:
                    file_txt = _read_uploaded_syllabus_text(manual_home_file) if manual_home_file else ""
                    final_home_txt = (file_txt or manual_home_text or "").strip()
                    if len(final_home_txt) < 20:
                        st.warning("Provide at least 20 characters (paste text or upload a file).")
                    else:
                        sel_home_course.learning_outcomes = final_home_txt
                        sel_home_course.source_url = manual_home_url.strip() or sel_home_course.source_url
                        sel_home_course.syllabus_source = "manual_input"
                        if save_home_to_cache and home_university_name.strip():
                            save_home_syllabi_to_cache([sel_home_course], home_university_name.strip())
                        st.session_state["manual_home_text"] = final_home_txt
                        st.session_state.correlation_report = None
                        st.success(f"Saved manual syllabus for {sel_home_course.course_name}.")
                        st.rerun()
                except Exception as mh_exc:
                    st.error(f"Could not read syllabus: {mh_exc}")

    with col_host:
        st.markdown("##### 🌍 Partner Host University (Destination)")
        target_university_name = st.text_input(
            "Host University Name",
            key="target_university_input",
            placeholder="e.g. University of Porto, Universidade de Lisboa, University of West Bohemia",
            help="Any university worldwide. First run indexes & caches the catalog; subsequent runs are instant.",
        )
        st.session_state.setdefault("target_field_widget", inferred_default_field)
        study_field = st.text_input(
            "Target Study Field / Department",
            key="target_field_widget",
            placeholder="e.g. Computer Science / Informatics, Mechanical Engineering",
            help="Guides Catalog Discovery so it indexes the right faculty (not Humanities or unrelated degrees).",
        )
        host_prof = get_university_profile(target_university_name) if target_university_name.strip() else None
        host_domain = host_prof.official_domain if host_prof else (
            detect_university_domain(target_university_name) if target_university_name.strip() else None
        )
        norm_host_input = target_university_name.strip().lower()
        if st.session_state.get("last_domain_sync_uni") != norm_host_input:
            st.session_state["last_domain_sync_uni"] = norm_host_input
            st.session_state["target_domain_widget"] = host_domain or ""
        with st.expander("🌐 Domain Filter Override (Optional)", expanded=False):
            target_university_domain = st.text_input(
                "Host Domain Filter",
                key="target_domain_widget",
                placeholder="e.g. up.pt, tecnico.ulisboa.pt, zcu.cz",
                help="Auto-detected from Registry or Google Search. Override only if needed.",
            )

        cached_cat = None
        if target_university_name.strip():
            cached_cat = get_cached_catalog(target_university_name.strip(), field=study_field)
            if cached_cat and cached_cat.courses:
                st.caption(
                    f"🟢 *Local catalog ready:* **{len(cached_cat.courses)} courses** "
                    f"(`{cached_cat.official_domain}` • source: `{cached_cat.source}`)"
                )
                force_refresh_catalog = st.checkbox(
                    "🔄 Re-index / Refresh Cached Host Catalog",
                    value=False,
                    help="Check to discard the cached catalog and run a fresh discovery.",
                )
            else:
                st.caption("🟡 *New university / field:* Catalog will be indexed once and saved in `data/catalogs/`.")

        norm_target_uni = target_university_name.strip().lower()
        manual_host_for_target = [
            mc for mc in st.session_state.manual_host_courses
            if not norm_target_uni or mc.university.strip().lower() in (norm_target_uni, "manual host university", "")
        ]
        if manual_host_for_target:
            st.caption(f"✍️ *Manual Host syllabi ready:* **{len(manual_host_for_target)} course(s)** in session.")
            manual_host_only = st.checkbox(
                "✋ Use ONLY manual Host courses (skip web search)",
                value=False,
                key="manual_host_only_cb",
                help="Skip online catalog discovery and match only against your manually added Host courses.",
            )

        with st.expander("📝 Add / Edit Host Syllabi (Optional)", expanded=False):
            mh_tab_add, mh_tab_edit = st.tabs(["➕ Add Course", "✏️ Edit Existing"])

            with mh_tab_add:
                mh_c1, mh_c2 = st.columns([3, 1])
                with mh_c1:
                    manual_host_title = st.text_input(
                        "Host Course Title",
                        key="manual_host_title",
                        placeholder="e.g. Natural Language Processing",
                    )
                with mh_c2:
                    manual_host_ects = st.number_input(
                        "ECTS",
                        min_value=1,
                        max_value=30,
                        value=6,
                        step=1,
                        key="manual_host_ects",
                    )
                manual_host_url = st.text_input(
                    "Official Syllabus URL (Optional)",
                    key="manual_host_url",
                    placeholder="https://...",
                )
                manual_host_text = st.text_area(
                    "Paste Syllabus / Learning Outcomes",
                    key="manual_host_text",
                    height=110,
                    placeholder="Paste topics, contents, or learning outcomes for this Host course...",
                )
                manual_host_file = st.file_uploader(
                    "Or upload Host syllabus (.txt, .md, .pdf)",
                    type=["txt", "md", "pdf"],
                    key="manual_host_file",
                )
                save_to_disk_cat = st.checkbox(
                    "Also save to Local Host Catalog",
                    value=bool(target_university_name.strip()),
                    key="manual_host_save_cat",
                )
                if st.button("➕ Add Host Course", key="btn_add_manual_host"):
                    try:
                        file_txt = _read_uploaded_syllabus_text(manual_host_file) if manual_host_file else ""
                        final_host_txt = (file_txt or manual_host_text or "").strip()
                        clean_title = manual_host_title.strip()
                        if len(clean_title) < 2:
                            st.warning("Enter a Host course title (at least 2 characters).")
                        elif len(final_host_txt) < 20:
                            st.warning("Provide at least 20 characters of syllabus text (paste or upload).")
                        else:
                            eff_uni_name = target_university_name.strip() or "Manual Host University"
                            new_host = HostCourse(
                                course_name=clean_title,
                                ects=int(manual_host_ects),
                                learning_outcomes=final_host_txt,
                                source_url=manual_host_url.strip(),
                                university=eff_uni_name,
                                status="success",
                                status_message="Manually added by user",
                                syllabus_source="manual_input",
                            )
                            st.session_state.manual_host_courses = [
                                mc for mc in st.session_state.manual_host_courses
                                if not (
                                    mc.course_name.lower() == clean_title.lower()
                                    and mc.university.strip().lower() == eff_uni_name.lower()
                                )
                            ] + [new_host]
                            if save_to_disk_cat and target_university_name.strip():
                                eff_dom = (target_university_domain.strip() or host_domain or "manual.local").lower()
                                eff_field = study_field.strip() or "Computer Science / Informatics"
                                cat_to_update = cached_cat or UniversityCatalog(
                                    university_name=eff_uni_name,
                                    official_domain=eff_dom,
                                    department_or_field=eff_field,
                                    source="manual",
                                    courses=[],
                                )
                                cat_to_update.courses = [
                                    c for c in cat_to_update.courses if c.course_name.lower() != clean_title.lower()
                                ] + [new_host]
                                save_catalog(cat_to_update)
                            st.session_state.correlation_report = None
                            st.success(f"Added Host course '{clean_title}'.")
                            st.rerun()
                    except Exception as mhost_exc:
                        st.error(f"Could not save Host syllabus: {mhost_exc}")

            with mh_tab_edit:
                editable_host_pool: dict[str, HostCourse] = {}
                if cached_cat and cached_cat.courses:
                    for hc in cached_cat.courses:
                        editable_host_pool[f"{hc.course_name} ({hc.ects} ECTS)"] = hc
                for mc in manual_host_for_target:
                    editable_host_pool[f"{mc.course_name} ({mc.ects} ECTS)"] = mc

                if not editable_host_pool:
                    st.caption("No existing Host courses loaded yet for this university. Add one in the first tab.")
                else:
                    edit_opts = list(editable_host_pool.keys())
                    sel_edit_lbl = st.selectbox(
                        "Select Existing Host Course",
                        options=edit_opts,
                        key="manual_host_edit_select",
                    )
                    sel_edit_course = editable_host_pool[sel_edit_lbl]
                    if st.session_state.get("last_manual_host_edit_choice") != sel_edit_lbl:
                        st.session_state["last_manual_host_edit_choice"] = sel_edit_lbl
                        st.session_state["manual_host_edit_url"] = sel_edit_course.source_url or ""
                        st.session_state["manual_host_edit_text"] = sel_edit_course.learning_outcomes or ""

                    edit_host_url = st.text_input(
                        "Syllabus URL (Optional)",
                        key="manual_host_edit_url",
                        placeholder="https://...",
                    )
                    edit_host_text = st.text_area(
                        "Edit Syllabus / Learning Outcomes",
                        key="manual_host_edit_text",
                        height=110,
                    )
                    edit_host_file = st.file_uploader(
                        "Or replace from file (.txt, .md, .pdf)",
                        type=["txt", "md", "pdf"],
                        key="manual_host_edit_file",
                    )
                    if st.button("💾 Update Host Syllabus", key="btn_update_manual_host"):
                        try:
                            file_txt = _read_uploaded_syllabus_text(edit_host_file) if edit_host_file else ""
                            final_edit_txt = (file_txt or edit_host_text or "").strip()
                            if len(final_edit_txt) < 20:
                                st.warning("Provide at least 20 characters of syllabus text.")
                            else:
                                updated_hc = sel_edit_course.model_copy(
                                    update={
                                        "learning_outcomes": final_edit_txt,
                                        "source_url": edit_host_url.strip(),
                                        "status": "success",
                                        "status_message": "Manually updated by user",
                                        "syllabus_source": "manual_input",
                                    }
                                )
                                st.session_state.manual_host_courses = [
                                    mc for mc in st.session_state.manual_host_courses
                                    if mc.course_name.lower() != updated_hc.course_name.lower()
                                ] + [updated_hc]
                                if cached_cat and target_university_name.strip():
                                    cached_cat.courses = [
                                        updated_hc if c.course_name.lower() == updated_hc.course_name.lower() else c
                                        for c in cached_cat.courses
                                    ]
                                    if not any(c.course_name.lower() == updated_hc.course_name.lower() for c in cached_cat.courses):
                                        cached_cat.courses.append(updated_hc)
                                    save_catalog(cached_cat)
                                st.session_state["manual_host_edit_text"] = final_edit_txt
                                st.session_state.correlation_report = None
                                st.success(f"Updated syllabus for '{updated_hc.course_name}'.")
                                st.rerun()
                        except Exception as ed_exc:
                            st.error(f"Could not update Host syllabus: {ed_exc}")

# ---------------------------------------------------------
# STEP 4: Execution Button & Status
# ---------------------------------------------------------
if st.session_state.home_courses and selected_courses:
    st.markdown("---")
    st.markdown("### 4️⃣ Run Syllabus Correlation")
    btn_run = st.button(
        f"🚀 Run Syllabus Correlation Pipeline ({len(selected_courses)} Courses • {tot_ects} ECTS)",
        type="primary",
        use_container_width=True,
    )

    if btn_run:
        if not target_university_name.strip():
            st.error("⚠️ Please specify the Partner Host University name.")
            st.stop()

        norm_target_uni = target_university_name.strip().lower()
        manual_for_target = [
            mc for mc in st.session_state.manual_host_courses
            if mc.university.strip().lower() in (norm_target_uni, "manual host university", "")
        ]
        cached_cat = None if force_refresh_catalog else get_cached_catalog(target_university_name.strip(), field=study_field)
        needs_llm_for_host = not ((cached_cat and cached_cat.courses) or (manual_host_only and manual_for_target))
        if not has_valid_key:
            provider_label = "Google AI Studio" if is_gemini else ("Ollama" if is_local else "OpenAI")
            st.error(f"⚠️ Please enter your valid {provider_label} credentials in the left sidebar to compute embeddings" + (" and index the host catalog." if needs_llm_for_host else "."))
            st.stop()

        client = create_llm_client(active_provider, clean_k, base_url=ollama_url if is_local else None)
        custom_settings = PipelineSettings(
            provider=active_provider,  # type: ignore[arg-type]
            chat_model=chat_model,
            embedding_model=embedding_model,
            embedding_dimension=get_embedding_dimension(embedding_model, active_provider),
            ollama_base_url=ollama_url,
            gemini_api_key=clean_k if is_gemini else env_defaults.gemini_api_key,
            openai_api_key=clean_k if not is_gemini and not is_local else env_defaults.openai_api_key,
            tavily_api_key=tavily_api_key.strip() if tavily_api_key else None,
            default_ects_tolerance=ects_tolerance,
            max_combination_size=max_combo_size,
            top_k_matches=top_k_matches,
            similarity_green_threshold=float(similarity_green_threshold),
            restrict_to_official_domain=restrict_to_domain,
            enable_frontier_crawler=enable_frontier_crawler,
            max_search_results=env_defaults.max_search_results,
            max_text_characters_for_llm=max_scraped_chars,
        )

        main_progress = st.progress(0.0)
        status_caption = st.empty()

        def _render_debug_log(
            *,
            trace_lines_val: List[str],
            home_val: List[HomeCourse],
            host_val: List[HostCourse],
            portals_val: List[str],
            cat_src_val: str,
            res_dom_val: str,
            report_val: ErasmusCorrelationReport | None = None,
        ) -> str:
            return _build_debug_run_log(
                provider=active_provider,
                chat_model=chat_model,
                embedding_model=embedding_model,
                ects_tolerance=ects_tolerance,
                max_combo_size=max_combo_size,
                home_uni=home_university_name.strip(),
                home_domain=home_domain,
                target_uni=target_university_name.strip(),
                target_domain=target_university_domain.strip(),
                study_field=study_field.strip(),
                force_refresh=force_refresh_catalog,
                trace_lines=trace_lines_val,
                home_courses=home_val,
                host_pool=host_val,
                portal_urls=portals_val,
                catalog_source=cat_src_val,
                resolved_domain=res_dom_val,
                report=report_val,
            )

        with st.status("Detailed Pipeline Execution Log", expanded=False) as status_box:
            status_box.write(f"📄 **Step 1/4:** Verified {len(selected_courses)} selected courses ({tot_ects} ECTS).")

            def _on_stage(_stage: str, prog: float, msg: str) -> None:
                main_progress.progress(prog)
                status_caption.markdown(msg)
                if _stage == "embeddings":
                    status_box.write("🧠 **Step 3/4:** Generating dense vector embeddings...")
                elif _stage == "matching":
                    status_box.write("⚖️ **Step 4/4:** Stage 1: Solving ECTS Subset-Sum and Vector Cosine Similarity...")
                elif _stage == "stage2":
                    status_box.write("🤖 **Stage 2:** Academic LLM Judge evaluating syllabus overlap across top candidates...")

            def _on_home_log(msg: str) -> None:
                status_box.caption(f"  ↳ [Home] {msg}")

            def _on_catalog_log(msg: str) -> None:
                status_box.caption(f"  ↳ [Catalog] {msg}")

            try:
                assert custom_settings is not None
                pipe_res = run_correlation_pipeline(
                    home_courses=selected_courses,
                    target_university=target_university_name.strip(),
                    openai_client=client,
                    settings=custom_settings,
                    home_university=home_university_name.strip(),
                    home_study_field=home_study_field.strip(),
                    home_domain=home_domain,
                    enrich_home_live=enrich_home_live,
                    force_refresh_home=force_refresh_home,
                    study_field=study_field.strip(),
                    target_domain=target_university_domain.strip() or None,
                    force_refresh_catalog=force_refresh_catalog,
                    manual_host_courses=manual_for_target,
                    manual_host_only=manual_host_only,
                    enable_llm_reranker=enable_llm_reranker,
                    log_dir=DEFAULT_LOGS_DIR,
                    on_stage=_on_stage,
                    on_home_log=_on_home_log,
                    on_catalog_log=_on_catalog_log,
                )
            except EmptyHostPoolError as empty_err:
                st.session_state.home_courses_filtered = empty_err.home_courses
                st.session_state.host_courses_pool = empty_err.host_pool
                st.session_state.debug_run_log = _render_debug_log(
                    trace_lines_val=empty_err.trace_lines,
                    home_val=empty_err.home_courses,
                    host_val=empty_err.host_pool,
                    portals_val=empty_err.portal_urls,
                    cat_src_val=empty_err.catalog_source,
                    res_dom_val=empty_err.resolved_domain,
                )
                status_caption.markdown(f"❌ **Error:** No valid syllabi extracted for {target_university_name.strip()}.")
                status_box.update(label="❌ No valid syllabi extracted for partner host university.", state="error")
                st.error(
                    "Could not extract valid course syllabi for the specified host university. "
                    "Verify the university name/domain or check the Debug Log below."
                )
                with st.expander("📋 Copy-Paste Debug Log", expanded=True):
                    st.code(st.session_state.debug_run_log, language="text")
                st.stop()
            except PipelineStageError as stage_err:
                st.session_state.home_courses_filtered = stage_err.home_courses
                st.session_state.host_courses_pool = stage_err.host_pool
                st.session_state.debug_run_log = _render_debug_log(
                    trace_lines_val=stage_err.trace_lines,
                    home_val=stage_err.home_courses,
                    host_val=stage_err.host_pool,
                    portals_val=stage_err.portal_urls,
                    cat_src_val=stage_err.catalog_source,
                    res_dom_val=stage_err.resolved_domain,
                )
                if stage_err.stage == "embeddings":
                    status_caption.markdown(f"❌ **Error at Step 3 (Embeddings):** {stage_err.original_exc}")
                    status_box.update(label=f"❌ Error generating Embeddings: {stage_err.original_exc}", state="error")
                else:
                    status_caption.markdown(f"❌ **Error at Step 4 (Matching):** {stage_err.original_exc}")
                    status_box.update(label=f"❌ Error in Matching Engine: {stage_err.original_exc}", state="error")
                st.exception(stage_err.original_exc)
                with st.expander("📋 Copy-Paste Debug Log", expanded=True):
                    st.code(st.session_state.debug_run_log, language="text")
                st.stop()

            enriched_by_name = {hc.course_name.lower().strip(): hc for hc in pipe_res.home_courses}
            for orig_hc in st.session_state.home_courses:
                updated_hc = enriched_by_name.get(orig_hc.course_name.lower().strip())
                if updated_hc and updated_hc.has_syllabus:
                    orig_hc.learning_outcomes = updated_hc.learning_outcomes
                    orig_hc.source_url = updated_hc.source_url
                    orig_hc.syllabus_source = updated_hc.syllabus_source
            st.session_state.home_courses_filtered = pipe_res.home_courses
            st.session_state.host_courses_pool = pipe_res.host_pool
            st.session_state.correlation_report = pipe_res.report
            st.session_state.debug_run_log = _render_debug_log(
                trace_lines_val=pipe_res.trace_lines,
                home_val=pipe_res.home_courses,
                host_val=pipe_res.host_pool,
                portals_val=pipe_res.portal_urls,
                cat_src_val=pipe_res.catalog_source,
                res_dom_val=pipe_res.resolved_domain,
                report_val=pipe_res.report,
            )
            status_box.write(
                f"✓ Retrieved {len(pipe_res.host_pool)} candidate resources "
                f"({len(pipe_res.successful_host_courses)} active courses ready for semantic comparison)."
            )
            status_box.update(label="✅ Correlation Pipeline Completed Successfully!", state="complete", expanded=False)

        main_progress.progress(1.0)
        status_caption.markdown("✅ **Completed:** Correlation pipeline finished successfully! Review detailed results below.")


# ---------------------------------------------------------
# RESULTS DISPLAY (STEP 5)
# ---------------------------------------------------------
report: ErasmusCorrelationReport | None = st.session_state.correlation_report

if report and report.results:
    st.markdown("---")
    st.markdown("### 5️⃣ Correlation Results & Learning Agreement Draft")
    st.markdown("##### 📊 ECTS Credit Recognition Overview & Alignment Metrics")

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{report.total_home_courses}</div>
                <div class="metric-label">Home Courses</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{report.matched_courses_count} / {report.total_home_courses}</div>
                <div class="metric-label">Successfully Matched</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_col3:
        avg_pct = round(report.average_similarity * 100, 1)
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{avg_pct}%</div>
                <div class="metric-label">Avg. Similarity</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_col4:
        total_matched_ects = sum(
            r.top_matches[0].total_host_ects for r in report.results if r.has_valid_match and r.top_matches
        )
        total_home_ects = report.total_home_ects or sum(r.home_course.ects for r in report.results)
        plan_delta = total_matched_ects - total_home_ects
        delta_icon = "🟢" if abs(plan_delta) <= report.plan_ects_tolerance else "⚠️"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{total_matched_ects} / {total_home_ects}</div>
                <div class="metric-label">Host / Home ECTS ({delta_icon} {plan_delta:+d} / ±{report.plan_ects_tolerance})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if report.matched_courses_count == 0:
        st.warning(
            f"⚠️ **Found 0 matches for {report.target_university}.**\n\n"
            "Inspect the Diagnostics Inspector below or increase Study Plan ECTS Tolerance / Bundle Size in the sidebar."
        )
    elif not report.plan_ects_within_tolerance and report.plan_diagnostic_note:
        st.warning(f"⚠️ **Study Plan ECTS Tolerance Exceeded:** {report.plan_diagnostic_note}")

    st.markdown("### 📋 Course Equivalences")

    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        search_query = st.text_input("🔍 Filter by course name", placeholder="e.g. Machine Learning, NLP...")
    with filter_col2:
        min_similarity_filter = st.slider("Minimum Similarity Threshold (%)", 0, 100, 0)

    title_only_homes = [
        r.home_course.course_name
        for r in report.results
        if not (
            getattr(r.home_course, "has_syllabus", True)
            and bool(r.home_course.learning_outcomes and len(r.home_course.learning_outcomes.strip()) >= 20)
        )
    ]
    if title_only_homes:
        st.warning(
            f"⚠️ **Title-only evaluation for {len(title_only_homes)} Home course(s)** "
            f"({', '.join(title_only_homes)}): no syllabus text was extracted, so similarity is based only on course titles "
            "and may be inaccurate. **We strongly recommend adding the official syllabus manually in Step 3 → "
            "`📝 Add / Edit Home Syllabi` and re-running.**"
        )

    filtered_results = []
    for match_res in report.results:
        home_c = match_res.home_course
        if search_query and search_query.lower() not in home_c.course_name.lower():
            continue
        best_score = match_res.top_matches[0].similarity_percentage if match_res.top_matches else 0.0
        if best_score < min_similarity_filter:
            continue
        filtered_results.append(match_res)

    if not filtered_results:
        st.caption("No courses match the active filter.")
    else:
        for row_start in range(0, len(filtered_results), 2):
            row_cols = st.columns(2, gap="medium")
            for col_offset in range(2):
                idx = row_start + col_offset
                if idx >= len(filtered_results):
                    break
                match_res = filtered_results[idx]
                home_c = match_res.home_course
                has_syl = getattr(home_c, "has_syllabus", True) and bool(
                    home_c.learning_outcomes and len(home_c.learning_outcomes.strip()) >= 20
                )

                with row_cols[col_offset]:
                    with st.container(border=True):
                        if match_res.has_valid_match and match_res.top_matches:
                            best_m = match_res.top_matches[0]
                            status_icon = "🟢" if (best_m.similarity_percentage >= similarity_green_threshold and has_syl) else "🟡"
                        else:
                            status_icon = "🔴"

                        home_title_html = _clean_display_text(home_c.course_name)
                        home_url = getattr(home_c, "source_url", None) or ""
                        home_link_html = (
                            f'<a href="{html.escape(home_url, quote=True)}" target="_blank" style="text-decoration:none; font-weight:600;">🔗 Home Syllabus</a>'
                            if home_url
                            else ""
                        )
                        code_pill = (
                            f'<span class="pill-muted">{_clean_display_text(home_c.course_code)}</span>'
                            if home_c.course_code
                            else ""
                        )
                        title_only_pill = "" if has_syl else '<span class="pill-warn">⚠️ Title-only</span>'

                        st.markdown(
                            f'<div class="home-header">'
                            f'<div class="home-title">{status_icon} {home_title_html}</div>'
                            f'<div class="home-meta">'
                            f'<span class="pill-ects">🏛️ {home_c.ects} ECTS</span>'
                            f'{code_pill}'
                            f'{home_link_html}'
                            f'{title_only_pill}'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )
                        if not has_syl:
                            st.caption(
                                "⚠️ **Title-only:** no syllabus found. Strongly recommended: paste the official syllabus in "
                                "*Step 3 → 📝 Add / Edit Home Syllabi* for an accurate match."
                            )

                        if not match_res.has_valid_match or not match_res.top_matches:
                            st.warning(match_res.diagnostic_note or "No matching host courses found.")
                            continue

                        for rank, candidate in enumerate(match_res.top_matches, start=1):
                            subcard_cls = "match-subcard match-subcard-best" if rank == 1 else "match-subcard"
                            bundle_pill = (
                                f'<span class="pill-bundle">{len(candidate.host_courses)}x Bundle</span>'
                                if candidate.match_type != "single"
                                else ""
                            )

                            host_rows_html: list[str] = []
                            for h_idx, h_c in enumerate(candidate.host_courses):
                                row_cls = "host-item first" if h_idx == 0 else "host-item"
                                safe_host_url = html.escape(h_c.source_url or "", quote=True)
                                is_search = "google.com/search" in (h_c.source_url or "")
                                syl_src = getattr(h_c, "syllabus_source", None)
                                unverified = syl_src in ("catalog_summary", "checked_summary_only", "unverified_summary")
                                thin_overview = (
                                    not unverified
                                    and syl_src != "manual_input"
                                    and _is_thin_overview_syllabus(h_c.learning_outcomes or "", h_c.source_url or "")
                                )
                                link_lbl = "🔍 Search" if is_search else "🔗 Syllabus"
                                warn_badge = (
                                    ' <span class="pill-warn">⚠️ summary</span>'
                                    if unverified
                                    else (' <span class="pill-warn">⚠️ brief overview</span>' if thin_overview else "")
                                )
                                safe_host_name = _clean_display_text(h_c.course_name)
                                link_html = (
                                    f'<a class="host-link" href="{safe_host_url}" target="_blank">{link_lbl}</a>'
                                    if safe_host_url
                                    else ""
                                )
                                host_rows_html.append(
                                    f'<div class="{row_cls}">'
                                    f'<div class="host-name-wrap"><strong>{safe_host_name}</strong> ({h_c.ects} ECTS){warn_badge}</div>'
                                    f'{link_html}'
                                    f'</div>'
                                )

                            llm_note_html = ""
                            if rank == 1 and candidate.llm_equivalence_score is not None:
                                short_note = _compact_llm_note(candidate.rationale)
                                if short_note:
                                    llm_pct = round(candidate.llm_equivalence_score * 100.0, 1)
                                    llm_note_html = (
                                        f'<details class="llm-note-details">'
                                        f'<summary class="llm-note-summary">💡 Why chosen (LLM {llm_pct}%)</summary>'
                                        f'<div class="llm-note-body">{short_note}</div>'
                                        f'</details>'
                                    )

                            st.markdown(
                                f'<div class="{subcard_cls}">'
                                f'<div class="match-subcard-top">'
                                f'<span class="match-rank-score">#{rank} · {candidate.similarity_percentage}%</span>'
                                f'<span class="match-meta-pills">'
                                f'<span class="pill-ects">{candidate.total_host_ects} ECTS ({candidate.ects_difference:+d})</span>'
                                f'{bundle_pill}'
                                f'</span>'
                                f'</div>'
                                f'{"".join(host_rows_html)}'
                                f'{llm_note_html}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

    # ---------------------------------------------------------
    # PIPELINE DIAGNOSTICS & SCRAPER ACTIVITY INSPECTOR
    # ---------------------------------------------------------
    st.markdown("---")
    inspector_expanded = report.matched_courses_count == 0
    with st.expander("🔍 Pipeline Diagnostics & Catalog Inspector", expanded=inspector_expanded):
        st.markdown("##### Detailed audit of Home study plan and Host university catalog resources.")

        diag_tab1, diag_tab2 = st.tabs(["📄 Home Courses", "🌐 Host University Catalog & Diagnostics"])

        with diag_tab1:
            active_home = st.session_state.get("home_courses_filtered", st.session_state.home_courses)
            if active_home:
                st.caption(f"Evaluated home study plan courses: {len(active_home)}")
                home_data = []
                for c in active_home:
                    src = getattr(c, "syllabus_source", "not_found")
                    src_label = {
                        "scraped_live": "🌐 Scraped Live",
                        "pdf_extracted": "📄 PDF Syllabus",
                        "cached": "💾 Cached Syllabus",
                        "manual_input": "✍️ Manual Input",
                    }.get(src, "⚠️ Not Found (Title Only)")

                    outcomes_preview = (
                        c.learning_outcomes[:200] + ("..." if len(c.learning_outcomes) > 200 else "")
                        if (c.learning_outcomes and c.learning_outcomes.strip())
                        else "[No syllabus available. Correlation based on title/ECTS]."
                    )
                    home_data.append(
                        {
                            "Code": c.course_code or "N/A",
                            "Course Name": c.course_name,
                            "ECTS": c.ects,
                            "Syllabus Source": src_label,
                            "Official URL": c.source_url or "N/A",
                            "Summary Outcomes": outcomes_preview,
                        }
                    )
                st.dataframe(pd.DataFrame(home_data), use_container_width=True)
            else:
                st.caption("No home courses currently in memory.")

        with diag_tab2:
            if st.session_state.host_courses_pool:
                st.caption(
                    f"Total candidate resources from {report.target_university}: "
                    f"{len(st.session_state.host_courses_pool)}"
                )
                for h_idx, h in enumerate(st.session_state.host_courses_pool, start=1):
                    badge_style = {
                        "success": ("🟢 VERIFIED", "#F0FDF4", "#166534"),
                        "login_required": ("🔴 LOGIN REQUIRED (SSO)", "#FEF2F2", "#991B1B"),
                        "irrelevant": ("🟡 IRRELEVANT / REJECTED", "#FFFBEB", "#92400E"),
                        "empty_content": ("⚪ EMPTY CONTENT / JS SPA", "#F8FAFC", "#475569"),
                        "not_found": ("⚪ NOT FOUND ON WEB", "#F8FAFC", "#64748B"),
                        "error": ("❌ NETWORK / HTTP ERROR", "#FEF2F2", "#991B1B"),
                    }.get(h.status, ("❓ UNKNOWN", "#F8FAFC", "#475569"))

                    label, bg_col, text_col = badge_style
                    syl_src = getattr(h, "syllabus_source", None)
                    if h.status == "success" and syl_src in ("catalog_summary", "unverified_summary", "checked_summary_only"):
                        label = "🟡 CATALOG SUMMARY ONLY"
                    elif h.status == "success" and syl_src == "manual_input":
                        label = "✍️ MANUAL SYLLABUS"
                    elif h.status == "success" and syl_src in ("scraped_live", "web_search_verified", "migrated_verified"):
                        label = "🟢 LIVE VERIFIED SYLLABUS"
                    st.markdown(
                        f"""
                        <div style="background: {bg_col}; border: 1px solid #CBD5E1; border-radius: 6px; padding: 10px; margin-bottom: 8px;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <strong style="color: {text_col}; font-size: 0.95rem;">[{h_idx}] {h.course_name} ({h.ects} ECTS)</strong>
                                <span style="font-size: 0.8rem; font-weight: 600; color: {text_col};">{label}</span>
                            </div>
                            <div style="font-size: 0.82rem; margin-top: 4px; word-break: break-all;">
                                🔗 <a href="{h.source_url}" target="_blank">{h.source_url}</a>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if h.status_message:
                        st.caption(f"💡 *Details:* {h.status_message}")
            else:
                st.info(f"No candidate resources loaded for {report.target_university}.")

    # ---------------------------------------------------------
    # EXPORT SECTION: Official Erasmus Learning Agreement Draft
    # ---------------------------------------------------------
    st.markdown("---")
    st.markdown("### 📥 Export Official Erasmus Mobility Documentation")

    exp_meta1, exp_meta2 = st.columns(2)
    with exp_meta1:
        student_name_export = st.text_input("Student Full Name (for Learning Agreement)", key="student_name_input", placeholder="e.g. Maria Rossi")
    with exp_meta2:
        academic_year_export = st.text_input("Academic Year", key="academic_year_input")

    export_records: List[dict[str, Any]] = []
    for r in report.results:
        home_c = r.home_course
        if r.has_valid_match and r.top_matches:
            top = r.top_matches[0]
            export_records.append(
                {
                    "Home Course Code": home_c.course_code or "N/A",
                    "Home Course Name": home_c.course_name,
                    "Home ECTS": home_c.ects,
                    "Home Syllabus URL": getattr(home_c, "source_url", "") or "N/A",
                    "Host Course(s)": " + ".join(c.course_name for c in top.host_courses),
                    "Host Total ECTS": top.total_host_ects,
                    "ECTS Delta": top.ects_difference,
                    "Semantic Similarity (%)": top.similarity_percentage,
                    "Match Type": top.match_type,
                    "Host Syllabus URLs": " | ".join(c.source_url for c in top.host_courses),
                }
            )
        else:
            export_records.append(
                {
                    "Home Course Code": home_c.course_code or "N/A",
                    "Home Course Name": home_c.course_name,
                    "Home ECTS": home_c.ects,
                    "Home Syllabus URL": getattr(home_c, "source_url", "") or "N/A",
                    "Host Course(s)": "UNMATCHED",
                    "Host Total ECTS": 0,
                    "ECTS Delta": -home_c.ects,
                    "Semantic Similarity (%)": 0.0,
                    "Match Type": "None",
                    "Host Syllabus URLs": "N/A",
                }
            )

    df_export = pd.DataFrame(export_records)
    safe_uni_slug = report.target_university.replace(" ", "_")

    col_exp1, col_exp2, col_exp3 = st.columns(3)
    with col_exp1:
        st.download_button(
            label="📄 Learning Agreement (CSV)",
            data=df_export.to_csv(index=False).encode("utf-8"),
            file_name=f"Erasmus_Learning_Agreement_{safe_uni_slug}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_exp2:
        la_pdf_bytes = generate_learning_agreement_pdf(
            report,
            student_name=student_name_export.strip() or "Student Candidate",
            sending_institution=home_university_name.strip() or "Home University",
            academic_year=academic_year_export.strip() or "2025/2026",
        )
        st.download_button(
            label="📄 Learning Agreement (PDF)",
            data=la_pdf_bytes,
            file_name=f"Learning_Agreement_{safe_uni_slug}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with col_exp3:
        st.download_button(
            label="📦 Technical Report (JSON)",
            data=strip_report_embeddings(report).model_dump_json(indent=2).encode("utf-8"),
            file_name=f"Erasmus_Correlation_Report_{safe_uni_slug}.json",
            mime="application/json",
            use_container_width=True,
        )

    # ---------------------------------------------------------
    # COPY-PASTE DEBUG LOG SECTION (Always available after run)
    # ---------------------------------------------------------
    if st.session_state.get("debug_run_log"):
        st.markdown("---")
        with st.expander("📋 Copy-Paste Debug Log (Trace + All Syllabus Links)", expanded=False):
            st.caption("Click the copy icon in the top-right corner of the box below to copy the full trace, catalog URLs, and match results.")
            st.code(st.session_state["debug_run_log"], language="text")
            st.download_button(
                label="📝 Download Debug Log (.txt)",
                data=st.session_state["debug_run_log"].encode("utf-8"),
                file_name=f"debug_log_{safe_uni_slug}.txt",
                mime="text/plain",
            )
