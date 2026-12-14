"""Shared Orchestration Pipeline for the Erasmus Automated Syllabus Correlation System.

Centralizes the 4-step workflow (Home syllabus enrichment, Host catalog resolution &
deduplication, vector embedding generation, and 2-stage ECTS + LLM matching with
post-match safety net) so Streamlit (`app.py`), FastAPI (`web_api.py`), and CLI
(`cli.py`) share a single tested execution path without duplication.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional

import src.catalog_harvester as catalog_harvester
import src.embeddings as embeddings
import src.ingestion as ingestion
import src.matcher as matcher
import src.scraper as scraper
from src.config import PipelineSettings
from src.models import ErasmusCorrelationReport, HomeCourse, HostCourse
from src.registry import get_university_profile

logger = logging.getLogger(__name__)

DEFAULT_LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
_ITALIAN_SSD_CODE_RE = re.compile(r"^[A-Z]{2,6}(?:-[A-Z0-9]+)?/\d{2}(?:/[A-Z])?$", re.IGNORECASE)


def _format_and_write_run_log(
    *,
    log_dir: Optional[Path],
    settings: PipelineSettings,
    home_uni: str,
    home_domain: Optional[str],
    target_uni: str,
    resolved_domain: str,
    study_field: str,
    catalog_source: str,
    force_refresh: bool,
    trace_lines: List[str],
    home_courses: List[HomeCourse],
    host_pool: List[HostCourse],
    report: Optional[ErasmusCorrelationReport] = None,
) -> Optional[Path]:
    """Build a human-readable execution log and persist it under logs/ when log_dir is given."""
    if log_dir is None:
        return None
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        lines: List[str] = [
            "=== ERASMUS PIPELINE RUN LOG ===",
            f"Timestamp: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"Provider: {settings.provider} | Chat: {settings.chat_model} | Embeddings: {settings.embedding_model}",
            f"Home: {home_uni or 'N/A'} (domain={home_domain or 'auto'})",
            f"Host: {target_uni} (resolved_domain={resolved_domain or 'N/A'}, field={study_field or 'N/A'}, catalog_source={catalog_source}, force_refresh={force_refresh})",
            "",
            "--- EXECUTION TRACE ---",
            *trace_lines,
            "",
            f"--- HOME COURSES ({len(home_courses)}) ---",
        ]
        for idx, c in enumerate(home_courses, start=1):
            lines.append(
                f"[{idx}] {c.course_name} ({c.ects} ECTS) | source={c.syllabus_source} | chars={len((c.learning_outcomes or '').strip())} | url={c.source_url or 'N/A'}"
            )
        lines.append("")
        lines.append(f"--- HOST POOL ({len(host_pool)}) ---")
        for idx, h in enumerate(host_pool, start=1):
            lines.append(
                f"[{idx}] {h.course_name} ({h.ects} ECTS) | status={h.status} | source={h.syllabus_source} | chars={len((h.learning_outcomes or '').strip())} | url={h.source_url or 'N/A'}"
            )
        if report and report.results:
            lines.append("")
            lines.append(
                f"--- RESULTS ({report.matched_courses_count}/{report.total_home_courses} matched, avg={round(report.average_similarity * 100, 1)}%, delta={report.plan_ects_delta:+d}/{report.plan_ects_tolerance}) ---"
            )
            for r in report.results:
                hc = r.home_course
                if r.has_valid_match and r.top_matches:
                    for rank, cand in enumerate(r.top_matches, start=1):
                        hosts = " + ".join(f"{m.course_name} ({m.ects} ECTS)" for m in cand.host_courses)
                        llm_info = (
                            f" | llm={round(cand.llm_equivalence_score * 100, 1)}% | vec={round((cand.embedding_similarity or 0) * 100, 1)}%"
                            if cand.llm_equivalence_score is not None
                            else ""
                        )
                        lines.append(f"  [{hc.course_name}] #{rank}: {hosts} | score={cand.similarity_percentage}%{llm_info} | {cand.rationale or ''}")
                else:
                    lines.append(f"  [{hc.course_name}] UNMATCHED: {r.diagnostic_note or ''}")
        lines.append("=== END RUN LOG ===")
        body = "\n".join(lines) + "\n"
        slug = re.sub(r"[^a-z0-9]+", "_", target_uni.lower()).strip("_")[:40] or "run"
        ts = now.strftime("%Y%m%d_%H%M%S")
        run_path = log_dir / f"run_{ts}_{slug}.log"
        run_path.write_text(body, encoding="utf-8")
        (log_dir / "latest_run.log").write_text(body, encoding="utf-8")
        return run_path
    except Exception as exc:
        logger.debug("Could not write run log: %s", exc)
        return None


def strip_report_embeddings(report: ErasmusCorrelationReport) -> ErasmusCorrelationReport:
    """Return a copy of the report with dense float embedding vectors removed."""
    clean_results = []
    for r in report.results:
        clean_hc = r.home_course.model_copy(update={"embedding": None})
        clean_cands = []
        for cand in r.top_matches:
            clean_hosts = [h.model_copy(update={"embedding": None}) for h in cand.host_courses]
            clean_cands.append(cand.model_copy(update={"host_courses": clean_hosts}))
        clean_results.append(r.model_copy(update={"home_course": clean_hc, "top_matches": clean_cands}))
    return report.model_copy(update={"results": clean_results})


def _host_dedup_rank(h: HostCourse) -> tuple[bool, bool, bool, bool, int]:
    """Rank duplicate HostCourse entries, preferring verified English/manual entries with rich text."""
    syl_src = getattr(h, "syllabus_source", None)
    is_ascii = all(ord(ch) < 128 for ch in (h.course_name or ""))
    return (
        h.status == "success",
        syl_src == "manual_input",
        syl_src in ("scraped_live", "web_search_verified", "migrated_verified", "manual_input"),
        is_ascii,
        len(h.learning_outcomes or ""),
    )


def deduplicate_host_pool(host_pool: List[HostCourse]) -> List[HostCourse]:
    """Deduplicate Host courses by bare title and by non-SSD (course_code, ects) pair."""
    by_title: dict[str, HostCourse] = {}
    for h in host_pool:
        bare_h = h.course_name
        if getattr(h, "course_code", None) and bare_h.lower().startswith(str(h.course_code).lower()):
            bare_h = bare_h[len(str(h.course_code)) :].lstrip(" -–:")
        norm_h = " ".join(bare_h.lower().split())
        prev = by_title.get(norm_h)
        if prev is None or _host_dedup_rank(h) > _host_dedup_rank(prev):
            by_title[norm_h] = h

    # Second pass: collapse bilingual duplicates sharing an identical specific (non-SSD) course code & ECTS
    by_code_ects: dict[tuple[str, int], HostCourse] = {}
    deduped: List[HostCourse] = []
    for h in by_title.values():
        code = (getattr(h, "course_code", None) or "").strip().lower()
        if code and not _ITALIAN_SSD_CODE_RE.match(code):
            ck = (code, h.ects)
            prev = by_code_ects.get(ck)
            if prev is None:
                by_code_ects[ck] = h
                deduped.append(h)
            elif _host_dedup_rank(h) > _host_dedup_rank(prev):
                idx = deduped.index(prev)
                deduped[idx] = h
                by_code_ects[ck] = h
        else:
            deduped.append(h)

    return deduped


@dataclass
class CorrelationPipelineResult:
    """Complete output of the 4-step syllabus correlation pipeline."""

    report: ErasmusCorrelationReport
    home_courses: List[HomeCourse]
    host_pool: List[HostCourse]
    successful_host_courses: List[HostCourse]
    resolved_catalog: Optional[catalog_harvester.UniversityCatalog] = None
    catalog_source: str = "none"
    resolved_domain: str = ""
    portal_urls: List[str] = field(default_factory=list)
    trace_lines: List[str] = field(default_factory=list)


class EmptyHostPoolError(RuntimeError):
    """Raised when no active Host courses with syllabi are available for matching."""

    def __init__(
        self,
        message: str,
        *,
        home_courses: List[HomeCourse],
        host_pool: List[HostCourse],
        portal_urls: List[str],
        catalog_source: str,
        resolved_domain: str,
        trace_lines: List[str],
    ) -> None:
        super().__init__(message)
        self.home_courses = home_courses
        self.host_pool = host_pool
        self.portal_urls = portal_urls
        self.catalog_source = catalog_source
        self.resolved_domain = resolved_domain
        self.trace_lines = trace_lines


class PipelineStageError(RuntimeError):
    """Raised when embeddings or matching fail, preserving partial trace & catalog context."""

    def __init__(
        self,
        stage: str,
        original_exc: Exception,
        *,
        home_courses: List[HomeCourse],
        host_pool: List[HostCourse],
        portal_urls: List[str],
        catalog_source: str,
        resolved_domain: str,
        trace_lines: List[str],
    ) -> None:
        super().__init__(str(original_exc))
        self.stage = stage
        self.original_exc = original_exc
        self.home_courses = home_courses
        self.host_pool = host_pool
        self.portal_urls = portal_urls
        self.catalog_source = catalog_source
        self.resolved_domain = resolved_domain
        self.trace_lines = trace_lines


def run_correlation_pipeline(
    *,
    home_courses: List[HomeCourse],
    target_university: str,
    openai_client: Any,
    settings: PipelineSettings,
    home_university: str = "",
    home_study_field: str = "",
    home_domain: Optional[str] = None,
    enrich_home_live: bool = True,
    force_refresh_home: bool = False,
    study_field: str = "",
    target_domain: Optional[str] = None,
    force_refresh_catalog: bool = False,
    manual_host_courses: Optional[List[HostCourse]] = None,
    manual_host_only: bool = False,
    enable_llm_reranker: bool = True,
    home_cache_dir: Optional[Path] = ingestion.CACHE_DIR,
    catalogs_dir: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    use_demo_host_pool: Optional[List[HostCourse]] = None,
    legacy_per_course_fallback: bool = False,
    on_stage: Optional[Callable[[str, float, str], None]] = None,
    on_home_log: Optional[Callable[[str], None]] = None,
    on_catalog_log: Optional[Callable[[str], None]] = None,
    embed_fn: Optional[Callable[..., Any]] = None,
) -> CorrelationPipelineResult:
    """Execute the end-to-end 4-step Erasmus syllabus correlation pipeline."""
    target_uni = target_university.strip()
    home_uni = home_university.strip()
    working_home = [c.model_copy(update={"embedding": None}) for c in home_courses]
    tot_ects = sum(c.ects for c in working_home)

    trace_lines: List[str] = [f"Step 1/4: Verified {len(working_home)} selected home courses ({tot_ects} ECTS)."]

    def _emit_stage(stage_key: str, progress: float, message: str) -> None:
        if on_stage:
            on_stage(stage_key, progress, message)

    def _log_home(msg: str) -> None:
        trace_lines.append(f"[Home] {msg}")
        if on_home_log:
            on_home_log(msg)

    def _log_catalog(msg: str) -> None:
        trace_lines.append(f"[Catalog] {msg}")
        if on_catalog_log:
            on_catalog_log(msg)

    _emit_stage("step1", 0.10, f"**Step 1/4:** Verifying {len(working_home)} selected courses ({tot_ects} ECTS)...")

    # 2A: Home University Syllabus Hydration & Live Enrichment
    if use_demo_host_pool is None and home_uni:
        if not force_refresh_home and home_cache_dir is not None:
            hydrated_cnt = ingestion.hydrate_home_courses_from_cache(
                working_home,
                home_university=home_uni,
                cache_dir=home_cache_dir,
            )
            if hydrated_cnt:
                _log_home(f"Loaded {hydrated_cnt} cached Home syllabus(i) from disk.")

        if enrich_home_live or force_refresh_home:
            missing_syllabi = working_home if force_refresh_home else [c for c in working_home if not c.has_syllabus]
            if missing_syllabi:
                _emit_stage("home_enrich", 0.20, f"**Step 2/4:** Enriching Home syllabi for {home_uni}...")
                trace_lines.append(
                    f"Enriching {len(missing_syllabi)} Home syllabi for {home_uni} "
                    f"(domain={home_domain or 'auto'}, refresh={force_refresh_home})."
                )
                if settings.enable_frontier_crawler:
                    from src.frontier_crawler import crawl_university_frontier

                    _log_home("Running BFS domain/subdomain frontier crawler...")
                    f_res = crawl_university_frontier(
                        university_name=home_uni,
                        target_subjects=[c.course_name for c in missing_syllabi],
                        target_domain=home_domain,
                        openai_client=openai_client,
                        settings=settings,
                        progress_callback=_log_home,
                    )
                    for hc in missing_syllabi:
                        hc_low = hc.course_name.lower().strip()
                        for fc in f_res.extracted_courses:
                            fc_low = fc.course_name.lower().strip()
                            if hc_low in fc_low or fc_low in hc_low:
                                hc.learning_outcomes = fc.learning_outcomes
                                hc.source_url = fc.source_url
                                hc.syllabus_source = "frontier_crawled"
                                break

                working_home = ingestion.enrich_home_courses_with_live_scraping(
                    home_courses=working_home,
                    home_university=home_uni,
                    openai_client=openai_client,
                    tavily_api_key=settings.tavily_api_key,
                    home_domain=home_domain,
                    settings=settings,
                    progress_callback=_log_home,
                    study_field=home_study_field.strip() or None,
                    force_refresh=force_refresh_home,
                )
                if home_cache_dir is not None:
                    saved_cnt = ingestion.save_home_syllabi_to_cache(
                        working_home,
                        home_university=home_uni,
                        cache_dir=home_cache_dir,
                    )
                    if saved_cnt:
                        _log_home(f"Cached {saved_cnt} Home syllabus(i) locally for reuse.")

    # 2B: Host University Resolution (Catalog Discovery + Real Syllabus Verification)
    host_prof = get_university_profile(target_uni)
    catalog_domain_used = (target_domain or "").strip() or (host_prof.official_domain if host_prof else "")
    catalog_source_used = "none"
    discovered_portals: List[str] = []
    resolved_catalog: Optional[catalog_harvester.UniversityCatalog] = None
    catalog_courses_only: List[HostCourse] = []

    norm_target = target_uni.lower()
    manual_for_target = [
        mc.model_copy(update={"embedding": None, "status": "success", "syllabus_source": "manual_input"})
        for mc in (manual_host_courses or [])
        if mc.university.strip().lower() in (norm_target, "manual host university", "")
    ]

    _emit_stage("host_resolve", 0.35, f"**Step 2/4:** Discovering courses & verifying real syllabi for {target_uni}...")

    if use_demo_host_pool is not None:
        catalog_courses_only = [c.model_copy(update={"embedding": None}) for c in use_demo_host_pool]
        catalog_source_used = "demo"
        trace_lines.append(f"Loaded {len(catalog_courses_only)} demo Host courses.")
    elif manual_host_only and manual_for_target:
        catalog_source_used = "manual"
        _emit_stage(
            "host_manual",
            0.35,
            f"**Step 2/4:** Using {len(manual_for_target)} manual Host course(s) for {target_uni}...",
        )
        trace_lines.append(f"Using ONLY {len(manual_for_target)} manually added Host courses (web search skipped).")
    else:
        try:
            catalog = catalog_harvester.harvest_university_catalog(
                university_name=target_uni,
                study_field=study_field.strip() or "Computer Science / Informatics",
                target_domain=(target_domain or "").strip() or None,
                openai_client=openai_client,
                tavily_api_key=settings.tavily_api_key,
                settings=settings,
                force_refresh=force_refresh_catalog,
                catalogs_dir=catalogs_dir,
                progress_callback=_log_catalog,
                home_courses=working_home,
                enrich_syllabi=True,
            )
            resolved_catalog = catalog
            discovered_portals = list(catalog.portal_urls or [])
            catalog_source_used = catalog.source
            catalog_domain_used = catalog.official_domain or catalog_domain_used
            if catalog.courses:
                catalog_courses_only = [c.model_copy(update={"embedding": None}) for c in catalog.courses]
                verified_cnt = sum(
                    1
                    for hc in catalog_courses_only
                    if getattr(hc, "syllabus_source", None)
                    in ("scraped_live", "web_search_verified", "migrated_verified", "manual_input")
                )
                trace_lines.append(
                    f"Catalog Ready ({catalog.source}): {len(catalog_courses_only)} courses "
                    f"({verified_cnt} verified real syllabi) from {catalog.official_domain}."
                )
            else:
                trace_lines.append("Catalog harvester returned 0 courses.")
        except Exception as cat_exc:
            trace_lines.append(f"Catalog harvester ERROR: {cat_exc}")
            _log_catalog(f"Catalog harvester warning ({cat_exc}).")

        if legacy_per_course_fallback and not catalog_courses_only:
            for home_c in working_home:
                results = scraper.scrape_syllabi_for_course(
                    course_name=home_c.course_name,
                    target_university=target_uni,
                    target_domain=(target_domain or "").strip() or None,
                    openai_client=openai_client,
                    tavily_api_key=settings.tavily_api_key,
                    settings=settings,
                    progress_callback=_log_catalog,
                )
                catalog_courses_only.extend(results)

    host_pool: List[HostCourse] = list(catalog_courses_only)
    if manual_for_target and (use_demo_host_pool is None):
        host_pool.extend(manual_for_target)
        if not manual_host_only:
            trace_lines.append(f"Merged {len(manual_for_target)} manually provided Host course(s).")

    deduped_host_pool = deduplicate_host_pool(host_pool)
    successful_host_courses = [h for h in deduped_host_pool if h.status == "success"]
    trace_lines.append(
        f"Deduped Host Pool: {len(deduped_host_pool)} resources ({len(successful_host_courses)} active)."
    )
    for idx, h in enumerate(deduped_host_pool, start=1):
        trace_lines.append(
            f"  [Host #{idx}] {h.course_name} ({h.ects} ECTS) | status={h.status} | syllabus={h.syllabus_source or 'unknown'} ({len((h.learning_outcomes or '').strip())} chars) | {h.source_url or 'N/A'}"
        )

    if not successful_host_courses:
        trace_lines.append("ABORTED: No valid host syllabi extracted.")
        _format_and_write_run_log(
            log_dir=log_dir,
            settings=settings,
            home_uni=home_uni,
            home_domain=home_domain,
            target_uni=target_uni,
            resolved_domain=catalog_domain_used,
            study_field=study_field,
            catalog_source=catalog_source_used,
            force_refresh=force_refresh_catalog,
            trace_lines=trace_lines,
            home_courses=working_home,
            host_pool=deduped_host_pool,
        )
        raise EmptyHostPoolError(
            f"No valid Host courses with syllabi extracted for '{target_uni}'.",
            home_courses=working_home,
            host_pool=deduped_host_pool,
            portal_urls=discovered_portals,
            catalog_source=catalog_source_used,
            resolved_domain=catalog_domain_used,
            trace_lines=trace_lines,
        )

    # Step 3: Dense Vector Embeddings
    _emit_stage("embeddings", 0.80, "**Step 3/4:** Generating dense vector embeddings for learning outcomes...")
    active_embed = embed_fn or embeddings.embed_courses
    try:
        active_embed(working_home, client=openai_client, model=settings.embedding_model)
        active_embed(successful_host_courses, client=openai_client, model=settings.embedding_model)
        trace_lines.append(
            f"Embeddings OK ({settings.embedding_model}) for {len(working_home)} home + {len(successful_host_courses)} host courses."
        )
    except Exception as exc:
        trace_lines.append(f"Embeddings ERROR: {exc}")
        _format_and_write_run_log(
            log_dir=log_dir,
            settings=settings,
            home_uni=home_uni,
            home_domain=home_domain,
            target_uni=target_uni,
            resolved_domain=catalog_domain_used,
            study_field=study_field,
            catalog_source=catalog_source_used,
            force_refresh=force_refresh_catalog,
            trace_lines=trace_lines,
            home_courses=working_home,
            host_pool=deduped_host_pool,
        )
        raise PipelineStageError(
            "embeddings",
            exc,
            home_courses=working_home,
            host_pool=deduped_host_pool,
            portal_urls=discovered_portals,
            catalog_source=catalog_source_used,
            resolved_domain=catalog_domain_used,
            trace_lines=trace_lines,
        ) from exc

    # Step 4: Stage 1 Matching + Safety Net + Stage 2 LLM Judge
    _emit_stage("matching", 0.88, "**Step 4/4:** Stage 1 vector matching & Stage 2 LLM academic evaluation...")
    use_stage2 = bool(enable_llm_reranker and openai_client is not None and use_demo_host_pool is None)
    stage1_top_k = max(settings.top_k_matches, 8) if use_stage2 else settings.top_k_matches

    try:
        report = matcher.match_study_plan(
            home_courses=working_home,
            host_courses_pool=successful_host_courses,
            target_university=target_uni,
            tolerance=settings.default_ects_tolerance,
            top_k=stage1_top_k,
            max_combination_size=settings.max_combination_size,
        )

        # Safety net: verify direct webpage & syllabus for any Rank #1 Host courses still unverified
        if use_demo_host_pool is None and not manual_host_only and catalog_domain_used:
            matched_names = {
                mc.course_name
                for r in report.results
                if r.has_valid_match and r.top_matches
                for mc in r.top_matches[0].host_courses
            }
            winner_pool_refs = [
                h
                for h in successful_host_courses
                if h.course_name in matched_names and getattr(h, "syllabus_source", None) != "manual_input"
            ]
            if winner_pool_refs and catalog_harvester.verify_matched_host_courses(
                matched_host_courses=winner_pool_refs,
                university_name=target_uni,
                official_domain=catalog_domain_used,
                openai_client=openai_client,
                settings=settings,
                tavily_api_key=settings.tavily_api_key,
                progress_callback=_log_catalog,
            ):
                active_rematch = [h for h in successful_host_courses if h.status == "success"]
                for w in winner_pool_refs:
                    w.embedding = None
                active_embed(
                    [w for w in winner_pool_refs if w.status == "success"],
                    client=openai_client,
                    model=settings.embedding_model,
                )
                report = matcher.match_study_plan(
                    home_courses=working_home,
                    host_courses_pool=active_rematch,
                    target_university=target_uni,
                    tolerance=settings.default_ects_tolerance,
                    top_k=stage1_top_k,
                    max_combination_size=settings.max_combination_size,
                )
                trace_lines.append("Post-match safety net updated top matched Host course syllabi/URLs.")
                if resolved_catalog is not None and resolved_catalog.source != "migrated_verified":
                    # Update only courses belonging to the catalog (never persist transient manual session courses)
                    updated_by_name = {h.course_name.lower(): h for h in catalog_courses_only}
                    for w in winner_pool_refs:
                        updated_by_name[w.course_name.lower()] = w
                    resolved_catalog = resolved_catalog.model_copy(
                        update={"courses": list(updated_by_name.values())}
                    )
                    catalog_harvester.save_catalog(resolved_catalog, catalogs_dir=catalogs_dir)

        if use_stage2:
            _emit_stage("stage2", 0.95, "**Step 4/4:** Stage 2 LLM Academic Judge evaluating top candidates...")
            report = matcher.rerank_matches_with_llm(
                report=report,
                openai_client=openai_client,
                settings=settings,
                top_k=settings.top_k_matches,
                max_candidates_per_course=8,
                progress_callback=lambda m: trace_lines.append(m),
            )
    except Exception as exc:
        trace_lines.append(f"Matching ERROR: {exc}")
        _format_and_write_run_log(
            log_dir=log_dir,
            settings=settings,
            home_uni=home_uni,
            home_domain=home_domain,
            target_uni=target_uni,
            resolved_domain=catalog_domain_used,
            study_field=study_field,
            catalog_source=catalog_source_used,
            force_refresh=force_refresh_catalog,
            trace_lines=trace_lines,
            home_courses=working_home,
            host_pool=deduped_host_pool,
        )
        raise PipelineStageError(
            "matching",
            exc,
            home_courses=working_home,
            host_pool=deduped_host_pool,
            portal_urls=discovered_portals,
            catalog_source=catalog_source_used,
            resolved_domain=catalog_domain_used,
            trace_lines=trace_lines,
        ) from exc

    trace_lines.append(
        f"Matching OK: {report.matched_courses_count}/{report.total_home_courses} matched, "
        f"avg_sim={round(report.average_similarity * 100, 1)}%."
    )
    for r in report.results:
        if r.has_valid_match and r.top_matches:
            top = r.top_matches[0]
            hosts_lbl = " + ".join(f"{m.course_name} ({m.ects} ECTS)" for m in top.host_courses)
            trace_lines.append(
                f"  [Match] {r.home_course.course_name} => {hosts_lbl} | final={top.similarity_percentage}% "
                f"(vec={round((top.embedding_similarity or top.similarity_score) * 100, 1)}%, "
                f"llm={round((top.llm_equivalence_score or 0) * 100, 1) if top.llm_equivalence_score is not None else 'N/A'}%)"
            )
    _format_and_write_run_log(
        log_dir=log_dir,
        settings=settings,
        home_uni=home_uni,
        home_domain=home_domain,
        target_uni=target_uni,
        resolved_domain=catalog_domain_used,
        study_field=study_field,
        catalog_source=catalog_source_used,
        force_refresh=force_refresh_catalog,
        trace_lines=trace_lines,
        home_courses=working_home,
        host_pool=deduped_host_pool,
        report=report,
    )
    _emit_stage("complete", 1.0, "✅ **Completed:** Correlation pipeline finished successfully!")

    return CorrelationPipelineResult(
        report=report,
        home_courses=working_home,
        host_pool=deduped_host_pool,
        successful_host_courses=successful_host_courses,
        resolved_catalog=resolved_catalog,
        catalog_source=catalog_source_used,
        resolved_domain=catalog_domain_used,
        portal_urls=discovered_portals,
        trace_lines=trace_lines,
    )
