"""Multi-Objective Course Matching Engine.

Solves the dual-objective course equivalence optimization problem for Erasmus students:
1. Hard Constraint: Subset Sum algorithm identifying single courses and pairs
   satisfying total ECTS == home ECTS ± tolerance.
2. Soft Constraint: Cosine similarity ranking between the Home course learning outcomes
   and single / combined Host course vector embeddings.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import itertools
import logging
import re
from typing import Any, Callable, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.config import PipelineSettings, get_default_settings, parse_structured_output
from src.embeddings import combine_embeddings, cosine_similarity
from src.models import (
    CourseMatchResult,
    ErasmusCorrelationReport,
    HomeCourse,
    HostCourse,
    MatchCandidate,
)

logger = logging.getLogger(__name__)


_CODE_PREFIX_RE = re.compile(r"^\s*\d{3,}[a-z0-9\-]*\s*[-–:]\s*", re.IGNORECASE)
_PAREN_TAG_RE = re.compile(r"\([^)]*\)")
_ITALIAN_SSD_RE = re.compile(r"^[A-Z]{2,6}(?:-[A-Z0-9]+)?/\d{2}(?:/[A-Z])?$", re.IGNORECASE)


def _normalize_course_base_title(name: str) -> str:
    """Strip leading numeric codes and parenthetical tags/editions to compare core course titles."""
    cleaned = _CODE_PREFIX_RE.sub("", name or "")
    cleaned = _PAREN_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_generic_ssd_code(code: Optional[str]) -> bool:
    """Return True if a course_code is actually an Italian disciplinary sector (SSD) like INF/01 or INFO-01/A."""
    clean = (code or "").strip()
    return bool(clean and _ITALIAN_SSD_RE.match(clean))


def _host_identity_key(hc: HostCourse) -> str:
    """Canonical identity key for a HostCourse across languages/editions."""
    code = (hc.course_code or "").strip().lower()
    if code and not _is_generic_ssd_code(code):
        return f"code:{code}"
    url = (hc.source_url or "").strip().rstrip("/").lower()
    if url and "google.com/search" not in url:
        return f"url:{url}"
    return f"title:{_normalize_course_base_title(hc.course_name)}:{hc.ects}"


def _are_duplicate_courses(c1: HostCourse, c2: HostCourse) -> bool:
    """Return True if two HostCourse entries represent the same course or edition/channel."""
    url1 = (c1.source_url or "").strip().rstrip("/").lower()
    url2 = (c2.source_url or "").strip().rstrip("/").lower()
    if url1 and url2 and "google.com/search" not in url1 and url1 == url2:
        return True

    code1 = (c1.course_code or "").strip().lower()
    code2 = (c2.course_code or "").strip().lower()
    if code1 and code2 and not _is_generic_ssd_code(code1) and code1 == code2:
        return True

    title1 = _normalize_course_base_title(c1.course_name)
    title2 = _normalize_course_base_title(c2.course_name)
    if title1 and title2 and title1 == title2:
        return True

    return False


def find_valid_ects_combinations(
    home_ects: int,
    candidate_courses: List[HostCourse],
    tolerance: int = 1,
    max_combination_size: int = 2,
) -> List[Tuple[HostCourse, ...]]:
    """Solve the bounded Subset Sum problem for course credit equivalence.

    Identifies all subsets of size k in [1, max_combination_size] where:
        abs(sum(course.ects for course in subset) - home_ects) <= tolerance

    Deduplication rules:
    - No course is combined with itself or with a duplicate/variant of the same course.
    - Symmetric pairs (A, B) and (B, A) are evaluated once.
    - Host courses with non-positive ECTS are ignored.

    Args:
        home_ects: Target ECTS credits of the student's home course.
        candidate_courses: Pool of candidate host courses.
        tolerance: Allowed deviation in ECTS (typically ±1).
        max_combination_size: Maximum courses permitted in a bundle (default: 2).

    Returns:
        List of course tuples satisfying the hard ECTS constraint.
    """
    valid_combinations: List[Tuple[HostCourse, ...]] = []

    # Filter to only valid courses with positive credits
    usable_courses = [
        c for c in candidate_courses if c.ects > 0 and c.status == "success" and c.embedding is not None
    ]

    for k in range(1, max_combination_size + 1):
        for combo in itertools.combinations(usable_courses, k):
            if k > 1 and any(
                _are_duplicate_courses(combo[i], combo[j])
                for i in range(k)
                for j in range(i + 1, k)
            ):
                continue
            total_ects = sum(c.ects for c in combo)
            if abs(total_ects - home_ects) <= tolerance:
                valid_combinations.append(combo)

    return valid_combinations


def match_single_home_course(
    home_course: HomeCourse,
    host_courses_pool: List[HostCourse],
    tolerance: int = 1,
    top_k: int = 3,
    max_combination_size: int = 2,
) -> CourseMatchResult:
    """Execute multi-objective matching for a single home course against a pool of host courses.

    Steps:
    1. Check prerequisites (embedding presence, valid pool).
    2. Enforce Hard Constraint: find single courses and pairs matching home ECTS ± tolerance.
    3. Enforce Soft Constraint: compute cosine similarity against home course embedding.
       For pairs, the combined vector is computed as the normalized ECTS-weighted centroid.
    4. Rank candidates by similarity score (descending), breaking ties by smallest ECTS delta.
    5. Return top_k matches.

    Args:
        home_course: Target home university course to be matched.
        host_courses_pool: Available host university courses.
        tolerance: Allowed ECTS deviation (default 1).
        top_k: Number of highest-ranking matches to return (default 3).
        max_combination_size: Maximum courses per combination (default 2).

    Returns:
        CourseMatchResult containing the top candidates or diagnostic notes.
    """
    if not isinstance(home_course, HomeCourse) and hasattr(home_course, "model_dump"):
        home_course = HomeCourse.model_validate(home_course.model_dump())

    if home_course.embedding is None:
        return CourseMatchResult(
            home_course=home_course,
            top_matches=[],
            has_valid_match=False,
            diagnostic_note="Home course has no vector embedding.",
        )

    # Step 1: Subset sum hard constraint
    valid_combos = find_valid_ects_combinations(
        home_ects=home_course.ects,
        candidate_courses=host_courses_pool,
        tolerance=tolerance,
        max_combination_size=max_combination_size,
    )

    if not valid_combos:
        # Provide diagnostic feedback on why no match was possible
        active_host_ects = [c.ects for c in host_courses_pool if c.status == "success"]
        diagnostic = (
            f"No combinations of up to {max_combination_size} host courses satisfied the ECTS constraint: "
            f"Target {home_course.ects} ± {tolerance} ECTS. "
            f"Available host ECTS values: {sorted(active_host_ects)}."
        )
        return CourseMatchResult(
            home_course=home_course,
            top_matches=[],
            has_valid_match=False,
            diagnostic_note=diagnostic,
        )

    # Step 2: Soft constraint - Semantic similarity computation
    candidates: List[MatchCandidate] = []

    for combo in valid_combos:
        total_host_ects = sum(c.ects for c in combo)
        ects_diff = total_host_ects - home_course.ects

        if len(combo) == 1:
            # Single course match
            host_course = combo[0]
            sim = cosine_similarity(home_course.embedding, host_course.embedding)  # type: ignore[arg-type]
            match_type = "single"
            rationale = (
                f"Direct 1-to-1 match with '{host_course.course_name}' ({host_course.ects} ECTS). "
                f"ECTS delta: {ects_diff:+d}."
            )
        else:
            # Multi-course bundle (k=2 or k=3)
            combo_embeddings = [c.embedding for c in combo]  # type: ignore[misc]
            combo_weights = [float(c.ects) for c in combo]
            bundled_embedding = combine_embeddings(combo_embeddings, weights=combo_weights)
            sim = cosine_similarity(home_course.embedding, bundled_embedding)
            match_type = "pair" if len(combo) == 2 else "bundle"
            names = " + ".join(f"'{c.course_name}' ({c.ects} ECTS)" for c in combo)
            rationale = (
                f"Curricular combination of {len(combo)} courses: {names}. "
                f"Total: {total_host_ects} ECTS (delta: {ects_diff:+d})."
            )

        candidate = MatchCandidate(
            host_courses=list(combo),
            total_host_ects=total_host_ects,
            ects_difference=ects_diff,
            similarity_score=round(sim, 4),
            embedding_similarity=round(sim, 4),
            match_type=match_type,
            rationale=rationale,
        )
        candidates.append(candidate)

    # Step 3: Multi-objective ranking using shared scoring helper
    def _rank_key(cand: MatchCandidate) -> tuple[float, float, int, int]:
        return (
            round(_candidate_effective_score(cand), 6),
            cand.similarity_score,
            -abs(cand.ects_difference),
            1 if cand.match_type == "single" else 0,
        )

    candidates.sort(key=_rank_key, reverse=True)

    top_matches = candidates[:top_k]

    return CourseMatchResult(
        home_course=home_course,
        top_matches=top_matches,
        has_valid_match=len(top_matches) > 0,
        diagnostic_note=None,
    )


_UNVERIFIED_SOURCES = {"catalog_summary", "checked_summary_only", "unverified_summary"}


def _candidate_effective_score(cand: MatchCandidate) -> float:
    all_verified = all(
        getattr(hc, "syllabus_source", None) not in _UNVERIFIED_SOURCES
        for hc in cand.host_courses
    )
    bonus = 0.08 if (all_verified and cand.similarity_score >= 0.30) else 0.0
    if cand.match_type != "single":
        excess = max(0, abs(cand.ects_difference) - 2)
        extra_size_penalty = max(0, len(cand.host_courses) - 2) * 0.03
        pair_penalty = 0.02 + 0.06 * excess + extra_size_penalty
    else:
        pair_penalty = 0.0
    return cand.similarity_score + bonus - pair_penalty


def _build_dp_candidate_slice(cands: List[MatchCandidate], min_singles: int = 6) -> List[MatchCandidate]:
    """Ensure the DP optimizer sees top singles, tight bundles, and closest-ECTS options."""
    target_cap = max(10, min_singles + 4)
    if len(cands) <= target_cap:
        return cands
    singles = [c for c in cands if c.match_type == "single"][:max(6, min_singles)]
    tight_bundles = [c for c in cands if c.match_type != "single" and abs(c.ects_difference) <= 3][:4]
    closest_ects = sorted(cands, key=lambda c: (abs(c.ects_difference), -c.similarity_score))[:4]
    seen_keys: set[tuple[str, tuple[str, ...]]] = set()
    merged: List[MatchCandidate] = []
    for c in [*cands[:4], *singles, *tight_bundles, *closest_ects]:
        k = (c.match_type, tuple(h.course_name for h in c.host_courses))
        if k not in seen_keys:
            seen_keys.add(k)
            merged.append(c)
    return merged


def _solve_sum_only_dp(
    dp_slices: list[list[MatchCandidate]],
    total_home_ects: int,
    tolerance: int,
) -> tuple[list[int], bool, str | None]:
    """Fallback sum-only DP used only when a disjoint Host assignment is impossible."""
    dp: dict[int, tuple[float, list[int]]] = {0: (0.0, [])}
    for cands in dp_slices:
        next_dp: dict[int, tuple[float, list[int]]] = {}
        for cur_sum, (cur_score, cur_path) in dp.items():
            for idx, cand in enumerate(cands):
                new_sum = cur_sum + cand.total_host_ects
                new_score = cur_score + _candidate_effective_score(cand)
                prev = next_dp.get(new_sum)
                if prev is None or new_score > prev[0]:
                    next_dp[new_sum] = (new_score, cur_path + [idx])
        dp = next_dp

    feasible = [
        (score, -abs(s - total_home_ects), s, path)
        for s, (score, path) in dp.items()
        if abs(s - total_home_ects) <= tolerance
    ]
    if feasible:
        _, _, _, best_path = max(feasible)
        return best_path, True, None

    closest = [
        (-abs(s - total_home_ects), score, s, path)
        for s, (score, path) in dp.items()
    ]
    _, _, best_sum, best_path = max(closest)
    diag = (
        f"Best achievable study-plan ECTS total is {best_sum} vs {total_home_ects} Home ECTS "
        f"(delta {best_sum - total_home_ects:+d}, outside ±{tolerance} ECTS plan tolerance)."
    )
    return best_path, False, diag


def _solve_disjoint_dp(
    dp_slices: list[list[MatchCandidate]],
    total_home_ects: int,
    tolerance: int,
    beam_per_sum: int = 48,
) -> tuple[list[int] | None, bool, str | None]:
    """Optimize plan ECTS & semantic score while ensuring no Host course is reused across Home courses."""
    host_bit_map: dict[str, int] = {}
    cand_masks: list[list[int]] = []
    for cands in dp_slices:
        masks_for_course: list[int] = []
        for cand in cands:
            mask = 0
            for hc in cand.host_courses:
                key = _host_identity_key(hc)
                bit = host_bit_map.get(key)
                if bit is None:
                    bit = 1 << len(host_bit_map)
                    host_bit_map[key] = bit
                mask |= bit
            masks_for_course.append(mask)
        cand_masks.append(masks_for_course)

    # Map ects_sum -> {used_mask: (best_score, path)}
    dp: dict[int, dict[int, tuple[float, list[int]]]] = {0: {0: (0.0, [])}}
    for pos, cands in enumerate(dp_slices):
        next_dp: dict[int, dict[int, tuple[float, list[int]]]] = {}
        for cur_sum, mask_dict in dp.items():
            for cur_mask, (cur_score, cur_path) in mask_dict.items():
                for idx, cand in enumerate(cands):
                    cmask = cand_masks[pos][idx]
                    if cur_mask & cmask:
                        continue
                    new_sum = cur_sum + cand.total_host_ects
                    new_score = cur_score + _candidate_effective_score(cand)
                    new_mask = cur_mask | cmask
                    sum_bucket = next_dp.setdefault(new_sum, {})
                    prev = sum_bucket.get(new_mask)
                    if prev is None or new_score > prev[0]:
                        sum_bucket[new_mask] = (new_score, cur_path + [idx])

        if not next_dp:
            return None, False, None

        if beam_per_sum > 0:
            for s, sum_bucket in next_dp.items():
                if len(sum_bucket) > beam_per_sum:
                    top_entries = sorted(sum_bucket.items(), key=lambda kv: kv[1][0], reverse=True)[:beam_per_sum]
                    next_dp[s] = dict(top_entries)
        dp = next_dp

    feasible: list[tuple[float, int, int, list[int]]] = []
    all_states: list[tuple[int, float, int, list[int]]] = []
    for s, mask_dict in dp.items():
        for score, path in mask_dict.values():
            all_states.append((-abs(s - total_home_ects), score, s, path))
            if abs(s - total_home_ects) <= tolerance:
                feasible.append((score, -abs(s - total_home_ects), s, path))

    if feasible:
        _, _, _, best_path = max(feasible)
        return best_path, True, None

    if all_states:
        _, _, best_sum, best_path = max(all_states)
        diag = (
            f"Best achievable study-plan ECTS total is {best_sum} vs {total_home_ects} Home ECTS "
            f"(delta {best_sum - total_home_ects:+d}, outside ±{tolerance} ECTS plan tolerance)."
        )
        return best_path, False, diag

    return None, False, None


def _finalize_study_plan_report(
    results: List[CourseMatchResult],
    target_university: str,
    total_home_ects: int,
    tolerance: int,
    top_k: int,
) -> ErasmusCorrelationReport:
    """Apply plan-wide disjoint-host & ECTS DP optimization, trim alternatives to top_k, and build metrics."""
    matched_indices = [i for i, r in enumerate(results) if r.has_valid_match and r.top_matches]
    plan_within_tol = True
    plan_diag: str | None = None

    if matched_indices:
        greedy_ects = sum(results[i].top_matches[0].total_host_ects for i in matched_indices)
        greedy_keys = [
            _host_identity_key(hc)
            for i in matched_indices
            for hc in results[i].top_matches[0].host_courses
        ]
        has_host_collision = len(greedy_keys) != len(set(greedy_keys))

        if abs(greedy_ects - total_home_ects) > tolerance or has_host_collision:
            dp_slices = [
                _build_dp_candidate_slice(results[i].top_matches, min_singles=max(6, len(matched_indices) + 2))
                for i in matched_indices
            ]
            best_path, plan_within_tol, plan_diag = _solve_disjoint_dp(
                dp_slices=dp_slices,
                total_home_ects=total_home_ects,
                tolerance=tolerance,
            )
            if best_path is None:
                best_path, plan_within_tol, plan_diag = _solve_sum_only_dp(
                    dp_slices=dp_slices,
                    total_home_ects=total_home_ects,
                    tolerance=tolerance,
                )

            for pos, i in enumerate(matched_indices):
                chosen_cand = dp_slices[pos][best_path[pos]]
                cands = results[i].top_matches
                chosen_key = (chosen_cand.match_type, tuple(h.course_name for h in chosen_cand.host_courses))
                if (cands[0].match_type, tuple(h.course_name for h in cands[0].host_courses)) != chosen_key:
                    reordered = [chosen_cand] + [
                        c for c in cands
                        if (c.match_type, tuple(h.course_name for h in c.host_courses)) != chosen_key
                    ]
                    results[i].top_matches = reordered

    matched_count = 0
    similarity_accum = 0.0
    total_matched_host_ects = 0
    for r in results:
        if r.top_matches:
            # Keep DP-chosen #1 first, and order alternatives (#2, #3...) cleanly by descending score
            alternatives = sorted(
                r.top_matches[1:],
                key=lambda c: (
                    round(c.similarity_score, 4),
                    -abs(c.ects_difference),
                    1 if c.match_type == "single" else 0,
                ),
                reverse=True,
            )
            r.top_matches = [r.top_matches[0], *alternatives][:top_k]
        if r.has_valid_match and r.top_matches:
            matched_count += 1
            similarity_accum += r.top_matches[0].similarity_score
            total_matched_host_ects += r.top_matches[0].total_host_ects

    avg_sim = (similarity_accum / matched_count) if matched_count > 0 else 0.0
    plan_delta = total_matched_host_ects - total_home_ects
    if matched_count > 0 and abs(plan_delta) > tolerance:
        plan_within_tol = False
        if not plan_diag:
            plan_diag = (
                f"Study-plan ECTS total is {total_matched_host_ects} vs {total_home_ects} Home ECTS "
                f"(delta {plan_delta:+d}, outside ±{tolerance} ECTS plan tolerance)."
            )

    return ErasmusCorrelationReport(
        target_university=target_university,
        total_home_courses=len(results),
        matched_courses_count=matched_count,
        average_similarity=round(avg_sim, 4),
        total_home_ects=total_home_ects,
        total_matched_host_ects=total_matched_host_ects,
        plan_ects_delta=plan_delta,
        plan_ects_tolerance=tolerance,
        plan_ects_within_tolerance=plan_within_tol,
        plan_diagnostic_note=plan_diag,
        results=results,
    )


def match_study_plan(
    home_courses: List[HomeCourse],
    host_courses_pool: List[HostCourse],
    target_university: str,
    tolerance: int = 9,
    top_k: int = 3,
    max_combination_size: int = 2,
) -> ErasmusCorrelationReport:
    """Execute Stage-1 correlation pipeline across all home courses in a study plan.

    Enforces `tolerance` as a **study-plan-wide** ECTS budget:
        abs(sum(selected_host_ects) - sum(home_ects)) <= tolerance
    while allowing individual courses to deviate flexibly when compensated across the plan.
    """
    safe_home_courses = [
        c if isinstance(c, HomeCourse) else (HomeCourse.model_validate(c.model_dump()) if hasattr(c, "model_dump") else c)
        for c in home_courses
    ]
    safe_host_courses = [
        h if isinstance(h, HostCourse) else (HostCourse.model_validate(h.model_dump()) if hasattr(h, "model_dump") else h)
        for h in host_courses_pool
    ]

    total_home_ects = sum(c.ects for c in safe_home_courses)
    per_course_pool_tol = max(tolerance, total_home_ects)
    candidate_pool_k = max(top_k * 10, 40)

    results: List[CourseMatchResult] = []
    for home_c in safe_home_courses:
        match_res = match_single_home_course(
            home_course=home_c,
            host_courses_pool=safe_host_courses,
            tolerance=per_course_pool_tol,
            top_k=candidate_pool_k,
            max_combination_size=max_combination_size,
        )
        results.append(match_res)

    return _finalize_study_plan_report(
        results=results,
        target_university=target_university,
        total_home_ects=total_home_ects,
        tolerance=tolerance,
        top_k=top_k,
    )


class _CandidateJudgment(BaseModel):
    candidate_index: int = Field(..., ge=0)
    equivalence_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Academic syllabus overlap score (0-100): 90+ identical/direct match, 70-89 strong overlap, 40-69 partial, 0-39 unrelated.",
    )
    reasoning: str = Field(
        ...,
        description="One very short sentence (max 15 words) explaining why this match fits and main gap if any.",
    )


class _CourseRerankResponse(BaseModel):
    judgments: List[_CandidateJudgment] = Field(default_factory=list)


_SHORTLIST_NOISE = {
    "the", "and", "for", "with", "from", "into", "course", "unit", "module", "syllabus",
    "introduction", "advanced", "foundations", "fundamentals", "systems", "methods", "models",
    "di", "del", "della", "dei", "degli", "per", "con", "corso", "de", "do", "da", "em", "para",
}


def _build_stage2_shortlist(
    home_course: HomeCourse,
    cands: List[MatchCandidate],
    max_candidates: int,
) -> List[MatchCandidate]:
    """Select top Stage-1 candidates plus any title-relevant matches so non-English or short syllabi aren't starved."""
    if len(cands) <= max_candidates:
        return list(cands)

    base_slice = _build_dp_candidate_slice(cands)
    home_tokens = {
        w for w in re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", home_course.course_name.lower())
        if w not in _SHORTLIST_NOISE and not w.isdigit()
    }

    lexical_hits: list[tuple[int, float, MatchCandidate]] = []
    if home_tokens:
        for cand in cands:
            cand_text = " ".join(_normalize_course_base_title(h.course_name) for h in cand.host_courses)
            cand_tokens = set(cand_text.split())
            overlap = len(home_tokens & cand_tokens)
            if overlap == 0:
                # Prefix / stem check for cross-lingual cognate titles (e.g. processamento vs processing)
                overlap = sum(
                    1 for ht in home_tokens
                    if any(len(ht) >= 5 and len(ct) >= 5 and ht[:5] == ct[:5] for ct in cand_tokens)
                )
            if overlap > 0:
                lexical_hits.append((overlap, cand.similarity_score, cand))

    lexical_hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
    lex_cands = [item[2] for item in lexical_hits[:2]]

    merged: List[MatchCandidate] = []
    seen_keys: set[tuple[str, tuple[str, ...]]] = set()
    # Reserve up to 2 slots for lexical/cross-lingual hits, fill remaining from base_slice and full cands
    ordered_sources = [*base_slice[: max(1, max_candidates - len(lex_cands))], *lex_cands, *base_slice, *cands]
    for cand in ordered_sources:
        k = (cand.match_type, tuple(h.course_name for h in cand.host_courses))
        if k not in seen_keys:
            seen_keys.add(k)
            merged.append(cand)
        if len(merged) >= max_candidates:
            break
    return merged


_TOPIC_DETAIL_RE = re.compile(
    r"(?:course\s+content|topics?\s*(?:covered|include)|learning\s+outcomes|upon\s+completion|"
    r"knowledge:|skills:|obiettivi\s+formativi|programma|contenuti|conte[uú]dos|modules?:|"
    r"(?:^|\s)1[\.\)]\s)",
    re.IGNORECASE,
)


def _is_thin_overview_syllabus(text: str, source_url: str = "") -> bool:
    """Return True if a Host syllabus is only a short generic/marketing overview lacking topic details."""
    clean = (text or "").strip()
    if not clean:
        return True
    if "/courseware/" in (source_url or "").lower() and len(clean) < 650:
        return True
    has_structured_list = bool(_TOPIC_DETAIL_RE.search(clean)) and (
        clean.count(",") + clean.count(";") + clean.count("\n") >= 3 or len(clean) >= 260
    )
    if len(clean) < 450 and not has_structured_list:
        return True
    return False


def rerank_matches_with_llm(
    report: ErasmusCorrelationReport,
    openai_client: Any,
    settings: Optional[PipelineSettings] = None,
    top_k: int = 3,
    max_candidates_per_course: int = 8,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> ErasmusCorrelationReport:
    """Stage-2 LLM Academic Reranker: judge true syllabus equivalence across top Stage-1 candidates.

    Runs one structured chat call per matched Home course in parallel (no web search), weights
    LLM syllabus judgment (95%) with Stage-1 vector similarity (5% tie-breaker), attaches
    topic-level rationale, and re-runs the study-plan ECTS DP optimizer.
    """
    if not openai_client or not report.results:
        return report

    cfg = settings or get_default_settings()
    matched_results = [r for r in report.results if r.has_valid_match and r.top_matches]
    if not matched_results:
        return report

    if progress_callback:
        progress_callback(f"Stage-2 LLM Judge: evaluating academic equivalence for {len(matched_results)} Home courses...")

    sys_prompt = (
        "You are an Erasmus+ Academic Recognition Coordinator evaluating course syllabus equivalence.\n"
        "For ONE Home course and a shortlist of Host candidates, score EACH candidate from 0 to 100 on true academic syllabus overlap:\n"
        "- 90-100: Direct equivalence (covers virtually the same core theory, methods, and scope).\n"
        "- 70-89: Strong match (covers most core topics; minor differences).\n"
        "- 40-69: Partial overlap (adjacent area; significant missing core topics).\n"
        "- 0-39: Unrelated or superficial keyword overlap (e.g., Algorithms vs NLP, Algorithms vs Game Theory, IT Law vs Deep Learning).\n"
        "IMPORTANT (Missing Topic Details): If a Host syllabus is only a brief/generic marketing overview or courseware blurb "
        "WITHOUT an explicit list of concrete technical topics, methods, or modules (e.g., only saying 'covers latest trends' or "
        "'modern approaches'), DO NOT award 70+ based on the course title alone. Cap it in 45-65 and state in reasoning that detailed topics are missing.\n"
        "For multi-course bundles (pair/bundle): ONLY score high if ALL courses in the bundle cover genuinely distinct, complementary sub-topics needed for the Home course AND combined ECTS is reasonable; if they are variants/editions of the same course or bloat ECTS far beyond the Home course, score the bundle BELOW the single course.\n"
        "Return a judgment for EVERY candidate_index; keep reasoning ultra-short (max 15 words, 1 crisp sentence explaining why it fits)."
    )

    def _judge_single_course(res: CourseMatchResult) -> None:
        home_c = res.home_course
        # Evaluate a diverse slice (top singles + bundles + cross-lingual title matches) up to max_candidates_per_course
        shortlist = _build_stage2_shortlist(home_c, res.top_matches, max_candidates_per_course)
        if not shortlist:
            return

        home_out = (home_c.learning_outcomes or "").strip()[:1400] or "[Title-only — no Home syllabus available]"
        cand_blocks: list[str] = []
        for idx, cand in enumerate(shortlist):
            parts = []
            for hc in cand.host_courses:
                raw_out = (hc.learning_outcomes or "").strip()
                hc_out = raw_out[:800] or "[No syllabus details]"
                thin_tag = " [Brief/generic overview only — detailed topic list missing]" if _is_thin_overview_syllabus(raw_out, hc.source_url or "") else ""
                parts.append(f"  - {hc.course_name} ({hc.ects} ECTS){thin_tag}: {hc_out}")
            cand_blocks.append(
                f"Candidate [{idx}] ({cand.match_type}, {cand.total_host_ects} ECTS, vector_sim={round(cand.similarity_score * 100, 1)}%):\n"
                + "\n".join(parts)
            )

        usr_prompt = (
            f"HOME COURSE: {home_c.course_name} ({home_c.ects} ECTS)\n"
            f"Home Syllabus: {home_out}\n\n"
            "HOST CANDIDATES:\n" + "\n\n".join(cand_blocks)
        )

        try:
            judged = parse_structured_output(
                client=openai_client,
                model=cfg.chat_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ],
                response_format=_CourseRerankResponse,
                temperature=0.0,
                max_tokens=1500,
                use_web_search=False,
            )
        except Exception as exc:
            logger.warning("Stage-2 LLM reranking skipped for '%s': %s", home_c.course_name, exc)
            return

        by_idx = {j.candidate_index: j for j in getattr(judged, "judgments", [])}
        if not by_idx:
            return

        for idx, cand in enumerate(shortlist):
            j = by_idx.get(idx)
            if j is None:
                continue
            embed_sim = cand.embedding_similarity if cand.embedding_similarity is not None else cand.similarity_score
            llm_sim = max(0.0, min(1.0, j.equivalence_score / 100.0))
            hybrid_sim = round(0.95 * llm_sim + 0.05 * max(0.0, embed_sim), 4)
            cand.embedding_similarity = round(embed_sim, 4)
            cand.llm_equivalence_score = round(llm_sim, 4)
            cand.similarity_score = hybrid_sim
            cand.rationale = (
                f"{j.reasoning.strip()} "
                f"(LLM Judge: {j.equivalence_score}%, Vector: {round(max(0.0, embed_sim) * 100, 1)}%)"
            )

        # Keep strictly the Stage-2 judged shortlist (already diversified across singles & tight pairs)
        # so unjudged tail entries with raw vector scores cannot sneak back in via DP or top-k.
        shortlist.sort(
            key=lambda c: (
                round(_candidate_effective_score(c), 6),
                c.similarity_score,
                -abs(c.ects_difference),
                1 if c.match_type == "single" else 0,
            ),
            reverse=True,
        )
        res.top_matches = shortlist

    with ThreadPoolExecutor(max_workers=min(4, len(matched_results))) as pool:
        futs = [pool.submit(_judge_single_course, res) for res in matched_results]
        for fut in futs:
            try:
                fut.result()
            except Exception as exc:
                logger.warning("Stage-2 worker failed: %s", exc)

    total_home_ects = report.total_home_ects or sum(r.home_course.ects for r in report.results)
    return _finalize_study_plan_report(
        results=report.results,
        target_university=report.target_university,
        total_home_ects=total_home_ects,
        tolerance=report.plan_ects_tolerance,
        top_k=top_k,
    )

