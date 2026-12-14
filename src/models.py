"""Data schemas and domain models for the Erasmus Syllabus Correlation System.

All models utilize Pydantic V2 for strict runtime validation, serialization,
and seamless integration with OpenAI structured outputs.
"""

from __future__ import annotations

from typing import Any, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator


class Course(BaseModel):
    """Base domain model representing an academic course."""

    course_name: str = Field(
        ...,
        min_length=2,
        description="Official name or title of the academic course.",
    )
    ects: int = Field(
        ...,
        ge=1,
        le=60,
        description="Total ECTS credits awarded upon successful completion.",
    )
    learning_outcomes: str = Field(
        default="",
        description=(
            "Detailed description of topics covered, competencies acquired, "
            "and learning outcomes. Can be empty if not available in document or online."
        ),
    )
    embedding: Optional[List[float]] = Field(
        default=None,
        description="Dense vector embedding of the learning outcomes.",
        repr=False,
    )

    @field_validator("ects", mode="before")
    @classmethod
    def sanitize_ects(cls, value: Any) -> int:
        """Ensure ECTS is a realistic single-course credit value (1 to 30).
        
        If an extracted number is outside 1..30 (e.g. 80 hours or degree threshold),
        it safely normalizes to 6 ECTS.
        """
        try:
            val = int(value)
            if 1 <= val <= 30:
                return val
            return 6
        except Exception:
            return 6

    @field_validator("course_name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        """Strip unnecessary whitespace and normalize casing."""
        return " ".join(value.strip().split())


class HomeCourse(Course):
    """Course extracted from the student's Home University study plan or transcript."""

    course_code: Optional[str] = Field(
        default=None,
        description="Official course code/identifier if available (e.g. CS-301).",
    )
    source_page: Optional[int] = Field(
        default=None,
        description="Page index within the uploaded PDF where the course was located.",
    )
    source_url: Optional[str] = Field(
        default=None,
        description="Official webpage URL if scraped live from Home University.",
    )
    syllabus_source: Optional[str] = Field(
        default="not_found",
        description="Source of syllabus ('scraped_live', 'pdf_extracted', 'not_found', 'cached').",
    )

    @property
    def has_syllabus(self) -> bool:
        """True if a non-empty, authentic syllabus text is available."""
        return bool(self.learning_outcomes and len(self.learning_outcomes.strip()) >= 20)


class HomeStudyPlan(BaseModel):
    """Structured collection of courses extracted from the student's home study plan PDF."""

    model_config = ConfigDict(extra="ignore")

    student_name: Optional[str] = Field(
        default=None,
        description="Name of the student if identified in the document.",
    )
    student_id: Optional[str] = Field(
        default=None,
        description="Student matricola / identification number.",
    )
    student_program: Optional[str] = Field(
        default=None,
        description="Inferred or explicitly stated degree/program of study.",
    )
    academic_year: Optional[str] = Field(
        default=None,
        description="Academic year or semester if present in the document.",
    )
    total_cfu: Optional[int] = Field(
        default=None,
        description="Total CFU / ECTS credits across all courses in the plan.",
    )
    courses: List[HomeCourse] = Field(
        default_factory=list,
        description="List of extracted individual academic courses.",
    )


class HostCourse(Course):
    """Academic course scraped or harvested from the target Host University catalog."""

    course_code: Optional[str] = Field(
        default=None,
        description="Official course code/identifier if available (e.g. KIV/ANLP, EIC0012).",
    )
    source_url: str = Field(
        ...,
        description="URL of the syllabus or catalog webpage.",
    )
    university: str = Field(
        ...,
        description="Name of the target host university.",
    )
    status: Literal["success", "login_required", "empty_content", "irrelevant", "error", "not_found"] = Field(
        default="success",
        description="Status flag indicating outcome of extraction.",
    )
    status_message: Optional[str] = Field(
        default=None,
        description="Diagnostic explanation when status is not 'success'.",
    )
    syllabus_source: Optional[str] = Field(
        default=None,
        description="Provenance of syllabus content ('scraped_live', 'web_search_verified', 'catalog_summary', 'migrated_verified', 'unverified_summary').",
    )


class HostSyllabusExtraction(BaseModel):
    """Structured schema used by LLM to parse raw webpage content into host course data."""

    is_course_syllabus: bool = Field(
        ...,
        description=(
            "True if the page contains a specific course syllabus, module handbook, "
            "or course description. False if general directory, home page, or irrelevant."
        ),
    )
    course_name: Optional[str] = Field(
        default=None,
        description="Official name of the course as stated in the syllabus.",
    )
    ects: Optional[int] = Field(
        default=None,
        description="Number of ECTS credits or credit points mentioned in the text.",
    )

    @field_validator("ects", mode="before")
    @classmethod
    def sanitize_extracted_ects(cls, value: Any) -> Optional[int]:
        if value is None:
            return None
        try:
            val = int(value)
            if 1 <= val <= 30:
                return val
            return 6
        except Exception:
            return None
    detailed_learning_outcomes: Optional[str] = Field(
        default=None,
        description=(
            "Verbatim or synthesized list of learning outcomes, competencies, "
            "and syllabus contents."
        ),
    )
    is_protected_or_login_wall: bool = Field(
        default=False,
        description="True if the webpage is gated behind Shibboleth, CAS, SSO, or a login form.",
    )
    is_target_course: bool = Field(
        default=True,
        description=(
            "True if this webpage describes the requested target course (or its direct translation/equivalent). "
            "False if it describes a completely different or unrelated course (e.g. Introductory Programming when looking for Advanced Algorithms)."
        ),
    )
    failure_reason: Optional[str] = Field(
        default=None,
        description="Diagnostic reason if extraction could not be completed successfully.",
    )


class DiscoveredHostCourseItem(BaseModel):
    """A course catalog entry identified by the Academic Catalog Agent."""

    course_code: Optional[str] = Field(
        default=None,
        description="Official course code/identifier (e.g. KIV/DB1, CS-301).",
    )
    course_name: str = Field(
        ...,
        min_length=2,
        description="Official course title in English or local language.",
    )
    ects: int = Field(
        ...,
        ge=1,
        le=60,
        description="ECTS credits allocated to this course (typically 3 to 12, up to 60 for thesis).",
    )
    learning_outcomes: str = Field(
        default="",
        description="Syllabus topics, competencies, or brief summary actually found on retrieved university pages (leave brief/empty if syllabus page was not read).",
    )
    source_url: Optional[str] = Field(
        default=None,
        description="Exact course/syllabus URL or university study plan URL seen in search results (leave empty if not directly observed).",
    )


class UniversitySearchStrategy(BaseModel):
    """Dynamic academic intelligence plan generated by LLM for any university worldwide."""

    official_domain: str = Field(
        ...,
        description="Official root web domain of the institution, e.g. 'aalto.fi', 'zcu.cz', 'tum.de', 'upv.es'.",
    )
    country: Optional[str] = Field(
        default=None,
        description="Country where the university is located, e.g. 'Finland', 'Czech Republic', 'Spain'.",
    )
    local_syllabus_keywords: List[str] = Field(
        default_factory=lambda: ["syllabus", "ECTS", "course"],
        description="Local academic terminology used on their website for course syllabus and modules.",
    )
    relevant_faculty_keywords: List[str] = Field(
        default_factory=lambda: ["computer science", "informatics", "engineering"],
        description="Faculty or department names/acronyms for computing and engineering.",
    )


class MultilingualCourseTitles(BaseModel):
    """Academic course titles formulated across English and the target university local language."""

    english_title: str = Field(
        ...,
        description="Standard international university course title in English (e.g. 'Algorithms and Complexity', 'Operating Systems').",
    )
    local_title: Optional[str] = Field(
        default=None,
        description="Course title in the primary language of instruction of the target university (e.g. German for Germany, Spanish for Spain, French for France, Italian for Italy). None if identical to English.",
    )
    target_language: str = Field(
        default="English",
        description="Primary language of instruction at the destination university (e.g. 'German', 'Spanish', 'French', 'Italian', 'English').",
    )


class MatchCandidate(BaseModel):
    """A viable match candidate (single course or multi-course bundle) satisfying ECTS constraints."""

    host_courses: List[HostCourse] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="The host course or bundle of host courses matching the home course.",
    )
    total_host_ects: int = Field(
        ...,
        ge=1,
        description="Sum of ECTS credits for the matched host course(s).",
    )
    ects_difference: int = Field(
        ...,
        description="Signed difference: total_host_ects - home_course_ects.",
    )
    similarity_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Final alignment score (hybrid Stage-2 + vector score when reranked, else cosine similarity).",
    )
    embedding_similarity: Optional[float] = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Original Stage-1 cosine similarity score before Stage-2 LLM reranking.",
    )
    llm_equivalence_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Stage-2 LLM academic equivalence score (0.0 to 1.0).",
    )
    match_type: Literal["single", "pair", "bundle"] = Field(
        ...,
        description="Indicates whether this candidate is a single course, pair (2), or bundle (3).",
    )
    rationale: Optional[str] = Field(
        default=None,
        description="Brief summary explaining conceptual and topical overlap.",
    )

    @field_validator("host_courses", mode="before")
    @classmethod
    def coerce_host_courses(cls, v: Any) -> Any:
        if isinstance(v, list):
            return [
                item if isinstance(item, HostCourse)
                else (item.model_dump() if hasattr(item, "model_dump") else (vars(item) if hasattr(item, "__dict__") and not isinstance(item, dict) else item))
                for item in v
            ]
        return v

    @computed_field
    @property
    def similarity_percentage(self) -> float:
        """Normalized similarity percentage (0% to 100%)."""
        clipped = max(0.0, min(1.0, self.similarity_score))
        return round(clipped * 100.0, 1)


class CourseMatchResult(BaseModel):
    """Aggregate matching results for one home university course."""

    home_course: HomeCourse
    top_matches: List[MatchCandidate] = Field(
        default_factory=list,
        description="Top matching candidates sorted in descending order of similarity score.",
    )
    has_valid_match: bool = Field(
        default=False,
        description="True if at least one candidate satisfied ECTS and semantic criteria.",
    )
    diagnostic_note: Optional[str] = Field(
        default=None,
        description="Diagnostic explanation when no valid candidates could be formed.",
    )

    @field_validator("home_course", mode="before")
    @classmethod
    def coerce_home_course(cls, v: Any) -> Any:
        if isinstance(v, HomeCourse):
            return v
        if hasattr(v, "model_dump"):
            return v.model_dump()
        if hasattr(v, "__dict__"):
            return vars(v)
        return v


class ErasmusCorrelationReport(BaseModel):
    """Overall study plan correlation report for Erasmus learning agreement preparation."""

    target_university: str = Field(
        ...,
        description="Target host university name.",
    )
    total_home_courses: int = Field(
        ...,
        ge=0,
        description="Total home courses submitted.",
    )
    matched_courses_count: int = Field(
        ...,
        ge=0,
        description="Number of home courses successfully matched to host courses.",
    )
    average_similarity: float = Field(
        default=0.0,
        description="Average similarity score across all top-ranked matches.",
    )
    total_home_ects: int = Field(
        default=0,
        ge=0,
        description="Sum of ECTS credits across all submitted home courses.",
    )
    total_matched_host_ects: int = Field(
        default=0,
        ge=0,
        description="Sum of ECTS credits across selected Rank #1 host matches.",
    )
    plan_ects_delta: int = Field(
        default=0,
        description="Signed study-plan ECTS deviation: total_matched_host_ects - total_home_ects.",
    )
    plan_ects_tolerance: int = Field(
        default=9,
        ge=0,
        description="Allowed total ECTS deviation across the entire study plan (±).",
    )
    plan_ects_within_tolerance: bool = Field(
        default=True,
        description="True when abs(plan_ects_delta) <= plan_ects_tolerance.",
    )
    plan_diagnostic_note: Optional[str] = Field(
        default=None,
        description="Diagnostic warning if no plan-wide selection satisfied the ECTS tolerance.",
    )
    results: List[CourseMatchResult] = Field(
        default_factory=list,
        description="Detailed match results for each home course.",
    )

    @field_validator("results", mode="before")
    @classmethod
    def coerce_results(cls, v: Any) -> Any:
        if isinstance(v, list):
            return [
                item if isinstance(item, CourseMatchResult)
                else (item.model_dump() if hasattr(item, "model_dump") else (vars(item) if hasattr(item, "__dict__") and not isinstance(item, dict) else item))
                for item in v
            ]
        return v

