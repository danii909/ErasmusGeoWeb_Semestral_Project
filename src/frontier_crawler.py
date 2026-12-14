"""Domain & Subdomain BFS Frontier Crawler (Selenium + BeautifulSoup Fallback).

Provides an opt-in experimental crawler (disabled by default in PipelineSettings)
that traverses official university domains and subdomains via a priority-guided
Breadth-First Search (BFS) URL frontier. Pre-configured with portal seed URLs for
Università degli Studi di Catania (unict.it) and University of Porto (up.pt),
focusing on NLP and Advanced Computer Graphics (or user-selected subjects).
"""

from __future__ import annotations

import logging
import os
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup

from src.config import PipelineSettings, get_default_settings
from src.models import HostCourse
from src.registry import get_university_profile, is_url_on_domain

logger = logging.getLogger(__name__)

DEFAULT_TARGET_SUBJECTS: List[str] = [
    "Natural Language Processing",
    "Advanced Computer Graphics",
]

# Pre-seeded academic catalog entry points for Catania and Porto (plus subdomain patterns).
UNIVERSITY_FRONTIER_SEEDS: Dict[str, Dict[str, Any]] = {
    "unict.it": {
        "university_name": "Università degli Studi di Catania",
        "allowed_domain": "unict.it",
        "seed_urls": [
            "https://web.dmi.unict.it/courses/lm-18/study-plan",
            "https://web.dmi.unict.it/en/courses/l-31/study-plan",
        ],
    },
    "up.pt": {
        "university_name": "University of Porto",
        "allowed_domain": "up.pt",
        "seed_urls": [
            "https://www.up.pt/portal/en/study/masters-degrees/courses/feup/22862/",
            "https://www.up.pt/portal/en/study/bachelors-and-integrated-masters-degrees/courses/feup/22841/",
            "https://sigarra.up.pt/feup/en/cur_geral.cur_view?pv_curso_id=22862",
        ],
    },
}

_SUBJECT_SYNONYMS: Dict[str, List[str]] = {
    "natural language processing": [
        "natural language processing",
        "nlp",
        "processamento de linguagem natural",
        "linguagem natural",
        "elaborazione del linguaggio naturale",
        "linguistica computazionale",
    ],
    "advanced computer graphics": [
        "advanced computer graphics",
        "computer graphics",
        "interactive graphics",
        "computação gráfica",
        "computacao grafica",
        "grafica computazionale",
        "virtual and augmented reality",
    ],
}

_SKIP_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
    ".woff",
    ".woff2",
    ".ttf",
    ".zip",
    ".tar",
    ".gz",
    ".mp4",
    ".mp3",
    ".pdf",
)

_ANTIBOT_MARKERS = (
    "just a moment...",
    "cf-browser-verification",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "attention required! | cloudflare",
    "verify you are human",
)

_ACADEMIC_PATH_HINTS = (
    "course-unit",
    "course_unit",
    "study-plan",
    "insegnament",
    "syllabus",
    "ficha_uc",
    "ucurr_geral",
    "cur_geral",
    "scheda-insegnamento",
    "courses/lm-18",
    "courses/l-31",
    "feup/",
    "fcup/",
)

_HIGH_RELEVANCE_COURSE_PAGE_HINTS = (
    "course-units?",
    "insegnamento.php",
    "scheda-insegnamento.php",
    "ficha_uc_view",
    "ucurr_geral",
)


@dataclass
class FrontierCrawlResult:
    """Result and diagnostic telemetry from a domain/subdomain BFS frontier crawl."""

    university_name: str
    allowed_domain: str
    engine_used: str = "httpx_bs4"
    visited_urls: List[str] = field(default_factory=list)
    discovered_subdomains: List[str] = field(default_factory=list)
    blocked_urls: List[str] = field(default_factory=list)
    extracted_courses: List[HostCourse] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)


def is_antibot_challenge(html_text: str, status_code: int = 200) -> bool:
    """Return True if HTTP status or HTML body indicates an anti-bot / Cloudflare challenge."""
    if status_code in (403, 429):
        return True
    low = (html_text or "").lower()
    return any(marker in low for marker in _ANTIBOT_MARKERS)


def _canonicalize_frontier_url(url: str) -> str:
    """Strip URL fragment so BFS visited tracking stays consistent."""
    try:
        p = urlparse((url or "").strip())
        if not p.scheme or not p.netloc:
            return ""
        return urlunparse(p._replace(fragment=""))
    except Exception:
        return ""


def _build_subject_keywords(target_subjects: Optional[List[str]]) -> List[str]:
    """Expand requested course names with multilingual academic synonyms."""
    subjects = target_subjects or DEFAULT_TARGET_SUBJECTS
    kws: List[str] = []
    for subj in subjects:
        low = subj.strip().lower()
        if not low:
            continue
        kws.append(low)
        for key, syns in _SUBJECT_SYNONYMS.items():
            if key in low or low in key or ("nlp" in low and "natural language" in key) or ("graphic" in low and "graphic" in key):
                kws.extend(syns)
    return list(dict.fromkeys(kws))


def _score_frontier_link(url: str, anchor_text: str, subject_keywords: List[str]) -> int:
    """Assign priority score so the BFS frontier expands relevant syllabus links first."""
    u_low = url.lower()
    a_low = (anchor_text or "").lower()
    score = 0
    for kw in subject_keywords:
        if kw in a_low:
            score += 100
        if kw.replace(" ", "-") in u_low or kw.replace(" ", "_") in u_low:
            score += 40
    if any(h in u_low for h in _HIGH_RELEVANCE_COURSE_PAGE_HINTS):
        score += 35
    if any(h in u_low for h in _ACADEMIC_PATH_HINTS):
        score += 15
    if "l-31" in u_low or "lm-18" in u_low or "feup" in u_low or "fcup" in u_low:
        score += 10
    return score


def _matches_subject_keywords(text: str, subject_keywords: List[str]) -> bool:
    """Return True if a course title or link text matches one of the target keywords."""
    low = (text or "").lower()
    return any(kw in low for kw in subject_keywords)


def _create_selenium_driver() -> Optional[Any]:
    """Initialize a headless Selenium WebDriver if selenium and a compatible browser exist."""
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
    except ImportError:
        return None

    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-gpu")

    candidate_binaries = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for binary in candidate_binaries:
        if os.path.exists(binary):
            opts.binary_location = binary
            break

    try:
        driver = webdriver.Chrome(options=opts)
        driver.set_page_load_timeout(15)
        return driver
    except Exception as exc:
        logger.debug("Selenium Chrome/Brave initialization skipped: %s", exc)
        return None


def _extract_course_from_html(
    url: str,
    html_text: str,
    university_name: str,
    subject_keywords: List[str],
    openai_client: Optional[Any] = None,
    settings: Optional[PipelineSettings] = None,
) -> Optional[HostCourse]:
    """Parse a reachable HTML syllabus page into a verified HostCourse."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "footer", "nav"]):
        tag.decompose()

    raw_text = " ".join(soup.get_text(" ", strip=True).split())
    if len(raw_text) < 120:
        return None
    low_raw = raw_text.lower()
    if ("mutually taught from" in low_raw or "mutuato da" in low_raw) and "expected learning outcomes" not in low_raw and "obiettivi formativi" not in low_raw:
        return None

    # Extract candidate heading / title
    heading_text = ""
    for h_tag in soup.find_all(["h1", "h2", "h3"]):
        cand = h_tag.get_text(" ", strip=True)
        if cand and len(cand) >= 4 and "degree course" not in cand.lower() and "corso di laurea" not in cand.lower():
            heading_text = cand
            break
    if not heading_text and soup.title:
        heading_text = soup.title.get_text(" ", strip=True).split("|")[0].strip()

    # For Catania/SIGARRA pages, refine heading if generic
    if not _matches_subject_keywords(heading_text, subject_keywords):
        # Check if any prominent section matches target subject
        match_span = re.search(
            r"((?:Advanced\s+)?Computer\s+Graphics|Natural\s+Language\s+Processing|Processamento\s+de\s+Linguagem\s+Natural)",
            raw_text,
            flags=re.IGNORECASE,
        )
        if not match_span:
            return None
        heading_text = match_span.group(1).strip()

    # Extract ECTS/CFU credits
    ects = 6
    ects_match = re.search(r"(?:Credits|ECTS|CFU)\s*[:\-]?\s*(\d{1,2})", raw_text, flags=re.IGNORECASE)
    if ects_match:
        parsed_ects = int(ects_match.group(1))
        if 1 <= parsed_ects <= 30:
            ects = parsed_ects

    # Extract course code if visible
    code: Optional[str] = None
    code_match = re.search(r"\b([LM]\.EIC\d{3}|PRODEI\d{3}|\d{5,7})\b", raw_text)
    if code_match:
        code = code_match.group(1)

    # Optionally use the existing LLM extractor when client is available
    if openai_client is not None:
        try:
            from src.scraper import extract_host_course_from_text

            extracted = extract_host_course_from_text(
                clean_text=raw_text[: (settings.max_text_characters_for_llm if settings else 20000)],
                source_url=url,
                target_university=university_name,
                openai_client=openai_client,
                settings=settings,
                page_title=heading_text,
                searched_course_name=heading_text,
            )
            if extracted.status == "success" and len((extracted.learning_outcomes or "").strip()) >= 60:
                extracted.syllabus_source = "frontier_crawled"
                return extracted
        except Exception as exc:
            logger.debug("LLM syllabus extraction skipped for frontier URL '%s': %s", url, exc)

    # Deterministic structured syllabus slice fallback (works offline/without LLM)
    outcome_start = -1
    for marker in (
        "Expected Learning Outcomes",
        "Course Contents",
        "Knowledge and Understanding",
        "Obiettivi formativi",
        "Contenuti del corso",
        "Conteúdos programáticos",
        "Resultados de aprendizagem",
        "Learning Outcomes",
    ):
        idx = raw_text.lower().find(marker.lower())
        if idx != -1:
            outcome_start = idx
            break

    snippet = raw_text[outcome_start : outcome_start + 1800] if outcome_start != -1 else raw_text[:1500]
    if len(snippet.strip()) < 80:
        return None

    return HostCourse(
        course_name=heading_text,
        course_code=code,
        ects=ects,
        learning_outcomes=snippet.strip(),
        source_url=url,
        university=university_name,
        status="success",
        status_message="Crawled via BFS domain/subdomain frontier",
        syllabus_source="frontier_crawled",
    )


class DomainFrontierCrawler:
    """BFS domain and subdomain frontier crawler with Selenium and httpx/BS4 support."""

    def __init__(
        self,
        allowed_domain: str,
        university_name: str,
        target_subjects: Optional[List[str]] = None,
        max_pages: int = 16,
        max_depth: int = 2,
        use_selenium: bool = True,
        http_fetcher: Optional[Callable[[str], Tuple[int, str]]] = None,
        openai_client: Optional[Any] = None,
        settings: Optional[PipelineSettings] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.allowed_domain = allowed_domain.lower().strip()
        self.university_name = university_name.strip()
        self.subject_keywords = _build_subject_keywords(target_subjects)
        self.max_pages = max(1, max_pages)
        self.max_depth = max(0, max_depth)
        self.use_selenium = use_selenium
        self.http_fetcher = http_fetcher
        self.openai_client = openai_client
        self.settings = settings or get_default_settings()
        self.progress_callback = progress_callback

    def _log(self, result: FrontierCrawlResult, msg: str) -> None:
        result.logs.append(msg)
        if self.progress_callback:
            self.progress_callback(f"[Frontier] {msg}")

    def crawl(self, seed_urls: List[str]) -> FrontierCrawlResult:
        """Execute priority-guided BFS crawl strictly inside `allowed_domain` and its subdomains."""
        result = FrontierCrawlResult(
            university_name=self.university_name,
            allowed_domain=self.allowed_domain,
        )

        driver = None
        if self.http_fetcher is None and self.use_selenium:
            driver = _create_selenium_driver()
            if driver is not None:
                result.engine_used = "selenium"
            else:
                result.engine_used = "httpx_bs4"
        elif self.http_fetcher is not None:
            result.engine_used = "custom_fetcher"

        visited: Set[str] = set()
        seen_subdomains: Set[str] = set()
        blocked_hosts: Set[str] = set()
        seen_course_names: Set[str] = set()

        # Priority frontier queue: (priority_desc, depth, url, anchor_text)
        frontier: deque[Tuple[int, int, str, str]] = deque()
        for s_url in seed_urls:
            canon = _canonicalize_frontier_url(s_url)
            if canon and is_url_on_domain(canon, self.allowed_domain):
                frontier.append((100, 0, canon, ""))

        self._log(
            result,
            f"Starting BFS frontier ({result.engine_used}) on *.{self.allowed_domain} with {len(frontier)} seed(s).",
        )

        headers = {"User-Agent": self.settings.user_agent}
        http_client = httpx.Client(headers=headers, follow_redirects=True, timeout=12.0) if self.http_fetcher is None else None

        try:
            while frontier and len(result.visited_urls) < self.max_pages:
                # Pick highest-priority pending item from frontier to avoid crawl explosion
                best_idx = 0
                for idx, item in enumerate(frontier):
                    if item[0] > frontier[best_idx][0]:
                        best_idx = idx
                if best_idx > 0:
                    frontier.rotate(-best_idx)
                _, depth, url, anchor_text = frontier.popleft()

                if url in visited:
                    continue
                if not is_url_on_domain(url, self.allowed_domain):
                    continue
                if urlparse(url).path.lower().endswith(_SKIP_EXTENSIONS):
                    continue

                host = urlparse(url).netloc.lower()
                if host in blocked_hosts:
                    result.blocked_urls.append(url)
                    continue

                visited.add(url)
                seen_subdomains.add(host)

                status_code = 200
                html_text = ""
                try:
                    if self.http_fetcher is not None:
                        status_code, html_text = self.http_fetcher(url)
                    elif driver is not None:
                        driver.get(url)
                        html_text = driver.page_source or ""
                    else:
                        assert http_client is not None
                        resp = http_client.get(url)
                        status_code = resp.status_code
                        html_text = resp.text or ""
                except Exception as exc:
                    self._log(result, f"Fetch error on {url}: {exc}")
                    continue

                if is_antibot_challenge(html_text, status_code=status_code):
                    blocked_hosts.add(host)
                    result.blocked_urls.append(url)
                    self._log(
                        result,
                        f"Anti-bot / Cloudflare challenge detected on {host} (HTTP {status_code}); stopping host crawl without bypass.",
                    )
                    continue

                result.visited_urls.append(url)

                # Extract syllabus if this looks like a target course page
                is_candidate_page = any(h in url.lower() for h in _HIGH_RELEVANCE_COURSE_PAGE_HINTS) or _matches_subject_keywords(
                    anchor_text, self.subject_keywords
                )
                if is_candidate_page:
                    course = _extract_course_from_html(
                        url=url,
                        html_text=html_text,
                        university_name=self.university_name,
                        subject_keywords=self.subject_keywords,
                        openai_client=self.openai_client,
                        settings=self.settings,
                    )
                    if course is not None:
                        norm_title = course.course_name.lower().strip()
                        if norm_title not in seen_course_names:
                            seen_course_names.add(norm_title)
                            result.extracted_courses.append(course)
                            self._log(result, f"Extracted syllabus: {course.course_name} ({course.ects} ECTS) <- {url}")

                # Expand outgoing links strictly within domain/subdomain boundary
                low_html = html_text.lower()
                is_mutual_stub = "mutually taught from" in low_html or "mutuato da" in low_html
                if depth < self.max_depth or is_mutual_stub:
                    soup = BeautifulSoup(html_text, "html.parser")
                    for a_tag in soup.find_all("a", href=True):
                        next_url = _canonicalize_frontier_url(urljoin(url, a_tag["href"]))
                        if not next_url or next_url in visited:
                            continue
                        if not is_url_on_domain(next_url, self.allowed_domain):
                            continue
                        if urlparse(next_url).path.lower().endswith(_SKIP_EXTENSIONS):
                            continue
                        if urlparse(next_url).netloc.lower() in blocked_hosts:
                            continue
                        a_text = a_tag.get_text(" ", strip=True)
                        score = _score_frontier_link(next_url, a_text, self.subject_keywords)
                        if is_mutual_stub and any(h in next_url.lower() for h in _HIGH_RELEVANCE_COURSE_PAGE_HINTS):
                            score += 200
                        if score > 0:
                            frontier.append((score, depth + 1, next_url, a_text))
        finally:
            if driver is not None:
                try:
                    driver.quit()
                except Exception:
                    pass
            if http_client is not None:
                http_client.close()

        result.discovered_subdomains = sorted(seen_subdomains)
        self._log(
            result,
            f"Frontier complete: {len(result.visited_urls)} page(s) visited, "
            f"{len(result.discovered_subdomains)} subdomain(s), "
            f"{len(result.extracted_courses)} syllabus(i) extracted, "
            f"{len(result.blocked_urls)} anti-bot blocked.",
        )
        return result


def resolve_frontier_seeds(
    university_name: str,
    target_domain: Optional[str] = None,
) -> Tuple[str, str, List[str]]:
    """Resolve canonical university name, allowed domain, and initial BFS seed URLs."""
    prof = get_university_profile(university_name)
    domain = (target_domain or (prof.official_domain if prof else "")).strip().lower()
    low_name = (university_name or "").lower()

    if not domain:
        if "catania" in low_name or "unict" in low_name:
            domain = "unict.it"
        elif "porto" in low_name or "feup" in low_name or "fcup" in low_name:
            domain = "up.pt"

    canonical_name = prof.university_name if prof else university_name.strip()
    seed_entry = UNIVERSITY_FRONTIER_SEEDS.get(domain)
    if seed_entry:
        return (
            seed_entry["university_name"],
            seed_entry["allowed_domain"],
            list(seed_entry["seed_urls"]),
        )

    seeds: List[str] = []
    if prof and prof.catalog_portal_url:
        seeds.append(prof.catalog_portal_url)
    elif domain:
        seeds.append(f"https://{domain}")
    return canonical_name, domain, seeds


def crawl_university_frontier(
    university_name: str,
    target_subjects: Optional[List[str]] = None,
    target_domain: Optional[str] = None,
    seed_urls: Optional[List[str]] = None,
    max_pages: int = 16,
    max_depth: int = 2,
    use_selenium: bool = True,
    http_fetcher: Optional[Callable[[str], Tuple[int, str]]] = None,
    openai_client: Optional[Any] = None,
    settings: Optional[PipelineSettings] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> FrontierCrawlResult:
    """Run the domain/subdomain frontier crawler for Catania, Porto, or any target university."""
    canonical_name, resolved_domain, default_seeds = resolve_frontier_seeds(
        university_name=university_name,
        target_domain=target_domain,
    )
    if not resolved_domain:
        return FrontierCrawlResult(
            university_name=canonical_name,
            allowed_domain="",
            logs=[f"Could not determine official domain for '{university_name}'."],
        )

    active_seeds = list(seed_urls) if seed_urls else default_seeds
    crawler = DomainFrontierCrawler(
        allowed_domain=resolved_domain,
        university_name=canonical_name,
        target_subjects=target_subjects or DEFAULT_TARGET_SUBJECTS,
        max_pages=max_pages,
        max_depth=max_depth,
        use_selenium=use_selenium,
        http_fetcher=http_fetcher,
        openai_client=openai_client,
        settings=settings,
        progress_callback=progress_callback,
    )
    return crawler.crawl(active_seeds)
