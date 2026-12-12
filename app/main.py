from __future__ import annotations

import atexit
import html
import importlib.metadata as importlib_metadata
import io
import json
import logging
import os
import re
import secrets
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, cast

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates

from app.logic import (
    AnalysisResult,
    analyze_citations,
    build_clusters,
    citation_in_window,
    citation_matches_excluded_type,
    default_excluded_type_terms,
    format_summary,
    has_confident_definitive_match,
    is_review_article,
    match_author,
    normalize_orcid,
    normalize_publication_type,
    parse_type_terms,
    parse_pmids,
    parse_target_name,
    parse_target_orcid,
    publication_breakdown,
    select_computed_author_seeds,
    unresolved_author_role,
    _institution_key,
    _extract_institution_names,
    _infer_us_university_system_label,
    _has_distinctive_institution_overlap,
)
from app.auth import verify_password_against_hash
from app.models import Author, AuthorMatch, Citation, Cluster, ReportRow, RoleEvidence, TargetName
from app.ncbi import NcbiClient, _normalize_affiliation_text, split_chunks
from app.orcid import OrcidClient
from app.perf import perf_logging_enabled
from app.usage import fetch_usage_run_by_id, fetch_usage_runs, record_usage_run, update_usage_run

logging.basicConfig(
    level=os.getenv("ECHIDNA_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="ECHIDNA")
templates = Jinja2Templates(directory="templates")
client = NcbiClient()
orcid_client = OrcidClient()
# Keep the pools available for background jobs until the worker exits.
atexit.register(client.close)
atexit.register(orcid_client.close)
RUNS_DIR = Path(os.getenv("ECHIDNA_RUNS_DIR", "/tmp/echidna-runs"))
USAGE_DB_PATH = Path(os.getenv("ECHIDNA_USAGE_DB_PATH", str(RUNS_DIR.parent / "usage.db")))
admin_basic = HTTPBasic(auto_error=False)


@dataclass(slots=True)
class RunState:
    author_name: str
    target_orcid: str
    start_year: int | None
    end_year: int | None
    excluded_type_terms: list[str]
    citations: list[Citation]
    clusters: list[Cluster]
    matches: list[AuthorMatch]
    excluded_pmids: set[str]
    excluded_reasons: dict[str, str]
    orcid_identifier_matches: dict[str, list[str]]
    orcid_affiliation_matches: dict[str, dict[str, str]]
    orcid_sync_error: str | None
    warnings: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    seed_affiliation: str = ""
    verified_aliases: tuple[TargetName, ...] = ()
    orcid_work_identifiers: dict[str, set[str]] | None = None


@dataclass(slots=True)
class DisambiguationRequestState:
    author_name: str
    target_orcid: str
    start_year: int
    end_year: int
    all_years_enabled: bool
    excluded_type_terms: list[str]
    parsed_pmids: list[str]
    seed_pmids: set[str] = field(default_factory=set)
    seed_affiliation: str = ""


@dataclass(slots=True)
class DisambiguationJobState:
    request: DisambiguationRequestState
    status: str
    phase: str
    error_message: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


RUNS: dict[str, RunState] = {}
DISAMBIGUATION_JOBS: dict[str, DisambiguationJobState] = {}
DISAMBIGUATION_JOBS_LOCK = threading.Lock()
RUN_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
YEAR_OPTION_MIN = 1950
MAX_UPLOAD_BYTES = 64 * 1024
MAX_PMID_COUNT = 500
REPORT_AUTHOR_LIST_LIMIT = 25
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANDING_IMAGE_PATH = PROJECT_ROOT / "echidna.jpg"
FAVICON_PATH = PROJECT_ROOT / "favicon.ico"
ORCID_AFFILIATION_LEVEL_RANK = {"verified": 4, "likely": 3, "contains": 2, "possible": 1}
CITATION_SOURCE_ORDER = ("qvr", "user", "litsense", "orcid_works", "pubmed_search")
PREPRINT_PUBLICATION_TYPE = "preprint"
CITATION_SOURCE_BADGE_META: dict[str, dict[str, str]] = {
    "qvr": {
        "label": "QVR",
        "class": "source-badge source-qvr",
        "title": "Publication pulled from QVR via the imported PI seed file.",
    },
    "user": {
        "label": "user",
        "class": "source-badge source-user",
        "title": "Publication found in the user-supplied PMID list or text file.",
    },
    "litsense": {
        "label": "litsense",
        "class": "source-badge source-litsense",
        "title": "Publication found by NCBI’s LitSense author search for PubMed publications.",
    },
    "orcid_works": {
        "label": "ORCID works",
        "class": "source-badge source-orcid-works",
        "title": "Publication identified from a work on the investigator’s public ORCID record.",
    },
    "pubmed_search": {
        "label": "PubMed search",
        "class": "source-badge source-pubmed-search",
        "title": "Publication returned by the bounded PubMed author search.",
    },
}


def _positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default
    return max(1, value)


MAX_CONCURRENT_DISAMBIGUATIONS = _positive_int_env("ECHIDNA_MAX_CONCURRENT_DISAMBIGUATIONS", 1)
NCBI_FETCH_WORKERS = _positive_int_env("ECHIDNA_NCBI_FETCH_WORKERS", 4)
BUSY_RETRY_AFTER_SECONDS = _positive_int_env("ECHIDNA_BUSY_RETRY_AFTER_SECONDS", 30)
RUN_TTL_SECONDS = _positive_int_env("ECHIDNA_RUN_TTL_SECONDS", 24 * 60 * 60)
DISAMBIGUATION_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_DISAMBIGUATIONS)
DISAMBIGUATION_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_CONCURRENT_DISAMBIGUATIONS,
    thread_name_prefix="echidna-disambiguate",
)


def _short_commit(commit: str | None, *, length: int = 12) -> str | None:
    if not commit:
        return None
    return commit[:length]


def _distribution_version(dist_name: str) -> str | None:
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _distribution_vcs_commit(dist_name: str) -> str | None:
    try:
        dist = importlib_metadata.distribution(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    direct_url = dist.read_text("direct_url.json")
    if not direct_url:
        return None
    try:
        payload = json.loads(direct_url)
    except json.JSONDecodeError:
        return None
    vcs_info = payload.get("vcs_info")
    if not isinstance(vcs_info, dict):
        return None
    commit = vcs_info.get("commit_id")
    if not isinstance(commit, str) or not commit:
        return None
    return commit


def _git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _version_label(version: str | None, commit: str | None) -> str:
    return f"{version or 'unknown'} ({_short_commit(commit) or 'unknown'})"


def _build_footer_metadata() -> dict[str, str]:
    build_datetime = os.getenv("ECHIDNA_BUILD_DATETIME", "").strip()
    if not build_datetime:
        build_datetime = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    app_version = _distribution_version("echidna")
    app_commit = os.getenv("ECHIDNA_APP_COMMIT", "").strip() or _git_commit(PROJECT_ROOT)
    normalizer_version = _distribution_version("affiliation_normalizer")
    normalizer_commit = _distribution_vcs_commit("affiliation_normalizer")
    return {
        "build_datetime": build_datetime,
        "app_label": _version_label(app_version, app_commit),
        "normalizer_label": _version_label(normalizer_version, normalizer_commit),
    }


templates.env.globals["build_info"] = _build_footer_metadata()


def _to_author_list(citation: Citation) -> str:
    return ", ".join(f"{a.last_name} {a.initials}".strip() for a in citation.authors)


def _to_author_list_html(citation: Citation, highlight_positions: set[int]) -> str:
    parts: list[str] = []
    for author in citation.authors:
        name = f"{author.last_name} {author.initials}".strip()
        escaped = html.escape(name)
        if author.position in highlight_positions:
            parts.append(f"<strong>{escaped}</strong>")
        else:
            parts.append(escaped)
    return ", ".join(parts)


def _report_author_roles(citation: Citation, matched_positions: set[int]) -> list[dict[str, str]]:
    first_positions = {citation.first_author_position} | citation.co_first_positions
    senior_positions = {citation.last_author_position} | citation.co_senior_positions
    authors = []
    for author in citation.authors:
        if author.position not in matched_positions:
            continue
        roles = []
        if author.position in first_positions:
            roles.append("First")
        if author.position in senior_positions:
            roles.append("senior" if roles else "Senior")
        authors.append({
            "name": f"{author.last_name} {author.initials}".strip(),
            "role": f"{' and '.join(roles) or 'Middle'} author",
        })
    return authors


def _role_evidence_summary(citation: Citation, positions: set[int]) -> str:
    labels = {
        "co-first": "Co-first author",
        "co-senior": "Co-senior author",
        "equal-note": "Equal contribution note",
        "equal-flag": "Equal contribution flag",
        "equal-unclear": "Qualified equal contribution",
        "corresponding": "Corresponding author",
        "supervision": "CRediT Supervision",
    }
    evidence = []
    if positions & citation.inferred_co_first_positions:
        evidence.append("Co-first authorship inferred from equal contribution and byline order")
    if positions & citation.inferred_co_senior_positions:
        evidence.append("Co-senior authorship inferred from equal contribution and byline order")
    if positions & citation.role_review_positions:
        evidence.append("Unresolved shared authorship")
    for item in citation.role_evidence:
        if positions.intersection(item.positions):
            source = "PubMed" if item.source == "pubmed" else "PMC JATS"
            group = ", ".join(str(position) for position in item.positions)
            evidence.append(f"{labels[item.kind]} ({source}, byline {group}) — {item.text}")
    return "; ".join(evidence)


def _year_options() -> list[int]:
    current = date.today().year
    return list(range(current, YEAR_OPTION_MIN - 1, -1))


def _year_window_label(start_year: int | None, end_year: int | None) -> str:
    if start_year is None or end_year is None:
        return "all years"
    return f"{start_year}-{end_year}"


def _publication_type_exclusion_options() -> list[str]:
    return [term for term in default_excluded_type_terms() if term != PREPRINT_PUBLICATION_TYPE]


def _selected_default_excluded_type_terms(submitted: list[str], options: list[str]) -> list[str]:
    selected = set(parse_type_terms("\n".join(submitted)))
    return [term for term in options if term in selected]


def _dedupe_terms(terms: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for term in terms:
        normalized = term.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def _dict_row_sort_key(row: dict[str, object]) -> tuple[bool, int, str]:
    year_value = row.get("year")
    year = year_value if isinstance(year_value, int) else None
    pmid = str(row.get("pmid", ""))
    return (year is None, -(year or 0), pmid)

def _orcid_affiliation_level_rank(level: str) -> int:
    return ORCID_AFFILIATION_LEVEL_RANK.get(level.strip().lower(), 0)


def _orcid_badge_class(*, has_identifier_match: bool, affiliation_level: str) -> str:
    if has_identifier_match:
        return "orcid-badge"
    if affiliation_level.strip().lower() == "contains":
        return "orcid-badge orcid-badge-weak"
    return "orcid-badge"


def _orcid_badge_title(
    *,
    has_identifier_match: bool,
    identifier_label: str,
    affiliation_level: str,
    affiliation_label: str,
) -> str:
    if has_identifier_match:
        if identifier_label:
            return f"Publication found in the author’s record on orcid.org (matched by {identifier_label})."
        return "Publication found in the author’s record on orcid.org."
    if affiliation_level and affiliation_label:
        return f"Affiliation matched to the author’s record on orcid.org ({affiliation_level}): {affiliation_label}"
    if affiliation_level:
        return f"Affiliation matched to the author’s record on orcid.org ({affiliation_level})."
    return "Matched to the author’s record on orcid.org."


def _citation_source_badges(citation: Citation) -> list[dict[str, str]]:
    badges: list[dict[str, str]] = []
    tags = set(citation.source_tags)
    for tag in CITATION_SOURCE_ORDER:
        if tag not in tags:
            continue
        meta = CITATION_SOURCE_BADGE_META.get(tag)
        if meta is None:
            continue
        if tag == "litsense" and citation.computed_author_seed_pmids:
            seeds = ", ".join(citation.computed_author_seed_pmids)
            meta = {**meta, "title": f"{meta['title']} Seed PMIDs: {seeds}."}
        badges.append(meta)
    return badges


def _orcid_row_fields(
    *,
    pmid: str,
    target_orcid: str,
    orcid_identifier_matches: dict[str, list[str]] | None,
    orcid_affiliation_matches: dict[str, dict[str, str]] | None,
) -> dict[str, object]:
    identifier_matches = (orcid_identifier_matches or {}).get(pmid, [])
    affiliation_match = (orcid_affiliation_matches or {}).get(pmid, {})
    affiliation_level = str(affiliation_match.get("level", "")).strip().lower()
    affiliation_label = str(affiliation_match.get("label", "")).strip()
    affiliation_institution = str(affiliation_match.get("institution", "")).strip()

    has_identifier_match = bool(identifier_matches)
    has_affiliation_match = bool(affiliation_level and affiliation_label)
    identifier_label = "/".join(value.upper() for value in identifier_matches)

    return {
        "orcid_verified": has_identifier_match,
        "orcid_match_types": list(identifier_matches),
        "orcid_match_label": identifier_label,
        "orcid_affiliation_verified": has_affiliation_match,
        "orcid_affiliation_level": affiliation_level,
        "orcid_affiliation_label": affiliation_label,
        "orcid_affiliation_institution": affiliation_institution,
        # Citation-level iD badge only appears for ORCiD work identifier matches.
        "orcid_badge_show": has_identifier_match,
        "orcid_badge_class": _orcid_badge_class(
            has_identifier_match=has_identifier_match,
            affiliation_level="",
        ),
        "orcid_badge_title": _orcid_badge_title(
            has_identifier_match=has_identifier_match,
            identifier_label=identifier_label,
            affiliation_level=affiliation_level,
            affiliation_label=affiliation_label,
        ),
        "orcid_record_url": f"https://orcid.org/{target_orcid}" if (target_orcid and has_identifier_match) else None,
    }

def _default_correction_mode(row: ReportRow) -> str:
    return _counted_mode_from_flags(row) if row.include else "exclude"


def _counted_as_category(row: ReportRow) -> str:
    if row.role_unresolved:
        if row.is_review:
            return "review · role unresolved"
        if row.is_preprint:
            return "preprint · role unresolved"
        return "role unresolved"
    if row.is_preprint:
        return "1st/Sr preprint" if (row.counted_first or row.counted_senior) else "coauthor preprint"
    if row.is_review:
        return "1st/Sr review" if (row.counted_first or row.counted_senior) else "coauthor review"
    return "1st/Sr author" if (row.counted_first or row.counted_senior) else "coauthor"


def _counted_mode_from_flags(row: ReportRow) -> str:
    if row.role_unresolved:
        return _unresolved_role_mode(row)
    if row.is_preprint:
        return "first_senior_preprint" if (row.counted_first or row.counted_senior) else "coauthor_preprint"
    if row.is_review:
        return "first_senior_review" if (row.counted_first or row.counted_senior) else "coauthor_review"
    return "first_senior_author" if (row.counted_first or row.counted_senior) else "coauthor"


def _unresolved_role_mode(row: ReportRow) -> str:
    if row.is_review:
        return "review_role_unresolved"
    if row.is_preprint:
        return "preprint_role_unresolved"
    return "role_unresolved"


def _apply_correction_mode(row: ReportRow, mode: str) -> None:
    mode_aliases = {
        "overall": "coauthor",
        "senior": "first_senior_author",
        "review": "coauthor_review",
        "review_senior": "first_senior_review",
    }
    mode = mode_aliases.get(mode, mode)
    categories = {
        "coauthor": ("article", False),
        "first_senior_author": ("article", True),
        "coauthor_preprint": ("preprint", False),
        "first_senior_preprint": ("preprint", True),
        "coauthor_review": ("review", False),
        "first_senior_review": ("review", True),
        "exclude": ("excluded", False),
        "role_unresolved": ("article", False),
        "preprint_role_unresolved": ("preprint", False),
        "review_role_unresolved": ("review", False),
    }
    if mode not in categories:
        return

    publication_type, senior = categories[mode]
    row.include = publication_type != "excluded"
    row.is_review = publication_type == "review"
    row.is_preprint = publication_type == "preprint"
    row.counted_overall = publication_type == "article"
    row.counted_first = False
    row.counted_senior = senior
    row.counted_review_senior = row.is_review and senior
    row.role_unresolved = mode.endswith("role_unresolved")
    row.preprint_superseded_by = []


def _orcid_identifier_crosscheck_available(*, target_orcid: str, orcid_sync_error: str | None) -> bool:
    if not target_orcid:
        return False
    if not orcid_sync_error:
        return True
    return "identifier cross-check unavailable" not in orcid_sync_error.lower()


def _with_row_render_fields(
    analysis: AnalysisResult,
    *,
    orcid_identifier_matches: dict[str, list[str]] | None = None,
    orcid_affiliation_matches: dict[str, dict[str, str]] | None = None,
    target_orcid: str = "",
    orcid_identifier_checked: bool = False,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx, row in enumerate(analysis.rows):
        counted_as = _counted_as_category(row)
        counted_as_report = counted_as if row.include else "exclude"
        if is_review_article(row.citation):
            publication_types = "Review"
        else:
            publication_types = ", ".join(
                value for value in row.citation.publication_types
                if not normalize_publication_type(value).startswith("research support")
            ) or "(unknown)"
        role_issue = unresolved_author_role(row.citation, row.review_positions or row.matched_positions)
        notes = list(row.citation.notes) + [
            reason for reason in row.uncertainty_reasons if row.role_unresolved or reason != role_issue
        ]
        role_positions = row.matched_positions if row.reviewed_position is not None else (
            row.review_positions or row.matched_positions
        )
        if row.citation.article_affiliations:
            notes.append("Article affiliation context: " + "; ".join(row.citation.article_affiliations))
        if row.preprint_superseded_by:
            notes.append(
                "Preprint skipped: superseded by peer-reviewed PMID(s): "
                + ", ".join(str(pmid) for pmid in row.preprint_superseded_by)
            )
        if row.forced_include:
            notes.append("Forced include override from Step 1")

        orcid_fields = _orcid_row_fields(
            pmid=row.citation.pmid,
            target_orcid=target_orcid,
            orcid_identifier_matches=orcid_identifier_matches,
            orcid_affiliation_matches=orcid_affiliation_matches,
        )
        if target_orcid and orcid_identifier_checked and not bool(orcid_fields.get("orcid_verified", False)):
            notes.append("No match from ORCiD")

        deduped_notes: list[str] = []
        seen_notes: set[str] = set()
        for note in notes:
            cleaned = str(note).strip()
            if not cleaned or cleaned in seen_notes:
                continue
            seen_notes.add(cleaned)
            deduped_notes.append(cleaned)

        rows.append(
            {
                "idx": idx,
                "pmid": row.citation.pmid,
                "pmcid": row.citation.pmcid,
                "doi": row.citation.doi,
                "pmid_link": f"https://pubmed.ncbi.nlm.nih.gov/{row.citation.pmid}/",
                "pmcid_link": f"https://pmc.ncbi.nlm.nih.gov/articles/{row.citation.pmcid}/" if row.citation.pmcid else None,
                "doi_link": f"https://doi.org/{row.citation.doi}" if row.citation.doi else None,
                **orcid_fields,
                "title": row.citation.title,
                "journal": row.citation.journal,
                "print_date": row.citation.print_date,
                "authors": _to_author_list(row.citation),
                "authors_html": _to_author_list_html(row.citation, row.matched_positions),
                "source_badges": _citation_source_badges(row.citation),
                "publication_types": publication_types,
                "counted_as": counted_as,
                "counted_as_report": counted_as_report,
                "correction_default": _default_correction_mode(row),
                "needs_byline_choice": bool(row.review_positions and row.reviewed_position is None),
                "role_source": row.citation.source_for_roles,
                "role_evidence": _role_evidence_summary(row.citation, role_positions),
                "unresolved_role_mode": _unresolved_role_mode(row),
                "notes": "; ".join(deduped_notes),
                "include": row.include,
                "status_label": (
                    "included (review separate)"
                    if row.include and not row.counted_overall and row.is_review
                    else (
                        "included (preprint separate)"
                        if row.include and not row.counted_overall and row.is_preprint
                        else (
                            "excluded (superseded preprint)"
                            if not row.include and row.preprint_superseded_by
                            else ("included" if row.include else "excluded")
                        )
                    )
                ) + (" · role unresolved" if row.include and row.role_unresolved else ""),
            }
        )
    return rows


def _parse_correction_entries(correction_entries: list[str]) -> dict[str, str]:
    corrections_by_pmid: dict[str, str] = {}
    for entry in correction_entries:
        if "::" not in entry:
            continue
        pmid, mode = entry.split("::", 1)
        pmid = pmid.strip()
        mode = mode.strip()
        if not pmid:
            continue
        corrections_by_pmid[pmid] = mode
    return corrections_by_pmid


def _apply_uncertain_selection_and_corrections(
    *,
    analysis: AnalysisResult,
    correction_entries: list[str],
    author_position_entries: list[str] | None = None,
    accepted_row_indices: set[int] | None = None,
) -> None:
    corrections_by_pmid = _parse_correction_entries(correction_entries)
    positions_by_pmid = _parse_correction_entries(author_position_entries or [])
    for idx in analysis.uncertain_indices:
        row = analysis.rows[idx]
        if not _apply_reviewed_position(row, positions_by_pmid.get(row.citation.pmid)):
            row.include = False
            continue
        if accepted_row_indices is not None:
            row.include = row.include or idx in accepted_row_indices
            if not row.include:
                continue
        mode = corrections_by_pmid.get(row.citation.pmid)
        if mode == "exclude":
            row.include = False
        elif mode == _counted_mode_from_flags(row) or (mode == "byline" and row.reviewed_position is not None):
            row.include = True
        elif mode and mode != "byline":
            _apply_correction_mode(row, mode)


def _apply_reviewed_position(row: ReportRow, raw_position: str | None) -> bool:
    if not row.review_positions:
        return True
    position = next((position for position in row.review_positions if str(position) == raw_position), None)
    if position is None:
        return False

    citation = row.citation
    row.reviewed_position = position
    row.matched_positions = {position}
    row.role_unresolved = bool(unresolved_author_role(citation, {position}))
    row.counted_first = not row.role_unresolved and position in (
        {citation.first_author_position} | citation.co_first_positions
    )
    row.counted_senior = not row.role_unresolved and position in (
        {citation.last_author_position} | citation.co_senior_positions
    )
    row.counted_review_senior = row.is_review and row.counted_senior
    return True


def _rebuild_analysis_with_overrides(
    *,
    run: RunState,
    selected_cluster_ids: set[str],
    selected_pmids: set[str],
    selected_excluded_pmids: set[str],
    pmid_filter_enabled: int,
    accepted_uncertain_pmids: set[str],
    correction_entries: list[str],
    author_position_entries: list[str] | None = None,
) -> tuple[AnalysisResult, list[AuthorMatch]]:
    filtered_matches = _filter_matches_for_analysis(
        run=run,
        selected_cluster_ids=selected_cluster_ids,
        selected_pmids=selected_pmids,
        pmid_filter_enabled=pmid_filter_enabled,
        forced_excluded_pmids=selected_excluded_pmids,
    )
    analysis = analyze_citations(
        citations=run.citations,
        matches=filtered_matches,
        selected_cluster_ids=selected_cluster_ids,
        start_year=run.start_year,
        end_year=run.end_year,
        forced_include_pmids=selected_excluded_pmids,
        excluded_pmids=run.excluded_pmids,
        orcid_identifier_matches=run.orcid_identifier_matches,
        identity_matches=run.matches,
    )

    positions_by_pmid = _parse_correction_entries(author_position_entries or [])
    for row in analysis.rows:
        if row.uncertainty_reasons:
            has_position = _apply_reviewed_position(row, positions_by_pmid.get(row.citation.pmid))
            row.include = has_position and (row.include or row.citation.pmid in accepted_uncertain_pmids)

    corrections_by_pmid = _parse_correction_entries(correction_entries)
    for row in analysis.rows:
        if row.review_positions and row.reviewed_position is None:
            continue
        mode = corrections_by_pmid.get(row.citation.pmid)
        if not mode or mode == _default_correction_mode(row):
            continue
        _apply_correction_mode(row, mode)

    return analysis, filtered_matches


def _xlsx_response_for_analysis(*, run: RunState, analysis: AnalysisResult) -> Response:
    try:
        from openpyxl import Workbook
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Excel export dependency missing: {exc}") from exc

    row_data = _with_row_render_fields(
        analysis,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
        orcid_identifier_checked=_orcid_identifier_crosscheck_available(
            target_orcid=run.target_orcid,
            orcid_sync_error=run.orcid_sync_error,
        ),
    )
    excluded_rows = [row for row in row_data if not row["include"]]
    included_pubmed_rows = [row for row in row_data if row["include"] and row["role_source"] != "pmc"]
    included_pmc_rows = [row for row in row_data if row["include"] and row["role_source"] == "pmc"]
    report_rows = excluded_rows + included_pubmed_rows + included_pmc_rows

    workbook = Workbook()
    sheet = workbook.active
    if sheet is None:
        raise HTTPException(status_code=500, detail="Failed to initialize worksheet for Excel export")
    sheet.title = "Publications"
    sheet.append(
        [
            "PMID/PMCID",
            "PubMed Link",
            "PMC Link",
            "DOI",
            "Title",
            "Journal",
            "Date",
            "Authors",
            "Publication Type",
            "Author role evidence",
            "Counted as",
        ]
    )

    for row in report_rows:
        pmid_pmcid = f"PMID {row['pmid']}"
        if row["pmcid"]:
            pmid_pmcid = f"{pmid_pmcid} | {row['pmcid']}"
        sheet.append(
            [
                pmid_pmcid,
                "PubMed",
                "PMC" if row["pmcid_link"] else "",
                row["doi"] or "",
                row["title"],
                row["journal"],
                row["print_date"],
                row["authors"],
                row["publication_types"],
                row["role_evidence"],
                row["counted_as_report"],
            ]
        )
        current_row = sheet.max_row
        pubmed_cell = sheet.cell(row=current_row, column=2)
        pubmed_cell.hyperlink = str(row["pmid_link"])
        pubmed_cell.style = "Hyperlink"
        if row["pmcid_link"]:
            pmc_cell = sheet.cell(row=current_row, column=3)
            pmc_cell.hyperlink = str(row["pmcid_link"])
            pmc_cell.style = "Hyperlink"
        if row["doi_link"]:
            doi_cell = sheet.cell(row=current_row, column=4)
            doi_cell.hyperlink = str(row["doi_link"])
            doi_cell.style = "Hyperlink"

    sheet.freeze_panes = "A2"
    column_widths = {
        "A": 22,
        "B": 14,
        "C": 10,
        "D": 28,
        "E": 85,
        "F": 24,
        "G": 14,
        "H": 56,
        "I": 24,
        "J": 66,
        "K": 20,
    }
    for col, width in column_widths.items():
        sheet.column_dimensions[col].width = width

    filename = _xlsx_download_filename(run)
    output = io.BytesIO()
    workbook.save(output)
    return Response(
        content=output.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _filename_author_token(author_name: str) -> str:
    raw = author_name.strip()
    if not raw:
        return "author"
    try:
        target = parse_target_name(raw)
        surname = re.sub(r"[^a-z0-9]+", "", target.surname.lower())
        initials = re.sub(r"[^a-z0-9]+", "", target.initials.lower())
        combined = f"{surname}{initials}"
        if combined:
            return combined
    except ValueError:
        pass
    fallback = re.sub(r"[^a-z0-9]+", "", raw.lower())
    return fallback or "author"


def _xlsx_download_filename(run: RunState) -> str:
    author_token = _filename_author_token(run.author_name)
    if run.start_year is None or run.end_year is None:
        return f"{author_token}_publications_all_years.xlsx"
    return f"{author_token}_publications_{run.start_year}_{run.end_year}.xlsx"


def _missing_affiliation_reason(citation: Citation, affiliation: str) -> str:
    if affiliation.strip():
        return ""

    if not citation.pmcid:
        return "No PMCID mapping, and PubMed author entry has no affiliation."

    if citation.byline_conflict:
        return "PubMed and PMC bylines differ, and no verified affiliation is available for this author."

    if citation.source_for_roles == "pubmed":
        for note in citation.notes:
            if note.startswith("PMC fetch/parse failed"):
                return f"{note}; PubMed author entry has no affiliation."
        return "PMC author information unavailable, and PubMed author entry has no affiliation."

    if any("Author metadata sourced from PMC" in note for note in citation.notes):
        return "PMC author entry for this contributor does not include affiliation text."

    if any("PMC author metadata incomplete" in note for note in citation.notes):
        return "PMC author metadata incomplete and PubMed fallback also has no affiliation."

    return "Affiliation missing in parsed PMC/PubMed author metadata."


def _build_citation_selection_rows(
    *,
    citations: list[Citation],
    matches: list[AuthorMatch],
    all_matches: list[AuthorMatch] | None = None,
    cluster_label_by_id: dict[str, str],
    start_year: int | None,
    end_year: int | None,
    orcid_identifier_matches: dict[str, list[str]] | None = None,
    orcid_affiliation_matches: dict[str, dict[str, str]] | None = None,
    target_orcid: str = "",
) -> list[dict[str, object]]:
    if all_matches is None:
        all_matches = matches

    citation_by_pmid = {citation.pmid: citation for citation in citations}
    all_positions_by_pmid: dict[str, set[int]] = {}
    all_methods_by_pmid: dict[str, set[str]] = {}
    for match in all_matches:
        all_positions_by_pmid.setdefault(match.pmid, set()).add(match.position)
        all_methods_by_pmid.setdefault(match.pmid, set()).add(match.method)
    by_pmid: dict[str, dict[str, object]] = {}

    for match in matches:
        citation = citation_by_pmid.get(match.pmid)
        if citation is None:
            continue
        row = by_pmid.setdefault(
            match.pmid,
            {
                "pmid": citation.pmid,
                "pmid_link": f"https://pubmed.ncbi.nlm.nih.gov/{citation.pmid}/",
                "pmcid": citation.pmcid,
                "pmcid_link": f"https://pmc.ncbi.nlm.nih.gov/articles/{citation.pmcid}/" if citation.pmcid else None,
                "year": citation.print_year,
                "journal": citation.journal,
                "title": citation.title,
                "source_for_roles": citation.source_for_roles,
                "publication_types": ", ".join(citation.publication_types) if citation.publication_types else "(unknown)",
                "cluster_labels": set(),
                "affiliations": set(),
                "positions": set(),
                "notes": set(citation.notes),
            },
        )
        cluster_labels = cast(set[str], row["cluster_labels"])
        cluster_labels.add(cluster_label_by_id.get(match.cluster_id, match.cluster_id))
        affiliations = cast(set[str], row["affiliations"])
        affiliation = (match.author.affiliation or "").strip()
        if not affiliation:
            affiliation = "; ".join(_author_affiliation_blocks(match.author))
        if affiliation:
            affiliations.add(affiliation)
        positions = cast(set[int], row["positions"])
        positions.add(match.position)

    rendered: list[dict[str, object]] = []
    for row in by_pmid.values():
        pmid = str(row["pmid"])
        citation = citation_by_pmid[pmid]
        all_positions = all_positions_by_pmid.get(pmid, set())
        all_methods = all_methods_by_pmid.get(pmid, set())
        row_affiliations = cast(set[str], row["affiliations"])
        row_cluster_labels = cast(set[str], row["cluster_labels"])
        row_positions = cast(set[int], row["positions"])
        row_notes = cast(set[str], row["notes"])
        has_no_affiliation = not bool(row_affiliations)
        has_multiple_matches = len(all_positions) > 1
        has_initials_match = "initials" in all_methods
        review_reasons: list[str] = []
        if citation.byline_conflict:
            review_reasons.append("PubMed and PMC bylines differ")
        if citation.source_tags == {"pubmed_search"} and "orcid" not in all_methods:
            review_reasons.append("PubMed search match needs author verification")
        has_work_orcid = bool((orcid_identifier_matches or {}).get(pmid))
        if "orcid_works" in citation.source_tags:
            has_work_orcid = has_work_orcid and len(all_positions) == 1 and all_methods == {"given"}
        definitive_match = has_confident_definitive_match(
            citation,
            all_positions,
            orcid_confirmed="orcid" in all_methods or has_work_orcid,
        )
        needs_affiliation_review = not definitive_match and has_no_affiliation
        if not definitive_match:
            if has_no_affiliation:
                review_reasons.append("No affiliation listed for matched author")
            if has_multiple_matches:
                review_reasons.append("Multiple matched author positions in citation")
            if has_initials_match:
                review_reasons.append("Matched by initials fallback")
        rendered.append(
            {
                "pmid": row["pmid"],
                "pmid_link": row["pmid_link"],
                "pmcid": row["pmcid"],
                "pmcid_link": row["pmcid_link"],
                "year": row["year"],
                "journal": row["journal"],
                "title": row["title"],
                "source_for_roles": row["source_for_roles"],
                "publication_types": row["publication_types"],
                "cluster_labels": " | ".join(sorted(row_cluster_labels)),
                "affiliations": " | ".join(sorted(row_affiliations)) if row_affiliations else "(no affiliation listed)",
                "authors_html": _to_author_list_html(citation_by_pmid[pmid], set(row_positions)),
                "source_badges": _citation_source_badges(citation_by_pmid[pmid]),
                "notes": "; ".join(sorted(row_notes)),
                "article_affiliations": citation.article_affiliations,
                "needs_affiliation_review": needs_affiliation_review,
                "needs_review": bool(review_reasons),
                "review_reason": "; ".join(review_reasons),
                "in_window": bool(citation_in_window(citation_by_pmid[pmid], start_year, end_year)),
                **_orcid_row_fields(
                    pmid=pmid,
                    target_orcid=target_orcid,
                    orcid_identifier_matches=orcid_identifier_matches,
                    orcid_affiliation_matches=orcid_affiliation_matches,
                ),
            }
        )

    rendered.sort(key=_dict_row_sort_key)
    return rendered


def _build_cluster_citation_rows(
    *,
    citations: list[Citation],
    matches: list[AuthorMatch],
    orcid_identifier_matches: dict[str, list[str]] | None = None,
    orcid_affiliation_matches: dict[str, dict[str, str]] | None = None,
    target_orcid: str = "",
) -> dict[str, list[dict[str, object]]]:
    citation_by_pmid = {citation.pmid: citation for citation in citations}
    by_cluster: dict[str, dict[str, dict[str, object]]] = {}

    for match in matches:
        citation = citation_by_pmid.get(match.pmid)
        if citation is None:
            continue
        cluster_rows = by_cluster.setdefault(match.cluster_id, {})
        cluster_rows.setdefault(
            match.pmid,
            {
                "pmid": citation.pmid,
                "pmid_link": f"https://pubmed.ncbi.nlm.nih.gov/{citation.pmid}/",
                "year": citation.print_year,
                "journal": citation.journal,
                "title": citation.title,
                "source_badges": _citation_source_badges(citation),
                **_orcid_row_fields(
                    pmid=citation.pmid,
                    target_orcid=target_orcid,
                    orcid_identifier_matches=orcid_identifier_matches,
                    orcid_affiliation_matches=orcid_affiliation_matches,
                ),
            },
        )

    rendered: dict[str, list[dict[str, object]]] = {}
    for cluster_id, rows_by_pmid in by_cluster.items():
        rows = list(rows_by_pmid.values())
        rows.sort(key=_dict_row_sort_key)
        rendered[cluster_id] = rows
    return rendered


def _build_cluster_orcid_affiliation_matches(
    cluster_citation_rows: dict[str, list[dict[str, object]]],
) -> dict[str, list[dict[str, str]]]:
    by_cluster: dict[str, list[dict[str, str]]] = {}
    for cluster_id, rows in cluster_citation_rows.items():
        by_key: dict[str, dict[str, str]] = {}
        for row in rows:
            if not bool(row.get("orcid_affiliation_verified", False)):
                continue
            institution = str(row.get("orcid_affiliation_institution", "")).strip()
            level = str(row.get("orcid_affiliation_level", "")).strip().lower() or "likely"
            key = _institution_key(institution)
            if not institution or not key:
                continue
            existing = by_key.get(key)
            if existing is None or _orcid_affiliation_level_rank(level) > _orcid_affiliation_level_rank(existing["level"]):
                by_key[key] = {"key": key, "name": institution, "level": level}
        if by_key:
            by_cluster[cluster_id] = sorted(by_key.values(), key=lambda item: item["name"].lower())
    return by_cluster


def _build_cluster_affiliation_display_rows(
    *,
    clusters: list[Cluster],
    cluster_orcid_affiliation_matches: dict[str, list[dict[str, str]]],
    target_orcid: str,
    seed_affiliation: str = "",
) -> dict[str, list[dict[str, object]]]:
    seed_text = ", ".join(line.strip() for line in seed_affiliation.splitlines() if line.strip())
    seed_institutions = _extract_institution_names(seed_text) if seed_text else []
    campus = _infer_us_university_system_label(seed_text) if seed_text else ""
    if campus:
        seed_institutions.extend(_extract_institution_names(campus))
    seed_keys = {_institution_key(name) for name in seed_institutions}
    by_cluster: dict[str, list[dict[str, object]]] = {}
    for cluster in clusters:
        matched_entries = cluster_orcid_affiliation_matches.get(cluster.cluster_id, [])
        rows: list[dict[str, object]] = []
        for affiliation in cluster.affiliations:
            key = _institution_key(affiliation)
            best_level = ""
            best_name = ""
            for entry in matched_entries:
                entry_key = str(entry.get("key", "")).strip()
                entry_level = str(entry.get("level", "")).strip().lower()
                entry_name = str(entry.get("name", "")).strip()
                if not key or not entry_key:
                    continue
                if key == entry_key:
                    candidate_level = entry_level
                elif (entry_key in key or key in entry_key) and _has_distinctive_institution_overlap(affiliation, entry_name):
                    candidate_level = "contains"
                else:
                    continue
                if _orcid_affiliation_level_rank(candidate_level) > _orcid_affiliation_level_rank(best_level):
                    best_level = candidate_level
                    best_name = entry_name

            matched = bool(best_level)
            rows.append(
                {
                    "name": affiliation,
                    "seed_match": bool(key and key in seed_keys),
                    "matched": matched,
                    "match_level": best_level,
                    "badge_class": _orcid_badge_class(
                        has_identifier_match=False,
                        affiliation_level=best_level,
                    )
                    if matched
                    else "orcid-badge",
                    "badge_title": _orcid_badge_title(
                        has_identifier_match=False,
                        identifier_label="",
                        affiliation_level=best_level,
                        affiliation_label=f"institution match ({best_name})" if best_name else "",
                    )
                    if matched
                    else "",
                    "orcid_record_url": f"https://orcid.org/{target_orcid}" if (target_orcid and matched) else None,
                }
            )
        by_cluster[cluster.cluster_id] = rows
    return by_cluster

def _sanitize_citation_affiliations(citations: list[Citation]) -> int:
    changed = 0
    for citation in citations:
        for author in citation.authors:
            original_affiliation = author.affiliation or ""
            original_blocks = _author_affiliation_blocks(author)
            cleaned_blocks: list[str] = []
            seen_blocks: set[str] = set()
            for block in original_blocks:
                cleaned = _normalize_affiliation_text(block)
                if not cleaned or cleaned in seen_blocks:
                    continue
                seen_blocks.add(cleaned)
                cleaned_blocks.append(cleaned)
            cleaned_affiliation = "; ".join(cleaned_blocks)
            if cleaned_blocks != original_blocks or cleaned_affiliation != original_affiliation:
                author.affiliation_blocks = cleaned_blocks
                author.affiliation = cleaned_affiliation
                changed += 1
    return changed


def _read_uploaded_text(upload: UploadFile | None) -> tuple[str, int]:
    if upload is None:
        return "", 0
    try:
        raw = upload.file.read(MAX_UPLOAD_BYTES + 1)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to read uploaded PMID file: filename=%r", upload.filename)
        return "", 0
    if not raw:
        return "", 0
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Uploaded PMID file is too large. Maximum allowed size is {MAX_UPLOAD_BYTES} bytes."
        )
    return raw.decode("utf-8", errors="ignore"), len(raw)


def _uploaded_filename(upload: UploadFile | None) -> str:
    return (upload.filename or "").strip() if upload is not None else ""


def _record_usage_safe(**kwargs: Any) -> int | None:
    try:
        return record_usage_run(USAGE_DB_PATH, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Usage audit write skipped: %s", exc)
        return None


def _update_usage_safe(record_id: int | None, **kwargs: Any) -> None:
    if record_id is None:
        return
    try:
        update_usage_run(USAGE_DB_PATH, record_id, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Usage audit update skipped for record_id=%s: %s", record_id, exc)


def _fetch_citation_chunks_parallel(
    pmid_chunks: list[list[str]],
    *,
    chunk_label: str,
    pmc_filter: Callable[[Citation], bool] | None = None,
) -> tuple[list[Citation], list[str]]:
    if not pmid_chunks:
        return [], []

    citations_by_chunk: dict[int, list[Citation]] = {}
    errors_by_chunk: dict[int, str] = {}
    max_workers = min(NCBI_FETCH_WORKERS, len(pmid_chunks))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        fetch_options = {"pmc_filter": pmc_filter} if pmc_filter is not None else {}
        future_by_index = {
            executor.submit(client.fetch_citations, chunk, **fetch_options): idx
            for idx, chunk in enumerate(pmid_chunks)
        }
        for future, idx in future_by_index.items():
            chunk = pmid_chunks[idx]
            try:
                citations_by_chunk[idx] = future.result()
            except Exception as exc:  # noqa: BLE001
                errors_by_chunk[idx] = str(exc)
                logger.exception("%s chunk fetch failed for %d PMID(s)", chunk_label, len(chunk))

    citations: list[Citation] = []
    errors: list[str] = []
    for idx in range(len(pmid_chunks)):
        citations.extend(citations_by_chunk.get(idx, []))
        error = errors_by_chunk.get(idx)
        if error:
            errors.append(error)
    return citations, errors


def _admin_username() -> str:
    return os.getenv("ECHIDNA_ADMIN_USER", "").strip()


def _admin_password_hash() -> str:
    return os.getenv("ECHIDNA_ADMIN_PASSWORD_HASH", "").strip()


def _admin_password() -> str:
    return os.getenv("ECHIDNA_ADMIN_PASSWORD", "").strip()


def _require_admin_usage_access(credentials: HTTPBasicCredentials | None = Depends(admin_basic)) -> None:
    username = _admin_username()
    password_hash = _admin_password_hash()
    password = _admin_password()
    if not username or (not password_hash and not password):
        raise HTTPException(status_code=503, detail="Admin usage endpoint not configured")
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )
    username_matches = secrets.compare_digest(credentials.username, username)
    if not username_matches:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )
    try:
        if password_hash:
            password_matches = verify_password_against_hash(credentials.password, password_hash)
        else:
            password_matches = secrets.compare_digest(credentials.password, password)
    except ValueError as exc:
        logger.warning("Invalid admin password hash configuration: %s", exc)
        raise HTTPException(status_code=503, detail="Admin usage endpoint not configured") from exc
    if not password_matches:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )


def _build_out_of_window_rows(
    *,
    citations: list[Citation],
    matches: list[AuthorMatch],
    start_year: int | None,
    end_year: int | None,
    forced_include_pmids: set[str] | None = None,
    orcid_identifier_matches: dict[str, list[str]] | None = None,
    orcid_affiliation_matches: dict[str, dict[str, str]] | None = None,
    target_orcid: str = "",
) -> list[dict[str, object]]:
    if start_year is None or end_year is None:
        return []
    if forced_include_pmids is None:
        forced_include_pmids = set()
    citation_by_pmid = {citation.pmid: citation for citation in citations}
    selected_pmids = {match.pmid for match in matches}
    rows: list[dict[str, object]] = []
    for pmid in selected_pmids:
        if pmid in forced_include_pmids:
            continue
        citation = citation_by_pmid.get(pmid)
        if citation is None:
            continue
        if citation_in_window(citation, start_year, end_year):
            continue
        rows.append(
            {
                "pmid": citation.pmid,
                "pmid_link": f"https://pubmed.ncbi.nlm.nih.gov/{citation.pmid}/",
                "pmcid": citation.pmcid,
                "pmcid_link": f"https://pmc.ncbi.nlm.nih.gov/articles/{citation.pmcid}/" if citation.pmcid else None,
                "year": citation.print_year,
                "journal": citation.journal,
                "title": citation.title,
                "source_badges": _citation_source_badges(citation),
                **_orcid_row_fields(
                    pmid=citation.pmid,
                    target_orcid=target_orcid,
                    orcid_identifier_matches=orcid_identifier_matches,
                    orcid_affiliation_matches=orcid_affiliation_matches,
                ),
            }
        )
    rows.sort(key=_dict_row_sort_key)
    return rows


def _build_excluded_citation_rows(
    *,
    citations: list[Citation],
    excluded_pmids: set[str],
    excluded_reasons: dict[str, str],
    matches: list[AuthorMatch],
    orcid_identifier_matches: dict[str, list[str]] | None = None,
    orcid_affiliation_matches: dict[str, dict[str, str]] | None = None,
    target_orcid: str = "",
) -> list[dict[str, object]]:
    citation_by_pmid = {citation.pmid: citation for citation in citations}
    matched_pmids = {match.pmid for match in matches}
    rows: list[dict[str, object]] = []
    for pmid in sorted(excluded_pmids):
        citation = citation_by_pmid.get(pmid)
        if citation is None:
            continue
        if pmid not in matched_pmids and not (
            citation.pmc_deferred and citation.source_tags & {"qvr", "user", "orcid_works"}
        ):
            continue
        rows.append(
            {
                "pmid": citation.pmid,
                "pmid_link": f"https://pubmed.ncbi.nlm.nih.gov/{citation.pmid}/",
                "pmcid": citation.pmcid,
                "pmcid_link": f"https://pmc.ncbi.nlm.nih.gov/articles/{citation.pmcid}/" if citation.pmcid else None,
                "year": citation.print_year,
                "journal": citation.journal,
                "title": citation.title,
                "reason": excluded_reasons.get(citation.pmid, "Excluded by pre-disambiguation filter"),
                "source_badges": _citation_source_badges(citation),
                **_orcid_row_fields(
                    pmid=citation.pmid,
                    target_orcid=target_orcid,
                    orcid_identifier_matches=orcid_identifier_matches,
                    orcid_affiliation_matches=orcid_affiliation_matches,
                ),
            }
        )
    rows.sort(key=_dict_row_sort_key)
    return rows


def _partition_excluded_citation_rows(
    rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    by_publication_type: list[dict[str, object]] = []
    by_date_window: list[dict[str, object]] = []
    other: list[dict[str, object]] = []
    for row in rows:
        reason = str(row.get("reason", "")).strip().lower()
        if reason.startswith("excluded by publication type"):
            by_publication_type.append(row)
            continue
        if reason.startswith("outside year window"):
            by_date_window.append(row)
            continue
        other.append(row)
    return by_publication_type, by_date_window, other


def _filter_matches_for_analysis(
    *,
    run: RunState,
    selected_cluster_ids: set[str],
    selected_pmids: set[str],
    pmid_filter_enabled: int,
    forced_excluded_pmids: set[str],
) -> list[AuthorMatch]:
    return [
        match
        for match in run.matches
        if (
            (match.cluster_id in selected_cluster_ids or match.pmid in forced_excluded_pmids)
            and (pmid_filter_enabled == 0 or match.pmid in selected_pmids)
            and (match.pmid not in run.excluded_pmids or match.pmid in forced_excluded_pmids)
        )
    ]


def _save_run(run_id: str, run: RunState) -> None:
    _prune_expired_runs()
    RUNS[run_id] = run
    try:
        _save_run_to_disk(run_id, run)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Run-state disk persistence skipped for run_id=%s: %s", run_id, exc)


def _run_file(run_id: str) -> Path:
    return RUNS_DIR / f"{run_id}.json"


def _run_is_expired(run: RunState, *, now: float | None = None) -> bool:
    if now is None:
        now = time.time()
    return run.created_at <= 0 or (now - run.created_at) > RUN_TTL_SECONDS


def _delete_run_file(run_id: str) -> None:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        return
    try:
        _run_file(run_id).unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Run-state disk cleanup skipped for run_id=%s: %s", run_id, exc)


def _prune_expired_runs(*, now: float | None = None) -> None:
    if now is None:
        now = time.time()

    _prune_expired_disambiguation_jobs(now=now)

    expired_run_ids = [run_id for run_id, run in RUNS.items() if _run_is_expired(run, now=now)]
    for run_id in expired_run_ids:
        RUNS.pop(run_id, None)
        _delete_run_file(run_id)

    if not RUNS_DIR.exists():
        return

    ttl_cutoff = now - RUN_TTL_SECONDS
    for target in RUNS_DIR.glob("*.json"):
        if target.stat().st_mtime > ttl_cutoff:
            continue
        run_id = target.stem
        if not RUN_ID_PATTERN.fullmatch(run_id):
            continue
        try:
            target.unlink()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run-state file cleanup skipped for run_id=%s: %s", run_id, exc)


def _prune_expired_disambiguation_jobs(*, now: float | None = None) -> None:
    if now is None:
        now = time.time()
    with DISAMBIGUATION_JOBS_LOCK:
        expired_run_ids = [
            run_id
            for run_id, job in DISAMBIGUATION_JOBS.items()
            if job.status in {"completed", "failed"} and (now - job.created_at) > RUN_TTL_SECONDS
        ]
        for run_id in expired_run_ids:
            DISAMBIGUATION_JOBS.pop(run_id, None)


def _save_disambiguation_job(run_id: str, job: DisambiguationJobState) -> None:
    _prune_expired_disambiguation_jobs()
    with DISAMBIGUATION_JOBS_LOCK:
        DISAMBIGUATION_JOBS[run_id] = job


def _load_disambiguation_job(run_id: str) -> DisambiguationJobState | None:
    _prune_expired_disambiguation_jobs()
    with DISAMBIGUATION_JOBS_LOCK:
        return DISAMBIGUATION_JOBS.get(run_id)


def _update_disambiguation_job(
    run_id: str,
    *,
    status: str | None = None,
    phase: str | None = None,
    error_message: str | None = None,
) -> None:
    with DISAMBIGUATION_JOBS_LOCK:
        job = DISAMBIGUATION_JOBS.get(run_id)
        if job is None:
            return
        if status is not None:
            job.status = status
        if phase is not None:
            job.phase = phase
        if error_message is not None:
            job.error_message = error_message
        job.updated_at = time.time()


def _save_run_to_disk(run_id: str, run: RunState) -> None:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        logger.warning("Refused to persist run with invalid id format: %r", run_id)
        return
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(RUNS_DIR, 0o700)
    target = _run_file(run_id)
    temp = target.with_suffix(".json.tmp")
    payload = _serialize_run(run)
    temp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.chmod(temp, 0o600)
    temp.replace(target)
    os.chmod(target, 0o600)


def _load_run_from_disk(run_id: str) -> RunState | None:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        return None
    try:
        target = _run_file(run_id)
        if not target.exists():
            return None
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Run-state disk load skipped for run_id=%s: %s", run_id, exc)
        return None
    try:
        created_at_fallback = target.stat().st_mtime
        run = _deserialize_run(payload, created_at_fallback=created_at_fallback)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to parse run-state payload for run_id=%s", run_id)
        return None
    if _run_is_expired(run):
        _delete_run_file(run_id)
        return None
    return run


def _serialize_run(run: RunState) -> dict[str, Any]:
    return {
        "created_at": run.created_at,
        "seed_affiliation": run.seed_affiliation,
        "author_name": run.author_name,
        "target_orcid": run.target_orcid,
        "start_year": run.start_year,
        "end_year": run.end_year,
        "excluded_type_terms": list(run.excluded_type_terms),
        "citations": [_serialize_citation(citation) for citation in run.citations],
        "clusters": [_serialize_cluster(cluster) for cluster in run.clusters],
        "matches": [_serialize_match(match) for match in run.matches],
        "excluded_pmids": sorted(run.excluded_pmids),
        "excluded_reasons": dict(run.excluded_reasons),
        "orcid_identifier_matches": {k: list(v) for k, v in run.orcid_identifier_matches.items()},
        "orcid_affiliation_matches": {k: {str(sub_k): str(sub_v) for sub_k, sub_v in value.items()} for k, value in run.orcid_affiliation_matches.items()},
        "orcid_sync_error": run.orcid_sync_error,
        "verified_aliases": [alias.raw for alias in run.verified_aliases],
        "orcid_work_identifiers": (
            {kind: sorted(values) for kind, values in run.orcid_work_identifiers.items()}
            if run.orcid_work_identifiers is not None else None
        ),
        "warnings": list(run.warnings),
    }


def _deserialize_run(payload: dict[str, Any], *, created_at_fallback: float | None = None) -> RunState:
    start_raw = payload.get("start_year")
    end_raw = payload.get("end_year")
    created_at_raw = payload.get("created_at", created_at_fallback)
    try:
        created_at = float(created_at_raw) if created_at_raw is not None else time.time()
    except (TypeError, ValueError):
        created_at = time.time()
    work_identifiers = payload.get("orcid_work_identifiers")
    return RunState(
        author_name=str(payload["author_name"]),
        seed_affiliation=str(payload.get("seed_affiliation", "")),
        target_orcid=str(payload.get("target_orcid", "")),
        start_year=(int(start_raw) if start_raw is not None else None),
        end_year=(int(end_raw) if end_raw is not None else None),
        excluded_type_terms=[str(v) for v in payload.get("excluded_type_terms", [])],
        citations=[_deserialize_citation(item) for item in payload.get("citations", [])],
        clusters=[_deserialize_cluster(item) for item in payload.get("clusters", [])],
        matches=[_deserialize_match(item) for item in payload.get("matches", [])],
        excluded_pmids={str(v) for v in payload.get("excluded_pmids", [])},
        excluded_reasons={str(k): str(v) for k, v in dict(payload.get("excluded_reasons", {})).items()},
        orcid_identifier_matches={
            str(k): [str(item) for item in values]
            for k, values in dict(payload.get("orcid_identifier_matches", {})).items()
            if isinstance(values, list)
        },
        orcid_affiliation_matches={
            str(k): {str(sub_k): str(sub_v) for sub_k, sub_v in dict(value).items()}
            for k, value in dict(payload.get("orcid_affiliation_matches", {})).items()
            if isinstance(value, dict)
        },
        orcid_sync_error=(str(payload.get("orcid_sync_error", "")).strip() or None),
        warnings=[str(v) for v in payload.get("warnings", [])],
        created_at=created_at,
        verified_aliases=tuple(parse_target_name(str(alias)) for alias in payload.get("verified_aliases", [])),
        orcid_work_identifiers=(
            {kind: {str(value) for value in work_identifiers.get(kind, [])} for kind in ("pmid", "pmcid", "doi")}
            if isinstance(work_identifiers, dict) else None
        ),
    )


def _split_affiliation_blocks(raw_affiliation: str) -> list[str]:
    return [piece.strip() for piece in re.split(r"[;|]+", raw_affiliation) if piece.strip()]


def _author_affiliation_blocks(author: Any) -> list[str]:
    raw_blocks = getattr(author, "affiliation_blocks", [])
    blocks = [str(value).strip() for value in raw_blocks if str(value).strip()] if isinstance(raw_blocks, list) else []
    if blocks:
        return blocks
    return _split_affiliation_blocks(str(getattr(author, "affiliation", "")))


def _serialize_author(author: Any) -> dict[str, Any]:
    affiliation_blocks = _author_affiliation_blocks(author)
    return {
        "position": int(author.position),
        "last_name": str(author.last_name),
        "fore_name": str(author.fore_name),
        "initials": str(author.initials),
        "affiliation": str(author.affiliation),
        "affiliation_blocks": affiliation_blocks,
        "orcid": str(getattr(author, "orcid", "")),
    }


def _deserialize_author(payload: dict[str, Any]) -> Any:
    from app.models import Author

    raw_blocks = payload.get("affiliation_blocks", [])
    if isinstance(raw_blocks, list):
        affiliation_blocks = [str(value).strip() for value in raw_blocks if str(value).strip()]
    else:
        affiliation_blocks = []
    if not affiliation_blocks:
        affiliation_blocks = _split_affiliation_blocks(str(payload.get("affiliation", "")))

    return Author(
        position=int(payload["position"]),
        last_name=str(payload.get("last_name", "")),
        fore_name=str(payload.get("fore_name", "")),
        initials=str(payload.get("initials", "")),
        affiliation=str(payload.get("affiliation", "")).strip() or "; ".join(affiliation_blocks),
        affiliation_blocks=affiliation_blocks,
        orcid=str(payload.get("orcid", "")),
    )


def _serialize_citation(citation: Citation) -> dict[str, Any]:
    return {
        "pmid": citation.pmid,
        "pmcid": citation.pmcid,
        "title": citation.title,
        "journal": citation.journal,
        "print_year": citation.print_year,
        "print_date": citation.print_date,
        "authors": [_serialize_author(author) for author in citation.authors],
        "publication_types": list(citation.publication_types),
        "source_for_roles": citation.source_for_roles,
        "co_first_positions": sorted(citation.co_first_positions),
        "co_senior_positions": sorted(citation.co_senior_positions),
        "notes": list(citation.notes),
        "doi": citation.doi,
        "source_tags": sorted(citation.source_tags),
        "update_in_pmids": sorted(citation.update_in_pmids),
        "update_of_pmids": sorted(citation.update_of_pmids),
        "byline_conflict": citation.byline_conflict,
        "article_affiliations": citation.article_affiliations,
        "role_evidence": [
            {"kind": item.kind, "source": item.source, "positions": list(item.positions), "text": item.text}
            for item in citation.role_evidence
        ],
        "inferred_co_first_positions": sorted(citation.inferred_co_first_positions),
        "inferred_co_senior_positions": sorted(citation.inferred_co_senior_positions),
        "role_review_positions": sorted(citation.role_review_positions),
        "computed_author_seed_pmids": citation.computed_author_seed_pmids,
        "pmc_deferred": citation.pmc_deferred,
    }


def _deserialize_citation(payload: dict[str, Any]) -> Citation:
    return Citation(
        pmid=str(payload.get("pmid", "")),
        pmcid=payload.get("pmcid"),
        title=str(payload.get("title", "")),
        journal=str(payload.get("journal", "")),
        print_year=payload.get("print_year"),
        print_date=str(payload.get("print_date", "")),
        authors=[_deserialize_author(item) for item in payload.get("authors", [])],
        publication_types=[str(v) for v in payload.get("publication_types", [])],
        source_for_roles=str(payload.get("source_for_roles", "pubmed")),  # type: ignore[arg-type]
        co_first_positions={int(v) for v in payload.get("co_first_positions", [])},
        co_senior_positions={int(v) for v in payload.get("co_senior_positions", [])},
        notes=[str(v) for v in payload.get("notes", [])],
        doi=(str(payload.get("doi", "")).strip() or None),
        source_tags={str(v) for v in payload.get("source_tags", [])},
        update_in_pmids={str(v) for v in payload.get("update_in_pmids", [])},
        update_of_pmids={str(v) for v in payload.get("update_of_pmids", [])},
        byline_conflict=bool(payload.get("byline_conflict", False)),
        article_affiliations=[str(v) for v in payload.get("article_affiliations", [])],
        role_evidence=[
            RoleEvidence(item["kind"], item["source"], tuple(int(v) for v in item["positions"]), str(item["text"]))
            for item in payload.get("role_evidence", [])
        ],
        inferred_co_first_positions={int(v) for v in payload.get("inferred_co_first_positions", [])},
        inferred_co_senior_positions={int(v) for v in payload.get("inferred_co_senior_positions", [])},
        role_review_positions={int(v) for v in payload.get("role_review_positions", [])},
        computed_author_seed_pmids=[str(v) for v in payload.get("computed_author_seed_pmids", [])],
        pmc_deferred=bool(payload.get("pmc_deferred", False)),
    )


def _serialize_cluster(cluster: Cluster) -> dict[str, Any]:
    return {
        "cluster_id": cluster.cluster_id,
        "label": cluster.label,
        "mention_count": cluster.mention_count,
        "years": list(cluster.years),
        "affiliations": list(cluster.affiliations),
    }


def _deserialize_cluster(payload: dict[str, Any]) -> Cluster:
    return Cluster(
        cluster_id=str(payload.get("cluster_id", "")),
        label=str(payload.get("label", "")),
        mention_count=int(payload.get("mention_count", 0)),
        years=[int(v) for v in payload.get("years", [])],
        affiliations=[str(v) for v in payload.get("affiliations", [])],
    )


def _serialize_match(match: AuthorMatch) -> dict[str, Any]:
    return {
        "pmid": match.pmid,
        "position": match.position,
        "method": match.method,
        "author": _serialize_author(match.author),
        "cluster_id": match.cluster_id,
        "verified_alias": match.verified_alias,
    }


def _deserialize_match(payload: dict[str, Any]) -> AuthorMatch:
    return AuthorMatch(
        pmid=str(payload.get("pmid", "")),
        position=int(payload.get("position", 0)),
        method=str(payload.get("method", "initials")),  # type: ignore[arg-type]
        author=_deserialize_author(payload.get("author", {})),
        cluster_id=str(payload.get("cluster_id", "")),
        verified_alias=bool(payload.get("verified_alias", False)),
    )


def _load_run(run_id: str) -> RunState:
    _prune_expired_runs()
    run = RUNS.get(run_id)
    if run is not None:
        if _run_is_expired(run):
            RUNS.pop(run_id, None)
            _delete_run_file(run_id)
        else:
            return run
    run = _load_run_from_disk(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found or expired")
    RUNS[run_id] = run
    return run


def _enrich_restored_citations(run_id: str, run: RunState, pmids: set[str]) -> tuple[str, RunState]:
    restored = [deepcopy(citation) for citation in run.citations if citation.pmc_deferred and citation.pmid in pmids]
    if not restored:
        return run_id, run

    client.enrich_pmc_citations(restored)
    _sanitize_citation_affiliations(restored)
    orcid_matches = dict(run.orcid_identifier_matches)
    if run.orcid_work_identifiers is not None:
        new_matches = orcid_client.match_citations(
            run.target_orcid, restored, work_identifiers=run.orcid_work_identifiers,
        )
        for citation in restored:
            if new_ids := new_matches.get(citation.pmid):
                existing_ids = orcid_matches.get(citation.pmid, [])
                orcid_matches[citation.pmid] = sorted(set(existing_ids) | set(new_ids))
                citation.source_tags.add("orcid_works")

    _, matches = build_clusters(
        restored, parse_target_name(run.author_name), target_orcid=run.target_orcid,
        verified_aliases=run.verified_aliases,
    )
    restored_by_pmid = {citation.pmid: citation for citation in restored}
    enriched_run = replace(
        run,
        citations=[restored_by_pmid.get(citation.pmid, citation) for citation in run.citations],
        matches=[match for match in run.matches if match.pmid not in restored_by_pmid] + matches,
        orcid_identifier_matches=orcid_matches,
        orcid_affiliation_matches={
            pmid: match for pmid, match in run.orcid_affiliation_matches.items() if pmid not in restored_by_pmid
        },
    )
    # Keep concurrent submissions independent. The form carries this run's enriched snapshot forward.
    enriched_run_id = uuid.uuid4().hex
    _save_run(enriched_run_id, enriched_run)
    return enriched_run_id, enriched_run


def _index_context(
    *,
    author_name: str,
    author_orcid: str,
    start_year: int,
    end_year: int,
    pmids: str,
    all_years: bool,
    include_preprints: bool,
    extra_excluded_types: str,
    default_excluded_type_options: list[str],
    selected_default_excluded_types: list[str],
    error: str | None,
    notice: str | None = None,
    seed_pmids: str = "",
    seed_affiliation: str = "",
) -> dict[str, object]:
    return {
        "author_name": author_name,
        "author_orcid": author_orcid,
        "start_year": start_year,
        "end_year": end_year,
        "pmids": pmids,
        "seed_pmids": seed_pmids,
        "seed_affiliation": seed_affiliation,
        "all_years": all_years,
        "include_preprints": include_preprints,
        "extra_excluded_types": extra_excluded_types,
        "default_excluded_type_options": default_excluded_type_options,
        "selected_default_excluded_types": selected_default_excluded_types,
        "year_options": _year_options(),
        "error": error,
        "notice": notice,
    }


def _usage_record_replay_context(record: dict[str, Any]) -> dict[str, object]:
    default_excluded_type_options = _publication_type_exclusion_options()
    all_years = bool(record["all_years"])
    start_year = record["start_year"]
    end_year = record["end_year"]
    if not isinstance(start_year, int):
        start_year = date.today().year - 5
    if not isinstance(end_year, int):
        end_year = date.today().year

    excluded_type_terms = _dedupe_terms([str(item) for item in record["excluded_type_terms"]])
    selected_default_excluded_types = [term for term in default_excluded_type_options if term in excluded_type_terms]
    extra_excluded_types = "\n".join(
        term
        for term in excluded_type_terms
        if term not in default_excluded_type_options and term != PREPRINT_PUBLICATION_TYPE
    )

    uploaded_filename = str(record["uploaded_filename"]).strip()
    notice = f"Loaded diagnostic record {record['id']} for replay."
    if uploaded_filename:
        notice += f" Original upload {uploaded_filename!r} has been restored into the PMID text box."

    seed_pmids = set(record["seed_pmids"])
    pmids_text = str(record["submitted_pmids_text"])
    manual_pmids = parse_pmids(pmids_text)
    if seed_pmids.intersection(manual_pmids):
        # Older records also stored imported PMIDs in the text box.
        pmids_text = "\n".join(pmid for pmid in manual_pmids if pmid not in seed_pmids)

    return _index_context(
        author_name=str(record["author_name"]),
        author_orcid=str(record["target_orcid"]),
        start_year=start_year,
        end_year=end_year,
        pmids=pmids_text,
        all_years=all_years,
        include_preprints=bool(record["include_preprints"]),
        extra_excluded_types=extra_excluded_types,
        default_excluded_type_options=default_excluded_type_options,
        selected_default_excluded_types=selected_default_excluded_types,
        error=None,
        notice=notice,
        seed_pmids="\n".join(record["seed_pmids"]),
        seed_affiliation=str(record["seed_affiliation"]),
    )


def _acquire_disambiguation_slot() -> bool:
    return DISAMBIGUATION_SEMAPHORE.acquire(blocking=False)


def _busy_disambiguation_response(
    request: Request,
    *,
    author_name: str,
    author_orcid: str,
    start_year: int,
    end_year: int,
    pmids: str,
    seed_pmids: str,
    seed_affiliation: str,
    all_years: bool,
    include_preprints: bool,
    extra_excluded_types: str,
    default_excluded_type_options: list[str],
    selected_default_excluded_types: list[str],
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "index.html",
        _index_context(
            author_name=author_name,
            author_orcid=author_orcid,
            start_year=start_year,
            end_year=end_year,
            pmids=pmids,
            seed_pmids=seed_pmids,
            seed_affiliation=seed_affiliation,
            all_years=all_years,
            include_preprints=include_preprints,
            extra_excluded_types=extra_excluded_types,
            default_excluded_type_options=default_excluded_type_options,
            selected_default_excluded_types=selected_default_excluded_types,
            error="Server busy, retry shortly.",
        ),
        status_code=503,
        headers={"Retry-After": str(BUSY_RETRY_AFTER_SECONDS)},
    )


def _disambiguation_result_context(
    *,
    run: RunState,
    run_id: str,
    errors: list[str] | None = None,
    selected_excluded_pmids: set[str] | None = None,
) -> dict[str, object]:
    eligible_citations = [citation for citation in run.citations if citation.pmid not in run.excluded_pmids]
    eligible_matches = [match for match in run.matches if match.pmid not in run.excluded_pmids]
    matched_pmids = {match.pmid for match in eligible_matches}
    unmatched_orcid_works = sorted(
        (
            citation for citation in eligible_citations
            if "orcid_works" in citation.source_tags and citation.pmid not in matched_pmids
        ),
        key=lambda citation: -(citation.print_year or 0),
    )
    citation_by_pmid = {citation.pmid: citation for citation in eligible_citations}
    cluster_label_by_id = {cluster.cluster_id: cluster.label for cluster in run.clusters}

    cluster_citation_rows = _build_cluster_citation_rows(
        citations=eligible_citations,
        matches=eligible_matches,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
    )
    cluster_orcid_affiliation_matches = _build_cluster_orcid_affiliation_matches(cluster_citation_rows)
    cluster_affiliation_display_rows = _build_cluster_affiliation_display_rows(
        clusters=run.clusters,
        cluster_orcid_affiliation_matches=cluster_orcid_affiliation_matches,
        seed_affiliation=run.seed_affiliation,
        target_orcid=run.target_orcid,
    )

    missing_affiliation_rows: list[dict[str, object]] = []
    for match in eligible_matches:
        matched_citation = citation_by_pmid.get(match.pmid)
        if matched_citation is None:
            continue
        affiliation = match.author.affiliation or ""
        reason = _missing_affiliation_reason(matched_citation, affiliation)
        if not reason:
            continue
        missing_affiliation_rows.append(
            {
                "cluster_label": cluster_label_by_id.get(match.cluster_id, match.cluster_id),
                "pmid": matched_citation.pmid,
                "pmid_link": f"https://pubmed.ncbi.nlm.nih.gov/{matched_citation.pmid}/",
                "pmcid": matched_citation.pmcid,
                "pmcid_link": f"https://pmc.ncbi.nlm.nih.gov/articles/{matched_citation.pmcid}/" if matched_citation.pmcid else None,
                "year": matched_citation.print_year,
                "source_for_roles": matched_citation.source_for_roles,
                "affiliation": affiliation or "(no affiliation listed)",
                "missing_reason": reason,
                "notes": "; ".join(matched_citation.notes),
                "source_badges": _citation_source_badges(matched_citation),
                **_orcid_row_fields(
                    pmid=matched_citation.pmid,
                    target_orcid=run.target_orcid,
                    orcid_identifier_matches=run.orcid_identifier_matches,
                    orcid_affiliation_matches=run.orcid_affiliation_matches,
                ),
            }
        )
    missing_affiliation_rows.sort(key=_dict_row_sort_key)

    excluded_citation_rows = _build_excluded_citation_rows(
        citations=run.citations,
        excluded_pmids=run.excluded_pmids,
        excluded_reasons=run.excluded_reasons,
        matches=run.matches,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
    )
    (
        excluded_citation_rows_by_type,
        excluded_citation_rows_by_window,
        excluded_citation_rows_other,
    ) = _partition_excluded_citation_rows(excluded_citation_rows)

    return {
        "run_id": run_id,
        "author_name": run.author_name,
        "target_orcid": run.target_orcid,
        "start_year": run.start_year,
        "end_year": run.end_year,
        "year_window_label": _year_window_label(run.start_year, run.end_year),
        "clusters": run.clusters,
        "cluster_citation_rows": cluster_citation_rows,
        "cluster_affiliation_display_rows": cluster_affiliation_display_rows,
        "seed_affiliation": run.seed_affiliation,
        "errors": [*run.warnings, *(errors or [])],
        "unmatched_orcid_works": unmatched_orcid_works,
        "missing_affiliation_rows": missing_affiliation_rows,
        "excluded_citation_rows": excluded_citation_rows,
        "excluded_citation_rows_by_type": excluded_citation_rows_by_type,
        "excluded_citation_rows_by_window": excluded_citation_rows_by_window,
        "excluded_citation_rows_other": excluded_citation_rows_other,
        "selected_excluded_pmids": sorted(selected_excluded_pmids or set()),
        "excluded_out_of_window": len(excluded_citation_rows_by_window),
        "excluded_by_type": len(excluded_citation_rows_by_type),
        "orcid_sync_error": run.orcid_sync_error,
    }


def _render_disambiguation_result(
    request: Request,
    *,
    run: RunState,
    run_id: str,
    errors: list[str] | None = None,
    selected_excluded_pmids: set[str] | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "disambiguate.html",
        _disambiguation_result_context(
            run=run,
            run_id=run_id,
            errors=errors,
            selected_excluded_pmids=selected_excluded_pmids,
        ),
        status_code=status_code,
    )


def _run_disambiguation_job(
    run_id: str,
    usage_record_id: int | None,
    request_state: DisambiguationRequestState,
) -> None:
    perf_enabled = perf_logging_enabled()
    disambiguate_started_at = time.perf_counter() if perf_enabled else 0.0
    user_pubmed_fetch_seconds = 0.0
    litsense_query_seconds = 0.0
    discovered_pubmed_fetch_seconds = 0.0
    sanitize_seconds = 0.0
    orcid_identifier_seconds = 0.0
    filter_seconds = 0.0
    build_clusters_seconds = 0.0
    orcid_affiliation_seconds = 0.0
    save_run_seconds = 0.0
    user_chunk_count = 0
    discovery_chunk_count = 0
    target_orcid = request_state.target_orcid
    target = parse_target_name(request_state.author_name)
    window_start = None if request_state.all_years_enabled else request_state.start_year
    window_end = None if request_state.all_years_enabled else request_state.end_year
    discovered_pmids: list[str] = []

    def eligible_for_pmc(citation: Citation) -> bool:
        return citation_in_window(citation, window_start, window_end) and not (
            citation_matches_excluded_type(citation, request_state.excluded_type_terms)[0]
        )

    try:
        _update_disambiguation_job(
            run_id,
            status="running",
            phase="Fetching submitted PubMed citations and eligible PMC articles",
        )
        citations: list[Citation] = []
        errors: list[str] = []
        stage_started_at = time.perf_counter() if perf_enabled else 0.0
        submitted_pmids = set(request_state.parsed_pmids)
        user_chunks = split_chunks(request_state.parsed_pmids)
        user_chunk_count = len(user_chunks)
        chunk_citations, chunk_errors = _fetch_citation_chunks_parallel(
            user_chunks,
            chunk_label="Input PMID",
            pmc_filter=eligible_for_pmc,
        )
        citations.extend(chunk_citations)
        errors.extend(chunk_errors)
        if perf_enabled:
            user_pubmed_fetch_seconds = time.perf_counter() - stage_started_at

        work_identifiers: dict[str, set[str]] | None = None
        pmc_work_pmids: dict[str, str] = {}
        doi_work_pmids: set[str] = set()
        orcid_sync_warnings: list[str] = []
        if target_orcid:
            _update_disambiguation_job(run_id, status="running", phase="Looking up public ORCID works")
            stage_started_at = time.perf_counter() if perf_enabled else 0.0
            try:
                work_identifiers = orcid_client.fetch_work_identifiers(target_orcid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("ORCID works lookup failed for %s: %s", target_orcid, exc)
                orcid_sync_warnings.append("public works lookup and identifier cross-check unavailable")
            if work_identifiers is not None:
                pmc_work_pmids, pmc_warnings = client.resolve_pmcids(work_identifiers["pmcid"])
                doi_work_pmids, doi_warnings = client.search_doi_pmids(work_identifiers["doi"])
                errors.extend(pmc_warnings + doi_warnings)
            if perf_enabled:
                orcid_identifier_seconds = time.perf_counter() - stage_started_at

        overlap_pmids = set(pmc_work_pmids)
        if work_identifiers is not None:
            overlap_pmids.update(orcid_client.match_citations(
                target_orcid, citations, work_identifiers=work_identifiers,
            ))
        computed_seeds = select_computed_author_seeds(
            citations, target, target_orcid=target_orcid,
            qvr_pmids=request_state.seed_pmids, orcid_work_pmids=overlap_pmids,
        )
        litsense_seeds_by_pmid: dict[str, list[str]] = {}
        litsense_orcid_pmids: set[str] = set()
        stage_started_at = time.perf_counter() if perf_enabled else 0.0
        _update_disambiguation_job(run_id, status="running", phase="Querying PubMed Computed Authors")
        logger.info("Computed Authors seed PMIDs in priority order: %s", [citation.pmid for citation, _ in computed_seeds])
        with ThreadPoolExecutor(max_workers=1) as executor:
            orcid_future = executor.submit(
                client.fetch_litsense_pmids_by_orcid, target_orcid=target_orcid,
            ) if target_orcid else None
            for citation, author in computed_seeds:
                try:
                    found_pmids = client.fetch_litsense_pmids_by_query(
                        seed_pmid=citation.pmid, author_name=f"{author.last_name}, {author.initials or author.fore_name}",
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Computed Authors search failed for seed PMID %s: %s", citation.pmid, exc)
                    errors.append(f"Computed Authors search unavailable for seed PMID {citation.pmid}")
                    continue
                for pmid in found_pmids:
                    litsense_seeds_by_pmid.setdefault(pmid, []).append(citation.pmid)

            if orcid_future is not None:
                try:
                    litsense_orcid_pmids = orcid_future.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Computed Authors search by ORCID failed for %s: %s", target_orcid, exc)
                    errors.append("Computed Authors search by ORCID unavailable")
        if perf_enabled:
            litsense_query_seconds = time.perf_counter() - stage_started_at

        _update_disambiguation_job(run_id, status="running", phase="Searching PubMed for the author")
        aliases: list[Author] = []
        for citation in citations:
            if citation.byline_conflict:
                continue
            verified = [
                author for author in citation.authors
                if target_orcid and normalize_orcid(author.orcid) == target_orcid
            ]
            if not verified and citation.pmid in request_state.seed_pmids:
                verified = [
                    author for author in citation.authors
                    if match_author(author, target, target_orcid) == (True, "given")
                ]
            if len(verified) == 1:
                aliases.append(verified[0])
        pubmed_pmids, search_warnings = client.search_author_pmids(
            target, target_orcid=target_orcid, aliases=aliases, start_year=window_start, end_year=window_end,
        )
        errors.extend(search_warnings)

        litsense_pmids = set(litsense_seeds_by_pmid) | litsense_orcid_pmids
        orcid_direct_pmids = work_identifiers["pmid"] if work_identifiers is not None else set()
        non_doi_candidates = litsense_pmids | pubmed_pmids | orcid_direct_pmids | set(pmc_work_pmids)
        existing_pmids = {citation.pmid for citation in citations}
        discovered_pmids = sorted((non_doi_candidates | doi_work_pmids) - existing_pmids, key=int)
        if discovered_pmids:
            _update_disambiguation_job(
                run_id,
                status="running",
                phase=f"Fetching {len(discovered_pmids)} PubMed citations and eligible PMC articles",
            )
            stage_started_at = time.perf_counter() if perf_enabled else 0.0
            discovery_chunks = split_chunks(discovered_pmids)
            discovery_chunk_count = len(discovery_chunks)
            # A DOI-only candidate with no DOI in PubMed may need PMC to verify the ORCID work.
            needs_doi_verification = doi_work_pmids - non_doi_candidates
            chunk_citations, chunk_errors = _fetch_citation_chunks_parallel(
                discovery_chunks,
                chunk_label="Discovered PMID",
                pmc_filter=lambda citation: eligible_for_pmc(citation) or (
                    citation.pmid in needs_doi_verification and not citation.doi
                ),
            )
            citations.extend(chunk_citations)
            errors.extend(chunk_errors)
            if perf_enabled:
                discovered_pubmed_fetch_seconds = time.perf_counter() - stage_started_at

        orcid_identifier_matches: dict[str, list[str]] = {}
        orcid_affiliation_matches: dict[str, dict[str, str]] = {}
        if work_identifiers is not None:
            orcid_identifier_matches = orcid_client.match_citations(
                target_orcid, citations, work_identifiers=work_identifiers,
            )
            for citation in citations:
                if citation.pmid in pmc_work_pmids:
                    matches = set(orcid_identifier_matches.get(citation.pmid, []))
                    orcid_identifier_matches[citation.pmid] = sorted(matches | {"pmcid"})
            # PubMed DOI queries can return incidental hits. Verify the identifier on the fetched record.
            citations = [
                citation for citation in citations
                if citation.pmid in submitted_pmids
                or citation.pmid in non_doi_candidates
                or citation.pmid in orcid_identifier_matches
            ]

        _update_disambiguation_job(
            run_id,
            status="running",
            phase="Normalizing author affiliations",
        )
        stage_started_at = time.perf_counter() if perf_enabled else 0.0
        cleaned_affiliations = _sanitize_citation_affiliations(citations)
        if perf_enabled:
            sanitize_seconds = time.perf_counter() - stage_started_at
        if cleaned_affiliations:
            logger.info("Post-fetch affiliation sanitation updated %d author affiliation value(s)", cleaned_affiliations)

        for citation in citations:
            if citation.pmid in request_state.seed_pmids:
                citation.source_tags.add("qvr")
            elif citation.pmid in submitted_pmids:
                citation.source_tags.add("user")
            if citation.pmid in litsense_pmids:
                citation.source_tags.add("litsense")
                citation.computed_author_seed_pmids = litsense_seeds_by_pmid.get(citation.pmid, [])
            if citation.pmid in orcid_identifier_matches:
                citation.source_tags.add("orcid_works")
            if citation.pmid in pubmed_pmids:
                citation.source_tags.add("pubmed_search")

        _update_disambiguation_job(
            run_id,
            status="running",
            phase="Filtering citations and building author clusters",
        )
        stage_started_at = time.perf_counter() if perf_enabled else 0.0
        in_window_citations = [
            citation
            for citation in citations
            if citation_in_window(citation, window_start, window_end)
        ]
        in_window_pmids = {citation.pmid for citation in in_window_citations}
        excluded_out_of_window = 0 if request_state.all_years_enabled else (len(citations) - len(in_window_citations))
        excluded_pmids: set[str] = {
            citation.pmid
            for citation in citations
            if citation.pmid not in in_window_pmids
        }
        excluded_reasons: dict[str, str] = {
            citation.pmid: f"Outside year window {_year_window_label(window_start, window_end)}"
            for citation in citations
            if citation.pmid not in in_window_pmids
        }
        excluded_by_type = 0
        disambiguation_citations = in_window_citations
        if request_state.excluded_type_terms:
            type_filtered: list[Citation] = []
            for citation in in_window_citations:
                is_excluded, matched_types = citation_matches_excluded_type(
                    citation,
                    request_state.excluded_type_terms,
                )
                if is_excluded:
                    excluded_by_type += 1
                    citation.notes.append(
                        f"Excluded by publication type filter: {', '.join(matched_types)}"
                    )
                    excluded_pmids.add(citation.pmid)
                    excluded_reasons[citation.pmid] = (
                        f"Excluded by publication type: {', '.join(matched_types)}"
                    )
                    continue
                type_filtered.append(citation)
            disambiguation_citations = type_filtered
        logger.info(
            "Window/type filters before disambiguation: in_window=%d, excluded_out_of_window=%d, excluded_by_type=%d",
            len(disambiguation_citations),
            excluded_out_of_window,
            excluded_by_type,
        )
        if perf_enabled:
            filter_seconds = time.perf_counter() - stage_started_at

        stage_started_at = time.perf_counter() if perf_enabled else 0.0
        verified_names = dict.fromkeys(
            (author.last_name, author.fore_name) for author in aliases
            if target_orcid and normalize_orcid(author.orcid) == target_orcid
            and author.last_name and author.fore_name
        )
        verified_aliases = tuple(parse_target_name(f"{last}, {fore}") for last, fore in verified_names)
        clusters, eligible_matches = build_clusters(
            disambiguation_citations, target, target_orcid=target_orcid, verified_aliases=verified_aliases,
        )
        _, all_matches = build_clusters(
            citations, target, target_orcid=target_orcid, verified_aliases=verified_aliases,
        )
        if perf_enabled:
            build_clusters_seconds = time.perf_counter() - stage_started_at

        if target_orcid:
            matched_affiliations_by_pmid: dict[str, list[str]] = {}
            for match in all_matches:
                affiliation = (match.author.affiliation or "").strip()
                if not affiliation:
                    continue
                matched_affiliations_by_pmid.setdefault(match.pmid, []).append(affiliation)
            if matched_affiliations_by_pmid:
                _update_disambiguation_job(
                    run_id,
                    status="running",
                    phase="Checking ORCiD affiliations",
                )
                stage_started_at = time.perf_counter() if perf_enabled else 0.0
                try:
                    orcid_affiliation_matches = orcid_client.match_affiliations(
                        target_orcid,
                        matched_affiliations_by_pmid,
                    )
                    logger.info(
                        "ORCiD affiliation cross-check completed: matched %d/%d citation(s)",
                        len(orcid_affiliation_matches),
                        len(matched_affiliations_by_pmid),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("ORCiD affiliation cross-check failed for %s: %s", target_orcid, exc)
                    orcid_sync_warnings.append("affiliation cross-check unavailable")
                if perf_enabled:
                    orcid_affiliation_seconds = time.perf_counter() - stage_started_at

        orcid_sync_error: str | None = None
        if orcid_sync_warnings:
            orcid_sync_error = "ORCiD " + "; ".join(orcid_sync_warnings)
            errors.append(orcid_sync_error)

        _update_disambiguation_job(
            run_id,
            status="running",
            phase="Saving Step 1 results",
        )
        stage_started_at = time.perf_counter() if perf_enabled else 0.0
        _save_run(
            run_id,
            RunState(
                author_name=request_state.author_name,
                target_orcid=target_orcid,
                start_year=window_start,
                end_year=window_end,
                excluded_type_terms=request_state.excluded_type_terms,
                citations=citations,
                clusters=clusters,
                matches=all_matches,
                excluded_pmids=excluded_pmids,
                excluded_reasons=excluded_reasons,
                orcid_identifier_matches=orcid_identifier_matches,
                orcid_affiliation_matches=orcid_affiliation_matches,
                orcid_sync_error=orcid_sync_error,
                warnings=errors,
                seed_affiliation=request_state.seed_affiliation,
                verified_aliases=verified_aliases,
                orcid_work_identifiers=work_identifiers,
            ),
        )
        if perf_enabled:
            save_run_seconds = time.perf_counter() - stage_started_at

        _update_usage_safe(
            usage_record_id,
            run_id=run_id,
            status=("completed_with_errors" if errors else "completed"),
            error_message="; ".join(errors),
            citation_count=len(citations),
            error_count=len(errors),
        )

        if perf_enabled:
            logger.info(
                (
                    "perf disambiguate run_id=%s input_pmids=%d user_chunks=%d discovered_pmids=%d "
                    "discovery_chunks=%d ncbi_fetch_workers=%d citations=%d eligible_matches=%d all_matches=%d clusters=%d "
                    "user_pubmed_fetch_seconds=%.3f litsense_query_seconds=%.3f "
                    "discovered_pubmed_fetch_seconds=%.3f sanitize_seconds=%.3f "
                    "orcid_identifier_seconds=%.3f filter_seconds=%.3f "
                    "build_clusters_seconds=%.3f orcid_affiliation_seconds=%.3f "
                    "render_context_seconds=%.3f save_run_seconds=%.3f total_seconds=%.3f"
                ),
                run_id,
                len(request_state.parsed_pmids),
                user_chunk_count,
                len(discovered_pmids),
                discovery_chunk_count,
                NCBI_FETCH_WORKERS,
                len(citations),
                len(eligible_matches),
                len(all_matches),
                len(clusters),
                user_pubmed_fetch_seconds,
                litsense_query_seconds,
                discovered_pubmed_fetch_seconds,
                sanitize_seconds,
                orcid_identifier_seconds,
                filter_seconds,
                build_clusters_seconds,
                orcid_affiliation_seconds,
                0.0,
                save_run_seconds,
                time.perf_counter() - disambiguate_started_at,
            )

        _update_disambiguation_job(run_id, status="completed", phase="Complete")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Disambiguation job failed for run_id=%s", run_id)
        _update_usage_safe(
            usage_record_id,
            run_id=run_id,
            status="failed",
            error_message=str(exc),
        )
        _update_disambiguation_job(
            run_id,
            status="failed",
            phase="Failed",
            error_message=str(exc),
        )
    finally:
        DISAMBIGUATION_SEMAPHORE.release()


def _render_analysis_result(
    request: Request,
    *,
    run: RunState,
    run_id: str,
    selected_cluster_ids: set[str],
    selected_pmids: set[str],
    selected_excluded_pmids: set[str],
    pmid_filter_enabled: int,
    analysis: AnalysisResult,
    start_year: int | None,
    end_year: int | None,
    force_report: bool = False,
    out_of_window_rows: list[dict[str, object]] | None = None,
) -> HTMLResponse:
    if analysis.uncertain_indices and not force_report:
        logger.info(
            "Analysis has %d citation(s) eligible for review",
            len(analysis.uncertain_indices),
        )
        row_data = _with_row_render_fields(
            analysis,
            orcid_identifier_matches=run.orcid_identifier_matches,
            orcid_affiliation_matches=run.orcid_affiliation_matches,
            target_orcid=run.target_orcid,
            orcid_identifier_checked=_orcid_identifier_crosscheck_available(
                target_orcid=run.target_orcid,
                orcid_sync_error=run.orcid_sync_error,
            ),
        )
        target = parse_target_name(run.author_name)
        review_order = sorted(
            analysis.uncertain_indices,
            key=lambda index: (
                analysis.rows[index].identity_review,
                -analysis.rows[index].identity_support,
            ),
        )
        priority_rows: list[dict[str, object]] = []
        optional_rows: list[dict[str, object]] = []
        for index in review_order:
            row = analysis.rows[index]
            evidence = list(row.identity_evidence)
            for author in row.citation.authors:
                author_orcid = normalize_orcid(author.orcid)
                if (
                    run.target_orcid and author_orcid and author_orcid != run.target_orcid
                    and match_author(author, target)[0]
                ):
                    evidence.append(f"Byline position {author.position} has a different ORCID ({author_orcid})")
            render_row = {
                **row_data[index],
                "identity_review": row.identity_review,
                "identity_evidence": evidence,
                "identity_evidence_pmids": row.identity_evidence_pmids,
                "position_choices": [
                    {
                        "position": author.position,
                        "name": f"{author.fore_name or author.initials} {author.last_name}".strip(),
                        "affiliation": author.affiliation,
                        "orcid": author.orcid,
                    }
                    for author in row.citation.authors if author.position in row.review_positions
                ],
            }
            optional = (
                row.include
                and row.role_unresolved
                and not row.identity_review
                and not row.citation.byline_conflict
                and not (row.matched_positions & row.citation.role_review_positions)
            )
            (optional_rows if optional else priority_rows).append(render_row)
        return templates.TemplateResponse(
            request,
            "review_uncertain.html",
            {
                "run_id": run_id,
                "selected_cluster_ids": sorted(selected_cluster_ids),
                "selected_pmids": sorted(selected_pmids),
                "selected_excluded_pmids": sorted(selected_excluded_pmids),
                "pmid_filter_enabled": pmid_filter_enabled,
                "priority_rows": priority_rows,
                "optional_rows": optional_rows,
            },
        )

    summary = format_summary(analysis.rows, start_year, end_year)
    row_data = _with_row_render_fields(
        analysis,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
        orcid_identifier_checked=_orcid_identifier_crosscheck_available(
            target_orcid=run.target_orcid,
            orcid_sync_error=run.orcid_sync_error,
        ),
    )
    for report_row, row in zip(row_data, analysis.rows, strict=True):
        author_count = len(row.citation.authors)
        if author_count > REPORT_AUTHOR_LIST_LIMIT:
            report_row["long_author_count"] = author_count
            author_roles = _report_author_roles(row.citation, row.matched_positions)
            if row.role_unresolved:
                for author_role in author_roles:
                    author_role["role"] = "Role unresolved"
            report_row["matched_author_roles"] = author_roles
    accepted_uncertain_pmids = sorted(
        {
            row.citation.pmid
            for row in analysis.rows
            if row.uncertainty_reasons and row.include
        }
    )
    # Preserve the existing report order within each confidence group.
    excluded_rows = [row for row in row_data if not row["include"]]
    included_pubmed_rows = [row for row in row_data if row["include"] and row["role_source"] != "pmc"]
    included_pmc_rows = [row for row in row_data if row["include"] and row["role_source"] == "pmc"]
    report_rows = excluded_rows + included_pubmed_rows + included_pmc_rows
    orcid_pmids = {pmid for pmid, identifiers in run.orcid_identifier_matches.items() if identifiers}
    orcid_pmids.update(match.pmid for match in run.matches if match.method == "orcid")
    lower_confidence_pmids = {
        row.citation.pmid
        for row in analysis.rows
        if row.citation.source_tags
        and row.citation.source_tags <= {"user", "litsense", "pubmed_search"}
        and row.citation.pmid not in orcid_pmids
    }
    report_rows.sort(key=lambda row: row["pmid"] not in lower_confidence_pmids)
    visible_pmids = {row["pmid"] for row in report_rows}
    superseding_pmids = {
        row.citation.pmid: row.preprint_superseded_by for row in analysis.rows if row.preprint_superseded_by
    }
    preprints_by_publication: dict[str, list[dict[str, object]]] = {}
    standalone_rows = []
    for report_row in report_rows:
        targets = superseding_pmids.get(str(report_row["pmid"]), [])
        if targets:
            report_row["published_versions"] = [
                {
                    "pmid": pmid,
                    "href": f"#report-pmid-{pmid}" if pmid in visible_pmids else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                }
                for pmid in targets
            ]
            parent = next((pmid for pmid in targets if pmid in visible_pmids), None)
            if parent is not None:
                preprints_by_publication.setdefault(parent, []).append(report_row)
                report_row["nested_preprint"] = True
                continue
        standalone_rows.append(report_row)
    report_rows = [
        item
        for report_row in standalone_rows
        for item in (report_row, *preprints_by_publication.get(str(report_row["pmid"]), []))
    ]
    return templates.TemplateResponse(
        request,
        "report.html",
        {
            "summary": summary,
            "publication_breakdown": publication_breakdown(analysis.rows),
            "rows": report_rows,
            "out_of_window_rows": out_of_window_rows or [],
            "start_year": start_year,
            "end_year": end_year,
            "year_window_label": _year_window_label(start_year, end_year),
            "run_id": run_id,
            "selected_cluster_ids": sorted(selected_cluster_ids),
            "selected_pmids": sorted(selected_pmids),
            "selected_excluded_pmids": sorted(selected_excluded_pmids),
            "pmid_filter_enabled": pmid_filter_enabled,
            "accepted_uncertain_pmids": accepted_uncertain_pmids,
            "author_position_entries": [
                f"{row.citation.pmid}::{row.reviewed_position}"
                for row in analysis.rows if row.reviewed_position is not None
            ],
        },
    )


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    year = date.today().year
    default_excluded_type_options = _publication_type_exclusion_options()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "author_name": "",
            "author_orcid": "",
            "start_year": year - 5,
            "end_year": year,
            "pmids": "",
            "all_years": False,
            "include_preprints": True,
            "extra_excluded_types": "",
            "default_excluded_type_options": default_excluded_type_options,
            "selected_default_excluded_types": list(default_excluded_type_options),
            "year_options": _year_options(),
            "error": None,
            "notice": None,
        },
    )


@app.get("/orcid-search")
def orcid_search(
    author_name: str = Query(..., min_length=2),
    limit: int = Query(default=25, ge=1, le=50),
) -> dict[str, object]:
    query = author_name.strip()
    if len(query) < 2:
        raise HTTPException(status_code=400, detail="Enter at least 2 characters for ORCiD search")

    try:
        matches = orcid_client.search_profiles(query, limit=limit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("ORCiD profile search failed for %r: %s", query, exc)
        raise HTTPException(status_code=502, detail="ORCiD search unavailable") from exc

    return {
        "author_name": query,
        "matches": matches,
    }


@app.get("/admin/usage")
def admin_usage(
    _: None = Depends(_require_admin_usage_access),
    limit: int = Query(default=50, ge=1, le=200),
    author_name: str = Query(default=""),
    status: str = Query(default=""),
) -> dict[str, object]:
    try:
        items = fetch_usage_runs(
            USAGE_DB_PATH,
            limit=limit,
            author_name=author_name,
            status=status,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Usage audit fetch failed: %s", exc)
        raise HTTPException(status_code=500, detail="Usage audit unavailable") from exc
    for item in items:
        item["rerun_url"] = f"/admin/usage/{item['id']}/rerun"
    return {"items": items}


@app.get("/admin/usage/{record_id}/rerun", response_class=HTMLResponse)
def admin_usage_rerun(
    request: Request,
    record_id: int,
    _: None = Depends(_require_admin_usage_access),
) -> HTMLResponse:
    try:
        record = fetch_usage_run_by_id(USAGE_DB_PATH, record_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Usage audit replay lookup failed for record_id=%s: %s", record_id, exc)
        raise HTTPException(status_code=500, detail="Usage audit unavailable") from exc
    if record is None:
        raise HTTPException(status_code=404, detail="Usage record not found")
    return templates.TemplateResponse(
        request,
        "index.html",
        _usage_record_replay_context(record),
    )


@app.get("/echidna.jpg", include_in_schema=False)
def landing_image() -> FileResponse:
    if not LANDING_IMAGE_PATH.is_file():
        raise HTTPException(status_code=404, detail="echidna.jpg not found")
    return FileResponse(LANDING_IMAGE_PATH, media_type="image/jpeg")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    if not FAVICON_PATH.is_file():
        raise HTTPException(status_code=404, detail="favicon.ico not found")
    return FileResponse(FAVICON_PATH, media_type="image/x-icon")


def _disambiguation_progress_context(
    run_id: str,
    job: DisambiguationJobState,
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "author_name": job.request.author_name,
        "target_orcid": job.request.target_orcid,
        "pmid_count": len(job.request.parsed_pmids),
        "status": job.status,
        "phase": job.phase,
        "error_message": job.error_message,
        "status_url": f"/runs/{run_id}/status",
        "result_url": f"/runs/{run_id}",
        "poll_interval_ms": 2000,
    }


@app.get("/runs/{run_id}/progress", response_class=HTMLResponse)
def disambiguation_progress(request: Request, run_id: str) -> Response:
    job = _load_disambiguation_job(run_id)
    if job is None:
        _load_run(run_id)
        return RedirectResponse(url=f"/runs/{run_id}", status_code=303)
    if job.status == "completed":
        try:
            _load_run(run_id)
        except HTTPException:
            context = _disambiguation_progress_context(run_id, job)
            context["status"] = "failed"
            context["phase"] = "Results unavailable"
            context["error_message"] = "Disambiguation completed, but saved results are unavailable."
            return templates.TemplateResponse(
                request,
                "disambiguate_progress.html",
                context,
                headers={"Cache-Control": "no-store"},
            )
        return RedirectResponse(url=f"/runs/{run_id}", status_code=303)
    return templates.TemplateResponse(
        request,
        "disambiguate_progress.html",
        _disambiguation_progress_context(run_id, job),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/runs/{run_id}/status")
def disambiguation_status(run_id: str) -> dict[str, object]:
    job = _load_disambiguation_job(run_id)
    if job is not None:
        if job.status == "completed":
            try:
                _load_run(run_id)
            except HTTPException:
                return {
                    "run_id": run_id,
                    "status": "failed",
                    "phase": "Results unavailable",
                    "error_message": "Disambiguation completed, but saved results are unavailable.",
                    "elapsed_seconds": max(0.0, round(time.time() - job.created_at, 1)),
                    "result_url": None,
                }
        return {
            "run_id": run_id,
            "status": job.status,
            "phase": job.phase,
            "error_message": job.error_message,
            "elapsed_seconds": max(0.0, round(time.time() - job.created_at, 1)),
            "result_url": f"/runs/{run_id}" if job.status == "completed" else None,
        }

    _load_run(run_id)
    return {
        "run_id": run_id,
        "status": "completed",
        "phase": "Complete",
        "error_message": None,
        "elapsed_seconds": None,
        "result_url": f"/runs/{run_id}",
    }


@app.get("/runs/{run_id}", response_class=HTMLResponse)
def disambiguation_result(request: Request, run_id: str) -> Response:
    try:
        run = _load_run(run_id)
    except HTTPException:
        job = _load_disambiguation_job(run_id)
        if job is None:
            raise
        return RedirectResponse(url=f"/runs/{run_id}/progress", status_code=303)
    return _render_disambiguation_result(
        request,
        run=run,
        run_id=run_id,
    )


@app.post("/disambiguate", response_class=HTMLResponse)
def disambiguate(
    request: Request,
    author_name: str = Form(...),
    author_orcid: str = Form(default=""),
    pmids: str = Form(default=""),
    seed_pmids: str = Form(default=""),
    seed_affiliation: str = Form(default=""),
    pmid_file: UploadFile | None = File(default=None),
    start_year: int = Form(...),
    end_year: int = Form(...),
    all_years: str | None = Form(default=None),
    include_preprints: str | None = Form(default=None),
    default_excluded_types: list[str] = Form(default=[]),
    default_excluded_types_present: str | None = Form(default=None),
    extra_excluded_types: str = Form(default=""),
) -> Response:
    submitted_seed_pmids = parse_pmids(seed_pmids)
    seed_affiliation = seed_affiliation.strip()
    seed_pmid_set = set(submitted_seed_pmids)
    seed_pmids = "\n".join(submitted_seed_pmids)
    all_years_enabled = all_years is not None
    include_preprints_enabled = include_preprints is not None
    uploaded_filename = _uploaded_filename(pmid_file)
    default_excluded_type_options = _publication_type_exclusion_options()
    if default_excluded_types_present is None:
        # Backward compatibility for clients that do not submit the checklist fields.
        selected_default_excluded_types = list(default_excluded_type_options)
    else:
        selected_default_excluded_types = _selected_default_excluded_type_terms(
            default_excluded_types, default_excluded_type_options
        )
    excluded_type_terms = _dedupe_terms(selected_default_excluded_types + parse_type_terms(extra_excluded_types))
    if not include_preprints_enabled:
        excluded_type_terms = _dedupe_terms([PREPRINT_PUBLICATION_TYPE] + excluded_type_terms)
    logger.info(
        "Disambiguation request received: author=%r, target_orcid=%r, start_year=%s, end_year=%s, all_years=%s, include_preprints=%s, excluded_type_terms=%d",
        author_name,
        author_orcid,
        start_year,
        end_year,
        all_years_enabled,
        include_preprints_enabled,
        len(excluded_type_terms),
    )
    try:
        parse_target_name(author_name)
        target_orcid = parse_target_orcid(author_orcid)
    except ValueError as exc:
        _record_usage_safe(
            run_id="",
            author_name=author_name,
            target_orcid=author_orcid,
            start_year=start_year,
            end_year=end_year,
            all_years=all_years_enabled,
            include_preprints=include_preprints_enabled,
            excluded_type_terms=excluded_type_terms,
            submitted_pmids_text=pmids,
            uploaded_filename=uploaded_filename,
            uploaded_size_bytes=0,
            parsed_pmids=[],
            seed_pmids=submitted_seed_pmids,
            seed_affiliation=seed_affiliation,
            status="rejected_invalid_author",
            error_message=str(exc),
        )
        return templates.TemplateResponse(
            request,
            "index.html",
            _index_context(
                author_name=author_name,
                author_orcid=author_orcid,
                start_year=start_year,
                end_year=end_year,
                pmids=pmids,
                seed_pmids=seed_pmids,
                seed_affiliation=seed_affiliation,
                all_years=all_years_enabled,
                include_preprints=include_preprints_enabled,
                extra_excluded_types=extra_excluded_types,
                default_excluded_type_options=default_excluded_type_options,
                selected_default_excluded_types=selected_default_excluded_types,
                error=str(exc),
            ),
            status_code=400,
        )

    try:
        pmid_file_text, uploaded_size_bytes = _read_uploaded_text(pmid_file)
    except ValueError as exc:
        _record_usage_safe(
            run_id="",
            author_name=author_name,
            target_orcid=target_orcid,
            start_year=start_year,
            end_year=end_year,
            all_years=all_years_enabled,
            include_preprints=include_preprints_enabled,
            excluded_type_terms=excluded_type_terms,
            submitted_pmids_text=pmids,
            uploaded_filename=uploaded_filename,
            uploaded_size_bytes=MAX_UPLOAD_BYTES + 1,
            parsed_pmids=[],
            seed_pmids=submitted_seed_pmids,
            seed_affiliation=seed_affiliation,
            status="rejected_upload_too_large",
            error_message=str(exc),
        )
        return templates.TemplateResponse(
            request,
            "index.html",
            _index_context(
                author_name=author_name,
                author_orcid=author_orcid,
                start_year=start_year,
                end_year=end_year,
                pmids=pmids,
                seed_pmids=seed_pmids,
                seed_affiliation=seed_affiliation,
                all_years=all_years_enabled,
                include_preprints=include_preprints_enabled,
                extra_excluded_types=extra_excluded_types,
                default_excluded_type_options=default_excluded_type_options,
                selected_default_excluded_types=selected_default_excluded_types,
                error=str(exc),
            ),
            status_code=413,
        )

    combined_pmids_text = "\n".join(part for part in (pmids, pmid_file_text) if part.strip())
    parsed_pmids = list(dict.fromkeys(submitted_seed_pmids + parse_pmids(combined_pmids_text)))
    logger.info("Parsed %d PMID(s) from input", len(parsed_pmids))
    if not parsed_pmids and not target_orcid:
        error_message = "Enter an ORCID or supply at least one PMID to find publications."
        _record_usage_safe(
            run_id="",
            author_name=author_name,
            target_orcid=target_orcid,
            start_year=start_year,
            end_year=end_year,
            all_years=all_years_enabled,
            include_preprints=include_preprints_enabled,
            excluded_type_terms=excluded_type_terms,
            submitted_pmids_text=combined_pmids_text,
            uploaded_filename=uploaded_filename,
            uploaded_size_bytes=uploaded_size_bytes,
            parsed_pmids=[],
            seed_pmids=submitted_seed_pmids,
            seed_affiliation=seed_affiliation,
            status="rejected_no_pmids",
            error_message=error_message,
        )
        return templates.TemplateResponse(
            request,
            "index.html",
            _index_context(
                author_name=author_name,
                author_orcid=author_orcid,
                start_year=start_year,
                end_year=end_year,
                pmids=pmids,
                seed_pmids=seed_pmids,
                seed_affiliation=seed_affiliation,
                all_years=all_years_enabled,
                include_preprints=include_preprints_enabled,
                extra_excluded_types=extra_excluded_types,
                default_excluded_type_options=default_excluded_type_options,
                selected_default_excluded_types=selected_default_excluded_types,
                error=error_message,
            ),
            status_code=400,
        )

    if len(parsed_pmids) > MAX_PMID_COUNT:
        limit_error = (
            f"Too many PMIDs submitted ({len(parsed_pmids)}). "
            f"Maximum allowed per run is {MAX_PMID_COUNT}. Please split the input into smaller batches."
        )
        _record_usage_safe(
            run_id="",
            author_name=author_name,
            target_orcid=target_orcid,
            start_year=start_year,
            end_year=end_year,
            all_years=all_years_enabled,
            include_preprints=include_preprints_enabled,
            excluded_type_terms=excluded_type_terms,
            submitted_pmids_text=combined_pmids_text,
            uploaded_filename=uploaded_filename,
            uploaded_size_bytes=uploaded_size_bytes,
            parsed_pmids=parsed_pmids,
            seed_pmids=submitted_seed_pmids,
            seed_affiliation=seed_affiliation,
            status="rejected_pmid_limit",
            error_message=limit_error,
        )
        return templates.TemplateResponse(
            request,
            "index.html",
            _index_context(
                author_name=author_name,
                author_orcid=author_orcid,
                start_year=start_year,
                end_year=end_year,
                pmids=pmids,
                seed_pmids=seed_pmids,
                seed_affiliation=seed_affiliation,
                all_years=all_years_enabled,
                include_preprints=include_preprints_enabled,
                extra_excluded_types=extra_excluded_types,
                default_excluded_type_options=default_excluded_type_options,
                selected_default_excluded_types=selected_default_excluded_types,
                error=limit_error,
            ),
            status_code=400,
        )

    if not all_years_enabled and start_year > end_year:
        _record_usage_safe(
            run_id="",
            author_name=author_name,
            target_orcid=target_orcid,
            start_year=start_year,
            end_year=end_year,
            all_years=all_years_enabled,
            include_preprints=include_preprints_enabled,
            excluded_type_terms=excluded_type_terms,
            submitted_pmids_text=combined_pmids_text,
            uploaded_filename=uploaded_filename,
            uploaded_size_bytes=uploaded_size_bytes,
            parsed_pmids=parsed_pmids,
            seed_pmids=submitted_seed_pmids,
            seed_affiliation=seed_affiliation,
            status="rejected_year_window",
            error_message="Start Year must be less than or equal to End Year",
        )
        return templates.TemplateResponse(
            request,
            "index.html",
            _index_context(
                author_name=author_name,
                author_orcid=author_orcid,
                start_year=start_year,
                end_year=end_year,
                pmids=pmids,
                seed_pmids=seed_pmids,
                seed_affiliation=seed_affiliation,
                all_years=all_years_enabled,
                include_preprints=include_preprints_enabled,
                extra_excluded_types=extra_excluded_types,
                default_excluded_type_options=default_excluded_type_options,
                selected_default_excluded_types=selected_default_excluded_types,
                error="Start Year must be less than or equal to End Year",
            ),
            status_code=400,
        )

    if not _acquire_disambiguation_slot():
        _record_usage_safe(
            run_id="",
            author_name=author_name,
            target_orcid=target_orcid,
            start_year=start_year,
            end_year=end_year,
            all_years=all_years_enabled,
            include_preprints=include_preprints_enabled,
            excluded_type_terms=excluded_type_terms,
            submitted_pmids_text=combined_pmids_text,
            uploaded_filename=uploaded_filename,
            uploaded_size_bytes=uploaded_size_bytes,
            parsed_pmids=parsed_pmids,
            seed_pmids=submitted_seed_pmids,
            seed_affiliation=seed_affiliation,
            status="rejected_busy",
            error_message="Server busy, retry shortly.",
        )
        return _busy_disambiguation_response(
            request,
            author_name=author_name,
            author_orcid=author_orcid,
            start_year=start_year,
            end_year=end_year,
            pmids=pmids,
            seed_pmids=seed_pmids,
            seed_affiliation=seed_affiliation,
            all_years=all_years_enabled,
            include_preprints=include_preprints_enabled,
            extra_excluded_types=extra_excluded_types,
            default_excluded_type_options=default_excluded_type_options,
            selected_default_excluded_types=selected_default_excluded_types,
        )

    run_id = uuid.uuid4().hex
    usage_record_id = _record_usage_safe(
        run_id=run_id,
        author_name=author_name,
        target_orcid=target_orcid,
        start_year=start_year,
        end_year=end_year,
        all_years=all_years_enabled,
        include_preprints=include_preprints_enabled,
        excluded_type_terms=excluded_type_terms,
        submitted_pmids_text=combined_pmids_text,
        uploaded_filename=uploaded_filename,
        uploaded_size_bytes=uploaded_size_bytes,
        parsed_pmids=parsed_pmids,
        status="accepted",
        seed_pmids=submitted_seed_pmids,
        seed_affiliation=seed_affiliation,
    )
    request_state = DisambiguationRequestState(
        author_name=author_name,
        target_orcid=target_orcid,
        start_year=start_year,
        end_year=end_year,
        all_years_enabled=all_years_enabled,
        excluded_type_terms=excluded_type_terms,
        parsed_pmids=parsed_pmids,
        seed_pmids=seed_pmid_set,
        seed_affiliation=seed_affiliation,
    )
    _save_disambiguation_job(
        run_id,
        DisambiguationJobState(
            request=request_state,
            status="queued",
            phase="Queued and waiting to start",
        ),
    )
    try:
        DISAMBIGUATION_EXECUTOR.submit(
            _run_disambiguation_job,
            run_id,
            usage_record_id,
            request_state,
        )
        logger.info("Disambiguation job queued: run_id=%s, pmids=%d", run_id, len(parsed_pmids))
        return RedirectResponse(url=f"/runs/{run_id}/progress", status_code=303)
    except Exception as exc:  # noqa: BLE001
        _update_disambiguation_job(
            run_id,
            status="failed",
            phase="Failed",
            error_message=str(exc),
        )
        _update_usage_safe(
            usage_record_id,
            run_id=run_id,
            status="failed",
            error_message=str(exc),
        )
        DISAMBIGUATION_SEMAPHORE.release()
        raise


@app.post("/citation-select", response_class=HTMLResponse)
def citation_select(
    request: Request,
    run_id: str = Form(...),
    selected_cluster_ids: list[str] = Form(default=[]),
    selected_excluded_pmids: list[str] = Form(default=[]),
) -> HTMLResponse:
    run = _load_run(run_id)
    selected = set(selected_cluster_ids)
    forced_excluded_pmids = set(selected_excluded_pmids) & run.excluded_pmids
    if not selected:
        return _render_disambiguation_result(
            request,
            run=run,
            run_id=run_id,
            errors=["Select at least one author identity cluster."],
            selected_excluded_pmids=forced_excluded_pmids,
            status_code=400,
        )

    run_id, run = _enrich_restored_citations(run_id, run, forced_excluded_pmids)

    cluster_label_by_id = {cluster.cluster_id: cluster.label for cluster in run.clusters}
    selected_matches = _filter_matches_for_analysis(
        run=run,
        selected_cluster_ids=selected,
        selected_pmids=set(),
        pmid_filter_enabled=0,
        forced_excluded_pmids=forced_excluded_pmids,
    )
    citation_selection_rows = _build_citation_selection_rows(
        citations=run.citations,
        matches=selected_matches,
        all_matches=run.matches,
        cluster_label_by_id=cluster_label_by_id,
        start_year=run.start_year,
        end_year=run.end_year,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
    )
    analysis = analyze_citations(
        citations=run.citations,
        matches=selected_matches,
        selected_cluster_ids=selected,
        start_year=run.start_year,
        end_year=run.end_year,
        forced_include_pmids=forced_excluded_pmids,
        excluded_pmids=run.excluded_pmids,
        orcid_identifier_matches=run.orcid_identifier_matches,
        identity_matches=run.matches,
    )
    review_pmids = {analysis.rows[index].citation.pmid for index in analysis.uncertain_indices}
    selection_only_rows = [
        row for row in citation_selection_rows
        if str(row["pmid"]) not in review_pmids and row["needs_affiliation_review"]
    ]
    if not selection_only_rows:
        out_of_window_rows = _build_out_of_window_rows(
            citations=run.citations,
            matches=selected_matches,
            start_year=run.start_year,
            end_year=run.end_year,
            forced_include_pmids=forced_excluded_pmids,
            orcid_identifier_matches=run.orcid_identifier_matches,
            orcid_affiliation_matches=run.orcid_affiliation_matches,
            target_orcid=run.target_orcid,
        )
        return _render_analysis_result(
            request,
            run=run,
            run_id=run_id,
            selected_cluster_ids=selected,
            selected_pmids=set(),
            selected_excluded_pmids=forced_excluded_pmids,
            pmid_filter_enabled=0,
            analysis=analysis,
            start_year=run.start_year,
            end_year=run.end_year,
            out_of_window_rows=out_of_window_rows,
        )

    return templates.TemplateResponse(
        request,
        "citation_select.html",
        {
            "run_id": run_id,
            "author_name": run.author_name,
            "target_orcid": run.target_orcid,
            "orcid_sync_error": run.orcid_sync_error,
            "start_year": run.start_year,
            "end_year": run.end_year,
            "year_window_label": _year_window_label(run.start_year, run.end_year),
            "selected_cluster_ids": sorted(selected),
            "selected_excluded_pmids": sorted(forced_excluded_pmids),
            "citation_selection_rows": selection_only_rows,
            "auto_included_pmids": sorted(
                {str(row["pmid"]) for row in citation_selection_rows}
                - {str(row["pmid"]) for row in selection_only_rows}
            ),
        },
    )
@app.post("/analyze", response_class=HTMLResponse)
def analyze(
    request: Request,
    run_id: str = Form(...),
    selected_cluster_ids: list[str] = Form(default=[]),
    selected_pmids: list[str] = Form(default=[]),
    selected_excluded_pmids: list[str] = Form(default=[]),
    pmid_filter_enabled: int = Form(default=0),
) -> HTMLResponse:
    run = _load_run(run_id)
    selected = set(selected_cluster_ids)
    selected_pmid_set = set(selected_pmids)
    forced_excluded_pmids = set(selected_excluded_pmids) & run.excluded_pmids
    run_id, run = _enrich_restored_citations(run_id, run, forced_excluded_pmids)
    logger.info(
        "Analyze request: run_id=%s, selected_clusters=%d, selected_pmids=%d, forced_excluded=%d, pmid_filter_enabled=%d",
        run_id,
        len(selected),
        len(selected_pmid_set),
        len(forced_excluded_pmids),
        pmid_filter_enabled,
    )

    filtered_matches = _filter_matches_for_analysis(
        run=run,
        selected_cluster_ids=selected,
        selected_pmids=selected_pmid_set,
        pmid_filter_enabled=pmid_filter_enabled,
        forced_excluded_pmids=forced_excluded_pmids,
    )

    analysis = analyze_citations(
        citations=run.citations,
        matches=filtered_matches,
        selected_cluster_ids=selected,
        start_year=run.start_year,
        end_year=run.end_year,
        forced_include_pmids=forced_excluded_pmids,
        excluded_pmids=run.excluded_pmids,
        orcid_identifier_matches=run.orcid_identifier_matches,
        identity_matches=run.matches,
    )
    out_of_window_rows = _build_out_of_window_rows(
        citations=run.citations,
        matches=filtered_matches,
        start_year=run.start_year,
        end_year=run.end_year,
        forced_include_pmids=forced_excluded_pmids,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
    )
    return _render_analysis_result(
        request,
        run=run,
        run_id=run_id,
        selected_cluster_ids=selected,
        selected_pmids=selected_pmid_set,
        selected_excluded_pmids=forced_excluded_pmids,
        pmid_filter_enabled=pmid_filter_enabled,
        analysis=analysis,
        start_year=run.start_year,
        end_year=run.end_year,
        out_of_window_rows=out_of_window_rows,
    )


@app.post("/finalize", response_class=HTMLResponse)
def finalize(
    request: Request,
    run_id: str = Form(...),
    selected_cluster_ids: list[str] = Form(default=[]),
    selected_pmids: list[str] = Form(default=[]),
    selected_excluded_pmids: list[str] = Form(default=[]),
    pmid_filter_enabled: int = Form(default=0),
    accepted_row_indices: list[int] = Form(default=[]),
    correction_entries: list[str] = Form(default=[]),
    author_position_entries: list[str] = Form(default=[]),
    review_entries: list[str] = Form(default=[]),
) -> HTMLResponse:
    run = _load_run(run_id)
    selected = set(selected_cluster_ids)
    selected_pmid_set = set(selected_pmids)
    forced_excluded_pmids = set(selected_excluded_pmids) & run.excluded_pmids
    run_id, run = _enrich_restored_citations(run_id, run, forced_excluded_pmids)
    accepted = set(accepted_row_indices)
    logger.info(
        "Finalize request: run_id=%s, selected_clusters=%d, selected_pmids=%d, forced_excluded=%d, pmid_filter_enabled=%d, accepted_uncertain=%d, corrections=%d",
        run_id,
        len(selected),
        len(selected_pmid_set),
        len(forced_excluded_pmids),
        pmid_filter_enabled,
        len(accepted),
        len(review_entries or correction_entries),
    )

    filtered_matches = _filter_matches_for_analysis(
        run=run,
        selected_cluster_ids=selected,
        selected_pmids=selected_pmid_set,
        pmid_filter_enabled=pmid_filter_enabled,
        forced_excluded_pmids=forced_excluded_pmids,
    )

    analysis = analyze_citations(
        citations=run.citations,
        matches=filtered_matches,
        selected_cluster_ids=selected,
        start_year=run.start_year,
        end_year=run.end_year,
        forced_include_pmids=forced_excluded_pmids,
        excluded_pmids=run.excluded_pmids,
        orcid_identifier_matches=run.orcid_identifier_matches,
        identity_matches=run.matches,
    )

    # Review forms opened before the dropdown change still require explicit checkbox confirmation.
    _apply_uncertain_selection_and_corrections(
        analysis=analysis,
        accepted_row_indices=None if review_entries else accepted,
        correction_entries=review_entries or correction_entries,
        author_position_entries=author_position_entries,
    )
    out_of_window_rows = _build_out_of_window_rows(
        citations=run.citations,
        matches=filtered_matches,
        start_year=run.start_year,
        end_year=run.end_year,
        forced_include_pmids=forced_excluded_pmids,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
    )
    return _render_analysis_result(
        request,
        run=run,
        run_id=run_id,
        selected_cluster_ids=selected,
        selected_pmids=selected_pmid_set,
        selected_excluded_pmids=forced_excluded_pmids,
        pmid_filter_enabled=pmid_filter_enabled,
        analysis=analysis,
        start_year=run.start_year,
        end_year=run.end_year,
        force_report=True,
        out_of_window_rows=out_of_window_rows,
    )


@app.post("/report-correct", response_class=HTMLResponse)
def report_correct(
    request: Request,
    run_id: str = Form(...),
    selected_cluster_ids: list[str] = Form(default=[]),
    selected_pmids: list[str] = Form(default=[]),
    selected_excluded_pmids: list[str] = Form(default=[]),
    pmid_filter_enabled: int = Form(default=0),
    accepted_uncertain_pmids: list[str] = Form(default=[]),
    correction_entries: list[str] = Form(default=[]),
    author_position_entries: list[str] = Form(default=[]),
    download: str | None = Form(default=None),
) -> Response:
    run = _load_run(run_id)
    selected = set(selected_cluster_ids)
    selected_pmid_set = set(selected_pmids)
    forced_excluded_pmids = set(selected_excluded_pmids) & run.excluded_pmids
    run_id, run = _enrich_restored_citations(run_id, run, forced_excluded_pmids)
    accepted_uncertain_set = set(accepted_uncertain_pmids)
    logger.info(
        "Report-correct request: run_id=%s, selected_clusters=%d, selected_pmids=%d, forced_excluded=%d, corrections=%d",
        run_id,
        len(selected),
        len(selected_pmid_set),
        len(forced_excluded_pmids),
        len(correction_entries),
    )

    analysis, filtered_matches = _rebuild_analysis_with_overrides(
        run=run,
        selected_cluster_ids=selected,
        selected_pmids=selected_pmid_set,
        selected_excluded_pmids=forced_excluded_pmids,
        pmid_filter_enabled=pmid_filter_enabled,
        accepted_uncertain_pmids=accepted_uncertain_set,
        correction_entries=correction_entries,
        author_position_entries=author_position_entries,
    )
    if (download or "").strip().lower() == "xlsx":
        return _xlsx_response_for_analysis(run=run, analysis=analysis)

    out_of_window_rows = _build_out_of_window_rows(
        citations=run.citations,
        matches=filtered_matches,
        start_year=run.start_year,
        end_year=run.end_year,
        forced_include_pmids=forced_excluded_pmids,
        orcid_identifier_matches=run.orcid_identifier_matches,
        orcid_affiliation_matches=run.orcid_affiliation_matches,
        target_orcid=run.target_orcid,
    )
    return _render_analysis_result(
        request,
        run=run,
        run_id=run_id,
        selected_cluster_ids=selected,
        selected_pmids=selected_pmid_set,
        selected_excluded_pmids=forced_excluded_pmids,
        pmid_filter_enabled=pmid_filter_enabled,
        analysis=analysis,
        start_year=run.start_year,
        end_year=run.end_year,
        force_report=True,
        out_of_window_rows=out_of_window_rows,
    )
