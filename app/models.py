from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

RoleKind = Literal["co-first", "co-senior", "equal-note", "equal-flag", "equal-unclear", "corresponding", "supervision"]


@dataclass(frozen=True, slots=True)
class RoleEvidence:
    kind: RoleKind
    source: Literal["pubmed", "pmc"]
    positions: tuple[int, ...]
    text: str


@dataclass(slots=True)
class Author:
    position: int
    last_name: str
    fore_name: str
    initials: str
    affiliation: str
    affiliation_blocks: list[str] = field(default_factory=list)
    orcid: str = ""


@dataclass(slots=True)
class Citation:
    pmid: str
    pmcid: str | None
    title: str
    journal: str
    print_year: int | None
    print_date: str
    authors: list[Author]
    source_for_roles: Literal["pmc", "pubmed"]
    publication_types: list[str] = field(default_factory=list)
    co_first_positions: set[int] = field(default_factory=set)
    co_senior_positions: set[int] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)
    doi: str | None = None
    source_tags: set[str] = field(default_factory=set)
    update_in_pmids: set[str] = field(default_factory=set)
    update_of_pmids: set[str] = field(default_factory=set)
    byline_conflict: bool = False
    article_affiliations: list[str] = field(default_factory=list)
    role_evidence: list[RoleEvidence] = field(default_factory=list)
    inferred_co_first_positions: set[int] = field(default_factory=set)
    inferred_co_senior_positions: set[int] = field(default_factory=set)
    role_review_positions: set[int] = field(default_factory=set)
    computed_author_seed_pmids: list[str] = field(default_factory=list)
    pmc_deferred: bool = False

    @property
    def first_author_position(self) -> int:
        return min((author.position for author in self.authors), default=0)

    @property
    def last_author_position(self) -> int:
        return max((author.position for author in self.authors), default=0)


@dataclass(slots=True)
class TargetName:
    raw: str
    surname: str
    given: str
    initials: str
    style: Literal["full", "initials"] = "full"


@dataclass(slots=True)
class AuthorMatch:
    pmid: str
    position: int
    method: Literal["orcid", "given", "initials"]
    author: Author
    cluster_id: str
    verified_alias: bool = False


@dataclass(slots=True)
class Cluster:
    cluster_id: str
    label: str
    mention_count: int
    years: list[int]
    affiliations: list[str]


@dataclass(slots=True)
class ReportRow:
    citation: Citation
    counted_overall: bool
    counted_first: bool
    counted_senior: bool
    counted_review_senior: bool = False
    is_review: bool = False
    is_preprint: bool = False
    uncertainty_reasons: list[str] = field(default_factory=list)
    include: bool = True
    forced_include: bool = False
    matched_positions: set[int] = field(default_factory=set)
    preprint_superseded_by: list[str] = field(default_factory=list)
    identity_review: bool = False
    review_positions: set[int] = field(default_factory=set)
    reviewed_position: int | None = None
    identity_evidence: list[str] = field(default_factory=list)
    identity_evidence_pmids: list[str] = field(default_factory=list)
    identity_support: int = 0
    role_unresolved: bool = False
