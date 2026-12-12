import os
import re
import time
from typing import cast

import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.admin_password_hash import main as admin_password_hash_main
from app.auth import scrypt_password_hash, verify_password_against_hash
from app.logic import AnalysisResult, analyze_citations
from app.main import app as fastapi_app
from app.main import (
    BUSY_RETRY_AFTER_SECONDS,
    MAX_PMID_COUNT,
    MAX_UPLOAD_BYTES,
    RunState,
    _apply_uncertain_selection_and_corrections,
    _build_footer_metadata,
    _build_cluster_affiliation_display_rows,
    _build_citation_selection_rows,
    _build_cluster_citation_rows,
    _build_cluster_orcid_affiliation_matches,
    _build_out_of_window_rows,
    _fetch_citation_chunks_parallel,
    _orcid_row_fields,
    _partition_excluded_citation_rows,
    _save_run_to_disk,
    _deserialize_author,
    _deserialize_citation,
    _serialize_author,
    _serialize_citation,
    _selected_default_excluded_type_terms,
    _version_label,
    _with_row_render_fields,
    _xlsx_download_filename,
    _xlsx_response_for_analysis,
)
from app.models import Author, AuthorMatch, Citation, Cluster, ReportRow, RoleEvidence
from app.usage import record_usage_run


@pytest.fixture(autouse=True)
def stub_public_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    monkeypatch.setattr(main_module.client, "search_author_pmids", lambda *args, **kwargs: (set(), []))
    monkeypatch.setattr(
        main_module.orcid_client, "fetch_work_identifiers",
        lambda *args: {"pmid": set(), "doi": set(), "pmcid": set()},
    )


def _citation(pmid: str, *, year: int = 2024) -> Citation:
    return Citation(
        pmid=pmid,
        pmcid=None,
        title="Example title",
        journal="J Test",
        print_year=year,
        print_date=str(year),
        authors=[
            Author(position=1, last_name="Rice", fore_name="Jeffrey", initials="J", affiliation="Inst A"),
            Author(position=2, last_name="Rice", fore_name="James", initials="J", affiliation="Inst B"),
        ],
        source_for_roles="pmc",
    )


def _queued_run_id(response) -> str:
    assert response.status_code == 303
    location = response.headers["location"]
    prefix = "/runs/"
    suffix = "/progress"
    assert location.startswith(prefix)
    assert location.endswith(suffix)
    run_id = location[len(prefix) : -len(suffix)]
    assert run_id
    return run_id


def _wait_for_disambiguation_job(client: TestClient, run_id: str) -> dict[str, object]:
    deadline = time.monotonic() + 5
    status_payload: dict[str, object] = {}
    while time.monotonic() < deadline:
        status_response = client.get(f"/runs/{run_id}/status")
        assert status_response.status_code == 200
        status_payload = status_response.json()
        if status_payload["status"] in {"completed", "failed"}:
            return status_payload
        time.sleep(0.01)
    pytest.fail(f"Timed out waiting for disambiguation job {run_id}: {status_payload}")


def test_author_serialization_roundtrip_preserves_affiliation_blocks() -> None:
    author = Author(
        position=1,
        last_name="Rice",
        fore_name="Jeffrey",
        initials="J",
        affiliation="Inst A; Inst B",
        affiliation_blocks=["Inst A", "Inst B"],
    )

    payload = _serialize_author(author)
    restored = _deserialize_author(payload)

    assert payload["affiliation_blocks"] == ["Inst A", "Inst B"]
    assert restored.affiliation == "Inst A; Inst B"
    assert restored.affiliation_blocks == ["Inst A", "Inst B"]


def test_citation_serialization_preserves_byline_conflict() -> None:
    citation = _citation("101")
    citation.byline_conflict = True
    payload = _serialize_citation(citation)

    assert _deserialize_citation(payload).byline_conflict
    del payload["byline_conflict"]
    assert not _deserialize_citation(payload).byline_conflict


def test_role_evidence_round_trips_and_is_visible_in_report_rows() -> None:
    from io import BytesIO
    from openpyxl import load_workbook

    citation = _citation("555")
    citation.inferred_co_first_positions = {1, 2}
    citation.role_evidence = [
        RoleEvidence("equal-flag", "pubmed", (1, 2), 'EqualContrib="Y"'),
        RoleEvidence("corresponding", "pmc", (2,), 'corresp="yes"'),
        RoleEvidence("supervision", "pmc", (2,), "Supervision"),
    ]
    restored = _deserialize_citation(_serialize_citation(citation))
    assert restored.role_evidence == citation.role_evidence
    assert restored.inferred_co_first_positions == {1, 2}

    analysis = AnalysisResult([ReportRow(restored, True, True, False, matched_positions={2})], [])
    evidence = str(_with_row_render_fields(analysis)[0]["role_evidence"])
    assert "Co-first authorship inferred" in evidence
    assert 'PubMed, byline 1, 2) — EqualContrib="Y"' in evidence
    assert "Corresponding author (PMC JATS" in evidence
    assert "CRediT Supervision (PMC JATS" in evidence
    response = _xlsx_response_for_analysis(run=_run_state("James Rice", None, None), analysis=analysis)
    sheet = load_workbook(BytesIO(response.body)).active
    assert sheet is not None
    assert sheet["J1"].value == "Author role evidence"
    assert sheet["J2"].value == evidence


def test_deserialize_author_backfills_affiliation_blocks_from_legacy_affiliation() -> None:
    payload = {
        "position": 1,
        "last_name": "Rice",
        "fore_name": "Jeffrey",
        "initials": "J",
        "affiliation": "Inst A; Inst B",
        "orcid": "",
    }

    restored = _deserialize_author(payload)

    assert restored.affiliation == "Inst A; Inst B"
    assert restored.affiliation_blocks == ["Inst A", "Inst B"]


@pytest.mark.parametrize("source", ["user", "qvr"])
def test_citation_selection_marks_review_when_multiple_positions_exist_across_all_matches(source: str) -> None:
    citation = _citation("100")
    citation.source_tags = {source}
    selected = AuthorMatch(
        pmid="100",
        position=1,
        method="given",
        author=citation.authors[0],
        cluster_id="cluster-a",
    )
    other = AuthorMatch(
        pmid="100",
        position=2,
        method="given",
        author=citation.authors[1],
        cluster_id="cluster-b",
    )

    rows = _build_citation_selection_rows(
        citations=[citation],
        matches=[selected],
        all_matches=[selected, other],
        cluster_label_by_id={"cluster-a": "Rice, Jeffrey", "cluster-b": "Rice, James"},
        start_year=2021,
        end_year=2026,
    )

    assert len(rows) == 1
    assert rows[0]["needs_review"] is True
    assert "Multiple matched author positions in citation" in str(rows[0]["review_reason"])


@pytest.mark.parametrize("source", ["user", "litsense", "qvr", "orcid_work", "orcid_author"])
def test_definitive_matches_with_known_roles_skip_review(source: str) -> None:
    citation = _citation("101")
    citation.source_for_roles = "pubmed"
    if source in {"user", "litsense", "qvr"}:
        citation.source_tags = {source}
    identifier_matches = {"101": ["PMID"]} if source == "orcid_work" else {}
    citation.authors[0].affiliation = ""
    selected = AuthorMatch(
        pmid="101",
        position=1,
        method="orcid" if source == "orcid_author" else "initials",
        author=citation.authors[0],
        cluster_id="cluster-a",
    )

    rows = _build_citation_selection_rows(
        citations=[citation],
        matches=[selected],
        all_matches=[selected],
        cluster_label_by_id={"cluster-a": "Rice, Jeffrey"},
        start_year=2021,
        end_year=2026,
        orcid_identifier_matches=identifier_matches,
    )

    needs_review = source in {"user", "litsense"}
    assert len(rows) == 1
    assert rows[0]["needs_review"] is needs_review

    result = analyze_citations(
        citations=[citation],
        matches=[selected],
        selected_cluster_ids={"cluster-a"},
        start_year=2021,
        end_year=2026,
        orcid_identifier_matches=identifier_matches,
    )
    assert result.uncertain_indices == ([0] if needs_review else [])
    assert result.rows[0].include is (not needs_review)
    assert result.rows[0].counted_first is True


def test_citation_selection_no_review_when_single_given_match_with_affiliation() -> None:
    citation = _citation("102")
    selected = AuthorMatch(
        pmid="102",
        position=1,
        method="given",
        author=citation.authors[0],
        cluster_id="cluster-a",
    )

    rows = _build_citation_selection_rows(
        citations=[citation],
        matches=[selected],
        all_matches=[selected],
        cluster_label_by_id={"cluster-a": "Rice, Jeffrey"},
        start_year=2021,
        end_year=2026,
    )

    assert len(rows) == 1
    assert rows[0]["needs_review"] is False
    assert rows[0]["review_reason"] == ""


def test_cluster_orcid_affiliation_matches_dedupes_institutions_and_keeps_strongest_level() -> None:
    cluster_rows = {
        "cluster-a": [
            {
                "orcid_affiliation_verified": True,
                "orcid_affiliation_institution": "Brigham and Women's Hospital",
                "orcid_affiliation_level": "contains",
            },
            {
                "orcid_affiliation_verified": True,
                "orcid_affiliation_institution": "Harvard Medical School",
                "orcid_affiliation_level": "possible",
            },
            {
                "orcid_affiliation_verified": True,
                "orcid_affiliation_institution": "Brigham and Women's Hospital",
                "orcid_affiliation_level": "likely",
            },
            {
                "orcid_affiliation_verified": False,
                "orcid_affiliation_institution": "Ignored Institute",
                "orcid_affiliation_level": "verified",
            },
        ]
    }

    matches = _build_cluster_orcid_affiliation_matches(cluster_rows)

    assert matches["cluster-a"] == [
        {
            "key": "brighamandwomenshospital",
            "name": "Brigham and Women's Hospital",
            "level": "likely",
        },
        {
            "key": "harvardmedicalschool",
            "name": "Harvard Medical School",
            "level": "possible",
        },
    ]


def test_cluster_affiliation_display_rows_ignores_generic_contains_overlap() -> None:
    clusters = [
        Cluster(
            cluster_id="cluster-a",
            label="Rice, Jeffrey",
            mention_count=1,
            years=[2024],
            affiliations=["Department of Medicine, University School of Medicine"],
        )
    ]
    cluster_orcid_affiliation_matches = {
        "cluster-a": [
            {
                "key": "harvardmedicalschool",
                "name": "Harvard Medical School",
                "level": "likely",
            }
        ]
    }

    rows_by_cluster = _build_cluster_affiliation_display_rows(
        clusters=clusters,
        cluster_orcid_affiliation_matches=cluster_orcid_affiliation_matches,
        target_orcid="0000-0001-2345-6789",
    )
    rows = rows_by_cluster["cluster-a"]

    assert len(rows) == 1
    assert rows[0]["matched"] is False
    assert rows[0]["match_level"] == ""


def test_seed_affiliation_matches_the_upstate_campus_from_the_suny_address() -> None:
    cluster = Cluster(
        cluster_id="cluster-a",
        label="Perl, Andras",
        mention_count=2,
        years=[2024],
        affiliations=["Upstate Medical University", "Downstate Health Sciences University"],
    )
    rows = _build_cluster_affiliation_display_rows(
        clusters=[cluster],
        cluster_orcid_affiliation_matches={},
        target_orcid="",
        seed_affiliation="Department of Medicine\nState University of New York\n750 East Adams Street\nSyracuse, NY 13210",
    )
    assert [row["seed_match"] for row in rows["cluster-a"]] == [True, False]


def test_orcid_row_fields_hides_citation_badge_for_affiliation_only_match() -> None:
    fields = _orcid_row_fields(
        pmid="200",
        target_orcid="0000-0001-2345-6789",
        orcid_identifier_matches={},
        orcid_affiliation_matches={
            "200": {
                "level": "contains",
                "label": "affiliation contains institution (Brigham and Women's Hospital)",
                "institution": "Brigham and Women's Hospital",
            }
        },
    )

    assert fields["orcid_badge_show"] is False
    assert fields["orcid_affiliation_verified"] is True
    assert fields["orcid_affiliation_level"] == "contains"


def test_with_row_render_fields_adds_note_when_missing_from_orcid_works_list() -> None:
    citation = _citation("200")
    analysis = AnalysisResult(
        rows=[
            ReportRow(
                citation=citation,
                counted_overall=True,
                counted_first=False,
                counted_senior=False,
                counted_review_senior=False,
                is_review=False,
                uncertainty_reasons=[],
                include=True,
                forced_include=False,
                matched_positions={1},
            )
        ],
        uncertain_indices=[],
    )

    rows = _with_row_render_fields(
        analysis,
        orcid_identifier_matches={},
        orcid_affiliation_matches={
            "200": {
                "level": "likely",
                "label": "institution match (Inst A)",
                "institution": "Inst A",
            }
        },
        target_orcid="0000-0001-2345-6789",
        orcid_identifier_checked=True,
    )

    assert "No match from ORCiD" in str(rows[0]["notes"])


def test_with_row_render_fields_skips_missing_orcid_note_when_identifier_check_unavailable() -> None:
    citation = _citation("201")
    analysis = AnalysisResult(
        rows=[
            ReportRow(
                citation=citation,
                counted_overall=True,
                counted_first=False,
                counted_senior=False,
                counted_review_senior=False,
                is_review=False,
                uncertainty_reasons=[],
                include=True,
                forced_include=False,
                matched_positions={1},
            )
        ],
        uncertain_indices=[],
    )

    rows = _with_row_render_fields(
        analysis,
        orcid_identifier_matches={},
        orcid_affiliation_matches={},
        target_orcid="0000-0001-2345-6789",
        orcid_identifier_checked=False,
    )

    assert "No match from ORCiD" not in str(rows[0]["notes"])


def test_with_row_render_fields_adds_superseded_preprint_note() -> None:
    citation = _citation("299")
    citation.publication_types = ["Preprint"]
    analysis = AnalysisResult(
        rows=[
            ReportRow(
                citation=citation,
                counted_overall=False,
                counted_first=False,
                counted_senior=False,
                counted_review_senior=False,
                is_review=False,
                is_preprint=True,
                uncertainty_reasons=[],
                include=False,
                forced_include=False,
                matched_positions={1},
                preprint_superseded_by=["38821936"],
            )
        ],
        uncertain_indices=[],
    )

    rows = _with_row_render_fields(
        analysis,
        orcid_identifier_matches={},
        orcid_affiliation_matches={},
        target_orcid="",
        orcid_identifier_checked=False,
    )

    assert "Preprint skipped: superseded by peer-reviewed PMID(s): 38821936" in str(rows[0]["notes"])
    assert rows[0]["status_label"] == "excluded (superseded preprint)"


def test_fetch_citation_chunks_parallel_preserves_chunk_order(monkeypatch) -> None:
    from app import main as main_module

    def fake_fetch_citations(pmids: list[str], **kwargs) -> list[Citation]:
        if pmids == ["1"]:
            time.sleep(0.05)
        return [_citation(pmid) for pmid in pmids]

    monkeypatch.setattr(main_module, "NCBI_FETCH_WORKERS", 2)
    monkeypatch.setattr(main_module.client, "fetch_citations", fake_fetch_citations)

    citations, errors = _fetch_citation_chunks_parallel(
        [["1"], ["2"]],
        chunk_label="Test",
    )

    assert [citation.pmid for citation in citations] == ["1", "2"]
    assert errors == []


def test_with_row_render_fields_includes_source_badges() -> None:
    citation = _citation("202")
    citation.source_tags = {"qvr", "user", "litsense"}
    analysis = AnalysisResult(
        rows=[
            ReportRow(
                citation=citation,
                counted_overall=True,
                counted_first=False,
                counted_senior=False,
                counted_review_senior=False,
                is_review=False,
                uncertainty_reasons=[],
                include=True,
                forced_include=False,
                matched_positions={1},
            )
        ],
        uncertain_indices=[],
    )

    rows = _with_row_render_fields(
        analysis,
        orcid_identifier_matches={"202": ["pmid"]},
        orcid_affiliation_matches={},
        target_orcid="0000-0002-1428-090X",
        orcid_identifier_checked=False,
    )

    source_badges = cast(list[dict[str, object]], rows[0]["source_badges"])
    labels = [str(item["label"]) for item in source_badges]
    assert labels == ["QVR", "user", "litsense"]
    assert "QVR" in str(source_badges[0]["title"])
    assert "user-supplied" in str(source_badges[1]["title"])
    assert "NCBI’s LitSense" in str(source_badges[2]["title"])
    assert "orcid.org (matched by PMID)" in str(rows[0]["orcid_badge_title"])


@pytest.mark.parametrize(
    ("publication_types", "display"),
    [
        (["Journal Article", "Review", "Research Support"], "Review"),
        (["Journal Article", "Clinical Trial"], "Journal Article, Clinical Trial"),
        (
            ["Journal Article", "Research Support, N.I.H., Extramural", "Research Support, Non-U.S. Gov't"],
            "Journal Article",
        ),
        (["Research Support, N.I.H., extramural"], "(unknown)"),
        (["Research Support"], "(unknown)"),
        ([], "(unknown)"),
    ],
)
def test_report_publication_type_display(publication_types: list[str], display: str) -> None:
    citation = _citation("202")
    citation.publication_types = publication_types
    row = ReportRow(citation=citation, counted_overall=True, counted_first=False, counted_senior=False)

    rendered = _with_row_render_fields(AnalysisResult(rows=[row], uncertain_indices=[]))

    assert rendered[0]["publication_types"] == display


def test_apply_uncertain_selection_and_corrections_applies_mode_only_to_included_rows() -> None:
    uncertain_included = ReportRow(
        citation=_citation("401"),
        counted_overall=False,
        counted_first=False,
        counted_senior=False,
        counted_review_senior=False,
        is_review=False,
        uncertainty_reasons=["matched by initials fallback"],
        include=False,
    )
    uncertain_excluded = ReportRow(
        citation=_citation("402"),
        counted_overall=False,
        counted_first=False,
        counted_senior=False,
        counted_review_senior=False,
        is_review=False,
        uncertainty_reasons=["multiple matching authors"],
        include=False,
    )
    analysis = AnalysisResult(rows=[uncertain_included, uncertain_excluded], uncertain_indices=[0, 1])

    _apply_uncertain_selection_and_corrections(
        analysis=analysis,
        accepted_row_indices={0},
        correction_entries=["401::first_senior_author", "402::coauthor"],
    )

    assert analysis.rows[0].include is True
    assert analysis.rows[0].counted_overall is True
    assert analysis.rows[0].counted_senior is True
    assert analysis.rows[0].is_review is False

    # Excluded uncertain rows remain excluded regardless of dropdown value.
    assert analysis.rows[1].include is False
    assert analysis.rows[1].counted_overall is False


def test_build_cluster_citation_rows_includes_source_badges() -> None:
    citation = _citation("203")
    citation.source_tags = {"litsense"}
    match = AuthorMatch(
        pmid="203",
        position=1,
        method="given",
        author=citation.authors[0],
        cluster_id="cluster-a",
    )

    rows = _build_cluster_citation_rows(citations=[citation], matches=[match])
    cluster_rows = rows["cluster-a"]
    source_badges = cast(list[dict[str, object]], cluster_rows[0]["source_badges"])
    labels = [str(item["label"]) for item in source_badges]

    assert labels == ["litsense"]


def test_partition_excluded_citation_rows_splits_type_and_window() -> None:
    rows: list[dict[str, object]] = [
        {"pmid": "1", "reason": "Excluded by publication type: Editorial"},
        {"pmid": "2", "reason": "Outside year window 2020-2026"},
        {"pmid": "3", "reason": "Excluded by pre-disambiguation filter"},
    ]

    by_type, by_window, other = _partition_excluded_citation_rows(rows)

    assert [str(row["pmid"]) for row in by_type] == ["1"]
    assert [str(row["pmid"]) for row in by_window] == ["2"]
    assert [str(row["pmid"]) for row in other] == ["3"]


def test_selected_default_excluded_type_terms_preserves_default_order_and_filters_unknown() -> None:
    options = ["preprint", "editorial", "comment", "letter"]
    selected = _selected_default_excluded_type_terms(["COMMENT", "letter", "unknown"], options)

    assert selected == ["comment", "letter"]


def test_version_label_shortens_commit_and_handles_missing_values() -> None:
    assert _version_label("0.1.0", "1234567890abcdef") == "0.1.0 (1234567890ab)"
    assert _version_label("0.1.0", None) == "0.1.0 (unknown)"
    assert _version_label(None, None) == "unknown (unknown)"


def test_build_footer_metadata_uses_env_override_and_dependency_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_BUILD_DATETIME", "2026-03-12 14:25:00 UTC")
    monkeypatch.setattr(
        main_module,
        "_distribution_version",
        lambda name: "1.2.3" if name == "echidna" else "0.9.1",
    )
    monkeypatch.setattr(main_module, "_git_commit", lambda _repo_root: "abcdef0123456789abcdef")
    monkeypatch.setattr(main_module, "_distribution_vcs_commit", lambda _name: "fedcba9876543210fedcba")

    metadata = _build_footer_metadata()

    assert metadata == {
        "build_datetime": "2026-03-12 14:25:00 UTC",
        "app_label": "1.2.3 (abcdef012345)",
        "normalizer_label": "0.9.1 (fedcba987654)",
    }


def test_build_out_of_window_rows_preserves_user_source_badge() -> None:
    citation = _citation("204", year=2018)
    citation.source_tags = {"user"}
    match = AuthorMatch(
        pmid="204",
        position=1,
        method="given",
        author=citation.authors[0],
        cluster_id="cluster-a",
    )

    rows = _build_out_of_window_rows(
        citations=[citation],
        matches=[match],
        start_year=2020,
        end_year=2026,
    )

    assert len(rows) == 1
    source_badges = cast(list[dict[str, object]], rows[0]["source_badges"])
    labels = [str(item["label"]) for item in source_badges]
    assert labels == ["user"]


def test_orcid_search_endpoint_returns_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    def fake_search_profiles(author_name: str, limit: int = 12) -> list[dict[str, str]]:
        assert author_name == "Jeffrey Rice"
        assert limit == 3
        return [
            {
                "orcid": "0000-0002-1825-0097",
                "display_name": "Jeffrey Rice",
                "institution": "NIH",
                "country": "US",
                "record_url": "https://orcid.org/0000-0002-1825-0097",
            }
        ]

    monkeypatch.setattr(main_module.orcid_client, "search_profiles", fake_search_profiles)

    client = TestClient(fastapi_app)
    response = client.get("/orcid-search", params={"author_name": "Jeffrey Rice", "limit": 3})

    assert response.status_code == 200
    payload = response.json()
    assert payload["author_name"] == "Jeffrey Rice"
    assert payload["matches"][0]["orcid"] == "0000-0002-1825-0097"


def test_admin_usage_requires_basic_auth(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_ADMIN_USER", "admin")
    monkeypatch.setenv("ECHIDNA_ADMIN_PASSWORD_HASH", scrypt_password_hash("secret", salt=b"0123456789abcdef"))
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")

    client = TestClient(fastapi_app)
    response = client.get("/admin/usage")

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Basic"


def test_admin_usage_rejects_wrong_password(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_ADMIN_USER", "admin")
    monkeypatch.setenv("ECHIDNA_ADMIN_PASSWORD_HASH", scrypt_password_hash("secret", salt=b"0123456789abcdef"))
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")

    client = TestClient(fastapi_app)
    response = client.get("/admin/usage", auth=("admin", "wrong"))

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Basic"


def test_admin_usage_rejects_wrong_username(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_ADMIN_USER", "admin")
    monkeypatch.setenv("ECHIDNA_ADMIN_PASSWORD_HASH", scrypt_password_hash("secret", salt=b"0123456789abcdef"))
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")

    client = TestClient(fastapi_app)
    response = client.get("/admin/usage", auth=("wrong", "secret"))

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Basic"


def test_admin_usage_returns_503_for_malformed_password_hash(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_ADMIN_USER", "admin")
    monkeypatch.setenv("ECHIDNA_ADMIN_PASSWORD_HASH", "not-a-valid-hash")
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")

    client = TestClient(fastapi_app)
    response = client.get("/admin/usage", auth=("admin", "secret"))

    assert response.status_code == 503
    assert response.json() == {"detail": "Admin usage endpoint not configured"}


def test_admin_usage_returns_recorded_disambiguate_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_ADMIN_USER", "admin")
    monkeypatch.setenv("ECHIDNA_ADMIN_PASSWORD_HASH", scrypt_password_hash("secret", salt=b"0123456789abcdef"))
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")
    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main_module.client, "fetch_citations", lambda pmids, **kwargs: [_citation("111")])
    monkeypatch.setattr(
        main_module.client,
        "fetch_litsense_pmids_by_query",
        lambda *, seed_pmid, author_name, max_pages=10: set(),
    )

    client = TestClient(fastapi_app)
    create_response = client.post(
        "/disambiguate",
        data={
            "author_name": "Jeffrey Rice",
            "author_orcid": "",
            "pmids": "111",
            "start_year": "2020",
            "end_year": "2026",
            "all_years": "on",
        },
        follow_redirects=False,
    )

    run_id = _queued_run_id(create_response)
    status_payload = _wait_for_disambiguation_job(client, run_id)
    assert status_payload["status"] == "completed"

    response = client.get("/admin/usage", auth=("admin", "secret"))

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["items"]) == 1
    item = payload["items"][0]
    assert item["author_name"] == "Jeffrey Rice"
    assert item["parsed_pmids"] == ["111"]
    assert item["submitted_pmids_text"] == "111"
    assert item["status"] == "completed"
    assert item["uploaded_filename"] == ""
    assert item["rerun_url"] == f"/admin/usage/{item['id']}/rerun"


def test_start_page_includes_preprints_by_default() -> None:
    response = TestClient(fastapi_app).get("/")

    assert response.status_code == 200
    assert 'name="include_preprints" value="1" checked' in response.text


@pytest.mark.parametrize("stored_pmids_text", ["111\n222", "222"])
def test_admin_usage_rerun_prefills_index_form(
    monkeypatch: pytest.MonkeyPatch, tmp_path, stored_pmids_text: str
) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_ADMIN_USER", "admin")
    monkeypatch.setenv("ECHIDNA_ADMIN_PASSWORD_HASH", scrypt_password_hash("secret", salt=b"0123456789abcdef"))
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")

    record_id = record_usage_run(
        tmp_path / "usage.db",
        run_id="",
        author_name="Laura Donlin",
        target_orcid="0000-0002-1428-090X",
        start_year=2021,
        end_year=2026,
        all_years=False,
        include_preprints=False,
        excluded_type_terms=["editorial", "custom type", "preprint"],
        submitted_pmids_text=stored_pmids_text,
        uploaded_filename="pmids.txt",
        uploaded_size_bytes=8,
        parsed_pmids=["111", "222"],
        seed_pmids=["111"],
        seed_affiliation="University of Kansas Medical Center\nKansas City, KS",
        status="completed",
    )

    client = TestClient(fastapi_app)
    response = client.get(f"/admin/usage/{record_id}/rerun", auth=("admin", "secret"))

    assert response.status_code == 200
    assert "Loaded diagnostic record" in response.text
    assert "Original upload" in response.text
    assert 'value="Laura Donlin"' in response.text
    assert 'value="0000-0002-1428-090X"' in response.text
    assert '>222</textarea>' in response.text
    assert 'name="seed_pmids" type="hidden" value="111"' in response.text
    assert (
        '<textarea id="pi_seed_affiliation" name="seed_affiliation" rows="5">'
        "University of Kansas Medical Center\nKansas City, KS</textarea>"
    ) in response.text
    assert 'name="default_excluded_types" value="editorial" checked' in response.text
    assert 'name="include_preprints" value="1" checked' not in response.text
    assert 'name="extra_excluded_types"' in response.text
    assert "custom type" in response.text


def test_admin_usage_rerun_returns_404_for_unknown_record(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    monkeypatch.setenv("ECHIDNA_ADMIN_USER", "admin")
    monkeypatch.setenv("ECHIDNA_ADMIN_PASSWORD_HASH", scrypt_password_hash("secret", salt=b"0123456789abcdef"))
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")

    client = TestClient(fastapi_app)
    response = client.get("/admin/usage/999/rerun", auth=("admin", "secret"))

    assert response.status_code == 404
    assert response.json() == {"detail": "Usage record not found"}


def test_disambiguate_succeeds_when_usage_audit_writes_fail(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")
    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main_module.client, "fetch_citations", lambda pmids, **kwargs: [_citation("111")])
    monkeypatch.setattr(
        main_module.client,
        "fetch_litsense_pmids_by_query",
        lambda *, seed_pmid, author_name, max_pages=10: set(),
    )
    monkeypatch.setattr(main_module, "record_usage_run", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("db down")))
    monkeypatch.setattr(main_module, "update_usage_run", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("db down")))

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={
            "author_name": "Jeffrey Rice",
            "author_orcid": "",
            "pmids": "111",
            "start_year": "2020",
            "end_year": "2026",
            "all_years": "on",
        },
        follow_redirects=False,
    )

    run_id = _queued_run_id(response)
    status_payload = _wait_for_disambiguation_job(client, run_id)
    assert status_payload["status"] == "completed"
    result_response = client.get(f"/runs/{run_id}")
    assert result_response.status_code == 200
    assert "Step 1: Confirm Author Identity" in result_response.text


def test_scrypt_password_hash_round_trip() -> None:
    password_hash = scrypt_password_hash("secret", salt=b"0123456789abcdef")

    assert password_hash.startswith("scrypt$")
    assert verify_password_against_hash("secret", password_hash) is True
    assert verify_password_against_hash("wrong", password_hash) is False


def test_admin_password_hash_cli_outputs_valid_hash(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = admin_password_hash_main(["secret"])

    captured = capsys.readouterr()
    password_hash = captured.out.strip()

    assert exit_code == 0
    assert password_hash.startswith("scrypt$")
    assert verify_password_against_hash("secret", password_hash) is True


def test_disambiguate_merges_litsense_only_pmids_into_verification_flow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from app import main as main_module

    citation_111 = _citation("111")
    citation_222 = _citation("222")
    citation_by_pmid = {
        "111": citation_111,
        "222": citation_222,
    }
    fetch_batches: list[list[str]] = []
    captured_run: dict[str, RunState] = {}
    original_save_run = main_module._save_run

    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")

    def fake_fetch_citations(pmids: list[str], **kwargs) -> list[Citation]:
        fetch_batches.append(list(pmids))
        return [citation_by_pmid[pmid] for pmid in pmids if pmid in citation_by_pmid]

    monkeypatch.setattr(main_module.client, "fetch_citations", fake_fetch_citations)
    monkeypatch.setattr(
        main_module.client,
        "fetch_litsense_pmids_by_query",
        lambda *, seed_pmid, author_name, max_pages=10: {"111", "222"},
    )

    def fake_save_run(run_id: str, run: RunState) -> None:
        captured_run["state"] = run
        original_save_run(run_id, run)

    monkeypatch.setattr(main_module, "_save_run", fake_save_run)

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={
            "author_name": "Jeffrey Rice",
            "author_orcid": "",
            "pmids": "111",
            "start_year": "2020",
            "end_year": "2026",
            "all_years": "on",
        },
        follow_redirects=False,
    )

    run_id = _queued_run_id(response)
    status_payload = _wait_for_disambiguation_job(client, run_id)
    assert status_payload["status"] == "completed"
    assert fetch_batches == [["111"], ["222"]]

    run = captured_run["state"]
    pmids = {citation.pmid for citation in run.citations}
    assert pmids == {"111", "222"}

    tags_by_pmid = {citation.pmid: citation.source_tags for citation in run.citations}
    assert tags_by_pmid["111"] == {"user", "litsense"}
    assert tags_by_pmid["222"] == {"litsense"}


def test_pmc_enrichment_is_deferred_for_excluded_records_and_runs_on_restore(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    from app import main as main_module

    def pubmed_article(pmid: str, year: int, kind: str, *, known_pmcid: bool = True) -> str:
        authors = (
            ("Lee", "Alex"), ("Rice", "Jeffrey"), ("Stone", "Jane"),
        ) if pmid == "222" else (("Rice", "Jeffrey"),)
        byline = "".join(
            f"<Author><LastName>{last}</LastName><ForeName>{given}</ForeName>"
            f"<Initials>{given[0]}</Initials></Author>" for last, given in authors
        )
        identifier = f'<ArticleId IdType="pmc">PMC{pmid}</ArticleId>' if known_pmcid else ""
        return f"""
        <PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>
          <ArticleTitle>Paper {pmid}</ArticleTitle>
          <Journal><ISOAbbreviation>J Test</ISOAbbreviation>
            <JournalIssue><PubDate><Year>{year}</Year></PubDate></JournalIssue>
          </Journal>
          <AuthorList>{byline}</AuthorList>
          <PublicationTypeList><PublicationType>{kind}</PublicationType></PublicationTypeList>
        </Article></MedlineCitation>
        <PubmedData><ArticleIdList>{identifier}</ArticleIdList></PubmedData></PubmedArticle>
        """

    raw_pubmed = {
        "111": pubmed_article("111", 2024, "Journal Article"),
        "222": pubmed_article("222", 2015, "Journal Article", known_pmcid=False),
        "333": pubmed_article("333", 2024, "Editorial"),
        "444": pubmed_article("444", 2016, "Journal Article"),
    }
    raw_pmc = {
        "PMC111": """
            <article><front><article-meta><contrib-group>
              <contrib contrib-type="author"><name><surname>Rice</surname><given-names>Jeffrey</given-names></name></contrib>
            </contrib-group></article-meta></front></article>
        """,
        "PMC222": """
            <article><front><article-meta><contrib-group>
              <contrib contrib-type="author" equal-contrib="yes">
                <name><surname>Lee</surname><given-names>Alex</given-names></name></contrib>
              <contrib contrib-type="author" equal-contrib="yes">
                <name><surname>Rice</surname><given-names>Jeffrey</given-names></name></contrib>
              <contrib contrib-type="author">
                <name><surname>Stone</surname><given-names>Jane</given-names></name></contrib>
            </contrib-group></article-meta></front></article>
        """,
    }
    pubmed_calls: list[list[str]] = []
    pmc_calls: list[list[str]] = []
    converter_calls: list[list[str]] = []
    discovery_seeds: list[str] = []

    def fetch_pubmed(pmids: list[str]) -> str:
        pubmed_calls.append(pmids)
        return "<PubmedArticleSet>" + "".join(raw_pubmed[pmid] for pmid in pmids) + "</PubmedArticleSet>"

    def fetch_pmc(pmcids: list[str]) -> tuple[dict[str, str], int]:
        pmc_calls.append(pmcids)
        return {pmcid: raw_pmc[pmcid] for pmcid in pmcids}, 1

    def convert(pmids: list[str]) -> dict[str, str]:
        converter_calls.append(pmids)
        return {pmid: f"PMC{pmid}" for pmid in pmids}

    def search_from_seed(*, seed_pmid: str, author_name: str) -> set[str]:
        discovery_seeds.append(seed_pmid)
        return {"444"}

    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")
    monkeypatch.setattr(main_module.client, "_fetch_pubmed_xml", fetch_pubmed)
    monkeypatch.setattr(main_module.client, "_fetch_pmc_xml_map", fetch_pmc)
    monkeypatch.setattr(main_module.client, "_fetch_pmcid_map", convert)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_query", search_from_seed)

    client = TestClient(fastapi_app)
    response = client.post("/disambiguate", data={
        "author_name": "Jeffrey Rice", "seed_pmids": "111\n222\n333", "start_year": "2020", "end_year": "2026",
    }, follow_redirects=False)
    original_run_id = _queued_run_id(response)
    assert _wait_for_disambiguation_job(client, original_run_id)["status"] == "completed"
    original_run = main_module._load_run_from_disk(original_run_id)
    assert original_run is not None
    assert original_run.excluded_pmids == {"222", "333", "444"}
    assert {citation.pmid for citation in original_run.citations if citation.pmc_deferred} == {"222", "333", "444"}
    assert "222" in discovery_seeds
    assert pmc_calls == [["PMC111"]]
    assert converter_calls == []
    assert 'name="selected_excluded_pmids" value="222"' in client.get(f"/runs/{original_run_id}").text

    selection = client.post("/citation-select", data={
        "run_id": original_run_id, "selected_cluster_ids": original_run.clusters[0].cluster_id,
        "selected_excluded_pmids": "222",
    })
    assert selection.status_code == 200
    assert "2 total, 2 1st/Sr author" in selection.text
    assert pmc_calls == [["PMC111"], ["PMC222"]]
    assert converter_calls == [["222"]]
    assert pubmed_calls == [["111", "222", "333"], ["444"]]

    continuation = re.search(r'name="run_id" value="([0-9a-f]{32})"', selection.text)
    assert continuation is not None
    restored_id = continuation[1]
    main_module.RUNS.pop(restored_id, None)
    export = client.post("/report-correct", data={
        "run_id": restored_id, "selected_cluster_ids": original_run.clusters[0].cluster_id,
        "selected_excluded_pmids": "222", "download": "xlsx",
    })
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("application/vnd.openxmlformats")
    assert pmc_calls == [["PMC111"], ["PMC222"]]


def test_disambiguate_queries_orcid_linked_qvr_paper_first_and_keeps_per_seed_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    from app import main as main_module

    orcid = "0000-0002-1825-0097"
    recent, overlap, older = (_citation("111", year=2025), _citation("222", year=2021), _citation("333", year=2014))
    overlap.doi = "10.1000/qvr-record"
    older.authors[0] = Author(1, "New Name", "Jeffrey", "J", "Yale University", orcid=orcid)
    citations = {citation.pmid: citation for citation in (recent, overlap, older, _citation("444"), _citation("555"))}
    queries: list[tuple[str, str]] = []

    def search_seed(*, seed_pmid: str, author_name: str) -> set[str]:
        queries.append((seed_pmid, author_name))
        if seed_pmid == "111":
            raise RuntimeError("simulated Computed Authors outage")
        return {"444", "555"} if seed_pmid == "333" else {"444"}

    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")
    monkeypatch.setattr(main_module.client, "fetch_citations", lambda pmids, **kwargs: [citations[pmid] for pmid in pmids])
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_query", search_seed)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_orcid", lambda **kwargs: set())
    monkeypatch.setattr(main_module.client, "search_doi_pmids", lambda dois: ({"222"}, []))
    monkeypatch.setattr(main_module.orcid_client, "match_affiliations", lambda *args: {})
    monkeypatch.setattr(
        main_module.orcid_client, "fetch_work_identifiers",
        lambda _: {"pmid": set(), "doi": {"10.1000/qvr-record"}, "pmcid": set()},
    )

    client = TestClient(fastapi_app)
    response = client.post("/disambiguate", data={
        "author_name": "Jeffrey Rice", "author_orcid": orcid, "seed_pmids": "111\n222\n333",
        "start_year": "2020", "end_year": "2026",
    }, follow_redirects=False)
    run_id = _queued_run_id(response)
    assert _wait_for_disambiguation_job(client, run_id)["status"] == "completed"
    assert queries == [("222", "Rice, J"), ("333", "New Name, J"), ("111", "Rice, J")]
    run = main_module._load_run_from_disk(run_id)
    assert run is not None
    results = {citation.pmid: citation for citation in run.citations}
    assert results["444"].computed_author_seed_pmids == ["222", "333"]
    assert results["555"].computed_author_seed_pmids == ["333"]
    assert "333" in run.excluded_pmids
    assert run.warnings == ["Computed Authors search unavailable for seed PMID 111"]
    assert "Seed PMIDs: 222, 333." in client.get(f"/runs/{run_id}").text


@pytest.mark.parametrize("include_manual", [False, True])
def test_disambiguate_tags_seed_and_manual_pmids_separately(
    monkeypatch: pytest.MonkeyPatch, tmp_path, include_manual: bool
) -> None:
    from app import main as main_module

    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")
    def fetch_citations(pmids: list[str], **kwargs) -> list[Citation]:
        citations = [_citation(pmid) for pmid in pmids]
        for citation in citations:
            if citation.pmid == "111":
                citation.authors[0].affiliation = "University of Kansas Medical Center"
        return citations

    monkeypatch.setattr(main_module.client, "fetch_citations", fetch_citations)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_query", lambda **kwargs: {"111", "444"})

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={
            "author_name": "Jeffrey Rice",
            "start_year": "2020",
            "end_year": "2026",
            "all_years": "on",
            "pmids": "222" if include_manual else "",
            "seed_pmids": "111",
            "seed_affiliation": "School of Medicine\nUniversity of Kansas Medical Center\nKansas City, KS",
        },
        files={"pmid_file": ("pmids.txt", "111\n333", "text/plain")} if include_manual else None,
        follow_redirects=False,
    )

    run_id = _queued_run_id(response)
    assert _wait_for_disambiguation_job(client, run_id)["status"] == "completed"
    run = main_module._load_run_from_disk(run_id)
    assert run is not None
    expected_tags = {"111": {"qvr", "litsense"}, "444": {"litsense"}}
    if include_manual:
        expected_tags.update({"222": {"user"}, "333": {"user"}})
    assert {citation.pmid: citation.source_tags for citation in run.citations} == expected_tags
    result = client.get(f"/runs/{run_id}")
    assert ">QVR</span>" in result.text
    assert 'title="Matches the seed affiliation submitted for this query.">QVR</span>' in result.text


@pytest.mark.parametrize(
    ("include_preprints_field", "expect_preprint_excluded"),
    [
        (None, True),
        ("on", False),
    ],
)
def test_disambiguate_include_preprints_toggle_controls_preprint_exclusion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    include_preprints_field: str | None,
    expect_preprint_excluded: bool,
) -> None:
    from app import main as main_module

    captured_run: dict[str, RunState] = {}
    citation_111 = _citation("111")
    original_save_run = main_module._save_run

    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")

    monkeypatch.setattr(main_module.client, "fetch_citations", lambda pmids, **kwargs: [citation_111])
    monkeypatch.setattr(
        main_module.client,
        "fetch_litsense_pmids_by_query",
        lambda *, seed_pmid, author_name, max_pages=10: {"111"},
    )
    def fake_save_run(run_id: str, run: RunState) -> None:
        captured_run.setdefault("state", run)
        original_save_run(run_id, run)

    monkeypatch.setattr(main_module, "_save_run", fake_save_run)

    form_data: dict[str, str] = {
        "author_name": "Jeffrey Rice",
        "author_orcid": "",
        "pmids": "111",
        "start_year": "2020",
        "end_year": "2026",
        "all_years": "on",
    }
    if include_preprints_field is not None:
        form_data["include_preprints"] = include_preprints_field

    client = TestClient(fastapi_app)
    response = client.post("/disambiguate", data=form_data, follow_redirects=False)

    run_id = _queued_run_id(response)
    status_payload = _wait_for_disambiguation_job(client, run_id)
    assert status_payload["status"] == "completed"
    excluded_type_terms = captured_run["state"].excluded_type_terms
    assert ("preprint" in excluded_type_terms) is expect_preprint_excluded


def test_disambiguate_accepts_orcid_with_no_submitted_pmids(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    orcid = "0000-0002-1428-090X"
    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")

    def search_by_orcid(*, target_orcid: str) -> set[str]:
        assert target_orcid == orcid
        return {"111"}

    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_orcid", search_by_orcid)
    monkeypatch.setattr(main_module.client, "fetch_citations", lambda pmids, **kwargs: [_citation(pmid) for pmid in pmids])
    monkeypatch.setattr(main_module.orcid_client, "match_affiliations", lambda *args: {})

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={"author_name": "Jeffrey Rice", "author_orcid": orcid, "start_year": "2020", "end_year": "2026"},
        follow_redirects=False,
    )
    run_id = _queued_run_id(response)
    assert _wait_for_disambiguation_job(client, run_id)["status"] == "completed"
    run = main_module._load_run_from_disk(run_id)
    assert run is not None
    assert [(citation.pmid, citation.source_tags) for citation in run.citations] == [("111", {"litsense"})]


def test_disambiguate_discovers_orcid_and_pubmed_works_without_submitted_pmids(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    from app import main as main_module

    orcid = "0000-0002-1428-090X"
    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(main_module, "USAGE_DB_PATH", tmp_path / "usage.db")
    fetches: list[str] = []
    orcid_lookups: list[str] = []

    def fetch_works(target_orcid: str) -> dict[str, set[str]]:
        orcid_lookups.append(target_orcid)
        return {"pmid": {"111", "888"}, "doi": {"10.1000/article"}, "pmcid": {"PMC333"}}

    def search_author(target, *, target_orcid, aliases, start_year, end_year):
        assert target.surname == "rice" and target_orcid == orcid
        assert not aliases and (start_year, end_year) == (2020, 2026)
        return {"111", "444"}, ["PubMed surname and initials search returned 200 of 400 results"]

    def fetch_citations(pmids: list[str], **kwargs) -> list[Citation]:
        fetches.extend(pmids)
        citations = [_citation(pmid) for pmid in pmids]
        for citation in citations:
            if citation.pmid == "222":
                citation.doi = "10.1000/ARTICLE"
            if citation.pmid == "888":
                citation.authors = [Author(1, "Lee", "Sam", "S", "Example University")]
        return citations

    monkeypatch.setattr(main_module.orcid_client, "fetch_work_identifiers", fetch_works)
    monkeypatch.setattr(main_module.orcid_client, "match_affiliations", lambda *args: {})
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_orcid", lambda **kwargs: set())
    monkeypatch.setattr(main_module.client, "resolve_pmcids", lambda ids: ({"333": "PMC333"}, []))
    monkeypatch.setattr(main_module.client, "search_doi_pmids", lambda ids: ({"222", "999"}, []))
    monkeypatch.setattr(main_module.client, "search_author_pmids", search_author)
    monkeypatch.setattr(main_module.client, "fetch_citations", fetch_citations)

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={"author_name": "Jeffrey Rice", "author_orcid": orcid, "start_year": "2020", "end_year": "2026"},
        follow_redirects=False,
    )
    run_id = _queued_run_id(response)
    assert _wait_for_disambiguation_job(client, run_id)["status"] == "completed"
    run = main_module._load_run_from_disk(run_id)
    assert run is not None
    assert orcid_lookups == [orcid]
    assert fetches == ["111", "222", "333", "444", "888", "999"]
    assert {citation.pmid: citation.source_tags for citation in run.citations} == {
        "111": {"orcid_works", "pubmed_search"},
        "222": {"orcid_works"},
        "333": {"orcid_works"},
        "444": {"pubmed_search"},
        "888": {"orcid_works"},
    }
    assert run.orcid_identifier_matches == {"111": ["pmid"], "222": ["doi"], "333": ["pmcid"], "888": ["pmid"]}
    assert run.warnings == ["PubMed surname and initials search returned 200 of 400 results"]
    result = client.get(f"/runs/{run_id}")
    assert "1 ORCID work(s) with no matching author in the byline" in result.text
    assert "https://pubmed.ncbi.nlm.nih.gov/888/" in result.text


def test_disambiguate_rejects_oversized_pmid_upload_before_upstream_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import main as main_module

    def fail_fetch(*args: object, **kwargs: object) -> object:
        pytest.fail("upstream client should not be called for oversized uploads")

    monkeypatch.setattr(main_module.client, "fetch_citations", fail_fetch)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_query", fail_fetch)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_orcid", fail_fetch)
    monkeypatch.setattr(main_module.orcid_client, "match_citations", fail_fetch)

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={
            "author_name": "Jeffrey Rice",
            "author_orcid": "",
            "pmids": "",
            "start_year": "2020",
            "end_year": "2026",
            "all_years": "on",
        },
        files={
            "pmid_file": (
                "pmids.txt",
                b"1" * (MAX_UPLOAD_BYTES + 1),
                "text/plain",
            )
        },
    )

    assert response.status_code == 413
    assert (
        f"Uploaded PMID file is too large. Maximum allowed size is {MAX_UPLOAD_BYTES} bytes."
        in response.text
    )


def test_disambiguate_rejects_excessive_pmid_count_before_upstream_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import main as main_module

    def fail_fetch(*args: object, **kwargs: object) -> object:
        pytest.fail("upstream client should not be called when PMID count exceeds the limit")

    monkeypatch.setattr(main_module.client, "fetch_citations", fail_fetch)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_query", fail_fetch)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_orcid", fail_fetch)
    monkeypatch.setattr(main_module.orcid_client, "match_citations", fail_fetch)

    pmids = "\n".join(str(index) for index in range(1, MAX_PMID_COUNT + 2))

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={
            "author_name": "Jeffrey Rice",
            "author_orcid": "",
            "pmids": pmids,
            "start_year": "2020",
            "end_year": "2026",
            "all_years": "on",
        },
    )

    assert response.status_code == 400
    assert (
        f"Too many PMIDs submitted ({MAX_PMID_COUNT + 1}). Maximum allowed per run is {MAX_PMID_COUNT}."
        in response.text
    )


def test_disambiguate_returns_503_when_concurrency_limit_is_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import main as main_module

    def fail_fetch(*args: object, **kwargs: object) -> object:
        pytest.fail("upstream client should not be called when the server is busy")

    monkeypatch.setattr(main_module, "_acquire_disambiguation_slot", lambda: False)
    monkeypatch.setattr(main_module.client, "fetch_citations", fail_fetch)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_query", fail_fetch)
    monkeypatch.setattr(main_module.client, "fetch_litsense_pmids_by_orcid", fail_fetch)
    monkeypatch.setattr(main_module.orcid_client, "match_citations", fail_fetch)

    client = TestClient(fastapi_app)
    response = client.post(
        "/disambiguate",
        data={
            "author_name": "Jeffrey Rice",
            "author_orcid": "",
            "pmids": "111",
            "start_year": "2020",
            "end_year": "2026",
            "all_years": "on",
        },
    )

    assert response.status_code == 503
    assert response.headers["Retry-After"] == str(BUSY_RETRY_AFTER_SECONDS)
    assert "Server busy, retry shortly." in response.text


def test_load_run_evicts_stale_in_memory_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    run_id = "a" * 32
    expired_run = _run_state("Jeffrey Rice", 2021, 2026)
    expired_run.created_at = time.time() - 120

    monkeypatch.setattr(main_module, "RUN_TTL_SECONDS", 60)
    monkeypatch.setattr(main_module, "RUNS", {run_id: expired_run})
    monkeypatch.setattr(main_module, "_load_run_from_disk", lambda candidate_run_id: None)
    deleted_run_ids: list[str] = []
    monkeypatch.setattr(main_module, "_delete_run_file", lambda candidate_run_id: deleted_run_ids.append(candidate_run_id))

    with pytest.raises(HTTPException) as excinfo:
        main_module._load_run(run_id)

    assert excinfo.value.status_code == 404
    assert main_module.RUNS == {}
    assert deleted_run_ids == [run_id]


def test_load_run_from_disk_rejects_and_deletes_expired_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from app import main as main_module

    run_id = "b" * 32
    expired_run = _run_state("Jeffrey Rice", 2021, 2026)
    expired_run.created_at = time.time() - 120

    monkeypatch.setattr(main_module, "RUN_TTL_SECONDS", 60)
    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path)

    main_module._save_run_to_disk(run_id, expired_run)
    run_file = main_module._run_file(run_id)
    assert run_file.exists()

    loaded = main_module._load_run_from_disk(run_id)

    assert loaded is None
    assert not run_file.exists()


def test_save_run_to_disk_sets_restrictive_permissions(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from app import main as main_module

    run_id = "c" * 32
    run = _run_state("Jeffrey Rice", 2021, 2026)

    monkeypatch.setattr(main_module, "RUNS_DIR", tmp_path)

    _save_run_to_disk(run_id, run)

    run_dir_mode = os.stat(tmp_path).st_mode & 0o777
    run_file_mode = os.stat(main_module._run_file(run_id)).st_mode & 0o777

    assert run_dir_mode == 0o700
    assert run_file_mode == 0o600


def test_final_report_prioritizes_user_and_litsense_only_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    run = _run_state("Jeffrey Rice", 2021, 2026)
    run.target_orcid = "0000-0002-1428-090X"
    for pmid, year, tags in [
        ("101", 2025, {"qvr", "user"}),
        ("102", 2024, {"user"}),
        ("103", 2023, {"litsense"}),
        ("104", 2022, {"user", "litsense"}),
        ("105", 2026, {"litsense"}),
        ("106", 2026, {"user"}),
    ]:
        citation = _citation(pmid, year=year)
        citation.source_tags = tags
        run.citations.append(citation)
        run.matches.append(
            AuthorMatch(
                pmid=pmid,
                position=1,
                method="orcid" if pmid == "106" else "given",
                author=citation.authors[0],
                cluster_id="cluster-a",
            )
        )
    run.orcid_identifier_matches = {"105": ["PMID"]}
    monkeypatch.setattr(main_module, "_load_run", lambda run_id: run)

    response = TestClient(fastapi_app).post(
        "/analyze", data={"run_id": "a" * 32, "selected_cluster_ids": "cluster-a"}
    )

    assert response.status_code == 200
    pmid_links = re.findall(r'href="https://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/"', response.text)
    assert pmid_links == ["102", "103", "104", "105", "106", "101"]


@pytest.mark.parametrize(
    ("author_count", "position", "co_first", "role"),
    [
        (25, 8, False, ""),
        (26, 8, False, "Middle author"),
        (26, 1, False, "First author"),
        (26, 26, False, "Senior author"),
        (26, 8, True, "First author"),
    ],
)
def test_final_report_summarizes_long_bylines(
    monkeypatch: pytest.MonkeyPatch, author_count: int, position: int, co_first: bool, role: str
) -> None:
    from app import main as main_module

    run = _run_state("Andras Perl", 2021, 2026)
    citation = _citation("33634751")
    citation.authors = [Author(i, f"Contributor{i}", "Jane", "J", "Example University")
                        for i in range(1, author_count + 1)]
    author = Author(position, "Perl", "Andras", "A", "Upstate Medical University")
    citation.authors[position - 1] = author
    if co_first:
        citation.co_first_positions.add(position)
    run.citations = [citation]
    run.matches = [AuthorMatch(citation.pmid, position, "given", author, "cluster-a")]
    monkeypatch.setattr(main_module, "_load_run", lambda run_id: run)

    response = TestClient(fastapi_app).post(
        "/analyze", data={"run_id": "a" * 32, "selected_cluster_ids": "cluster-a"}
    )

    assert response.status_code == 200
    if role:
        assert f"<strong>Perl A</strong><br>{role} among {author_count} authors" in response.text
        assert '<details class="author-byline">' in response.text
    else:
        assert '<details class="author-byline">' not in response.text
    assert "Contributor2 J" in response.text


@pytest.mark.parametrize("include_published_version", [True, False])
def test_final_report_links_superseded_preprints_to_published_versions(
    monkeypatch: pytest.MonkeyPatch, include_published_version: bool
) -> None:
    from app import main as main_module

    run = _run_state("Jeffrey Rice", 2021, 2026)
    preprint = _citation("111", year=2023)
    preprint.publication_types = ["Preprint"]
    preprint.update_in_pmids = {"222"}
    published = _citation("222", year=2024)
    unrelated = _citation("333", year=2025)
    run.citations = [preprint, published, unrelated] if include_published_version else [preprint, unrelated]
    run.matches = [
        AuthorMatch(citation.pmid, 1, "given", citation.authors[0], "cluster-a")
        for citation in run.citations
    ]
    monkeypatch.setattr(main_module, "_load_run", lambda run_id: run)

    response = TestClient(fastapi_app).post(
        "/analyze", data={"run_id": "a" * 32, "selected_cluster_ids": "cluster-a"}
    )

    assert response.status_code == 200
    row_order = re.findall(r'id="report-pmid-(\d+)"', response.text)
    if include_published_version:
        assert row_order == ["333", "222", "111"]
        assert 'id="report-pmid-111" class="excluded nested-preprint"' in response.text
        assert '<a href="#report-pmid-222">PMID 222</a>' in response.text
        corrected = TestClient(fastapi_app).post(
            "/report-correct",
            data={
                "run_id": "a" * 32,
                "selected_cluster_ids": "cluster-a",
                "correction_entries": ["333::exclude", "222::first_senior_author", "111::exclude"],
            },
        )
        assert corrected.status_code == 200
        assert 'id="report-pmid-333" class="excluded"' in corrected.text
        assert 'data-applied-status="excluded" aria-live="polite">excluded</td>' in corrected.text
        assert 'id="report-pmid-111" class="excluded nested-preprint"' in corrected.text
    else:
        assert row_order == ["111", "333"]
        assert '<a href="https://pubmed.ncbi.nlm.nih.gov/222/">PMID 222</a>' in response.text


def test_analyze_rejects_invalid_run_id() -> None:
    client = TestClient(fastapi_app)
    response = client.post(
        "/analyze",
        data={
            "run_id": "not-a-valid-run-id",
            "selected_cluster_ids": [],
            "selected_pmids": [],
            "selected_excluded_pmids": [],
            "pmid_filter_enabled": "0",
        },
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Run not found or expired"}


def _run_state(author_name: str, start_year: int | None, end_year: int | None) -> RunState:
    return RunState(
        author_name=author_name,
        target_orcid="",
        start_year=start_year,
        end_year=end_year,
        excluded_type_terms=[],
        citations=[],
        clusters=[],
        matches=[],
        excluded_pmids=set(),
        excluded_reasons={},
        orcid_identifier_matches={},
        orcid_affiliation_matches={},
        orcid_sync_error=None,
    )


def test_review_collapses_optional_roles_and_requires_explicit_byline_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    from io import BytesIO
    from openpyxl import load_workbook

    from app import main as main_module

    run = _run_state("Jeffrey Rice", 2020, 2026)
    namesake = _citation("101", year=2025)
    namesake.source_tags = {"qvr"}
    namesake.authors[1].fore_name = "Jeffrey"
    namesake.authors.append(Author(3, "Doe", "Jane", "J", "Inst C"))
    role_only = _citation("202", year=2022)
    role_only.source_for_roles = "pubmed"
    role_only.authors = [
        Author(1, "Lee", "Alex", "A", "Inst A"),
        namesake.authors[1],
        Author(3, "Doe", "Jane", "J", "Inst C"),
    ]
    run.citations = [namesake, role_only]
    run.matches = [
        AuthorMatch("101", 1, "given", namesake.authors[0], "selected"),
        AuthorMatch("101", 2, "given", namesake.authors[1], "other"),
        AuthorMatch("202", 2, "given", role_only.authors[1], "selected"),
    ]
    monkeypatch.setattr(main_module, "_load_run", lambda run_id: run)
    client = TestClient(fastapi_app)
    form = {"run_id": "a" * 32, "selected_cluster_ids": "selected"}

    review = client.post("/citation-select", data=form)
    assert review.status_code == 200
    priority, optional = review.text.split('<details class="optional-role-checks">', 1)
    assert "Priority checks (1)" in priority
    assert re.search(r'value="101::exclude"\s+selected', priority)
    assert "Optional role checks (1)" in optional
    assert re.search(r'value="202::role_unresolved"\s+selected', optional)
    assert 'value="101::2"' in review.text
    assert 'name="accepted_row_indices"' not in review.text

    unresolved = client.post("/finalize", data={**form, "review_entries": "101::byline"})
    assert unresolved.status_code == 200
    assert re.search(r'id="summary-line">[^<]*1 total, 0 1st/Sr author\.</p>', unresolved.text)
    assert re.search(
        r'<th scope="row">Original articles</th>\s*<td>1</td>\s*<td>0</td>\s*<td>0</td>\s*<td>1</td>',
        unresolved.text,
    )

    optional_role_verified = client.post("/finalize", data={**form, "review_entries": "202::first_senior_author"})
    assert optional_role_verified.status_code == 200
    assert "1 total, 1 1st/Sr author" in optional_role_verified.text

    resolved = client.post(
        "/finalize", data={**form, "review_entries": "101::byline", "author_position_entries": "101::2"},
    )
    assert resolved.status_code == 200
    assert "2 total, 0 1st/Sr author." in resolved.text
    assert 'name="author_position_entries" value="101::2"' in resolved.text

    corrected = client.post(
        "/report-correct", data={**form, "accepted_uncertain_pmids": "101", "author_position_entries": "101::2"},
    )
    assert corrected.status_code == 200
    assert "2 total, 0 1st/Sr author." in corrected.text

    exported = client.post(
        "/report-correct",
        data={**form, "accepted_uncertain_pmids": "101", "author_position_entries": "101::2", "download": "xlsx"},
    )
    assert exported.status_code == 200
    sheet = load_workbook(BytesIO(exported.content))["Publications"]
    categories = {row[0]: row[-1] for row in sheet.iter_rows(min_row=2, values_only=True)}
    assert categories["PMID 101"] == "coauthor"
    assert categories["PMID 202"] == "role unresolved"

    role_verified = client.post(
        "/report-correct", data={
            **form, "accepted_uncertain_pmids": "101", "author_position_entries": "101::2",
            "correction_entries": "202::first_senior_author",
        },
    )
    assert "2 total, 1 1st/Sr author" in role_verified.text
    assert 'value="202::first_senior_author" selected' in role_verified.text
    assert re.search(
        r'<th scope="row">Original articles</th>\s*<td>2</td>\s*<td>1</td>\s*<td>1</td>\s*<td>0</td>',
        role_verified.text,
    )

    for route, field in (("/finalize", "review_entries"), ("/report-correct", "correction_entries")):
        excluded = client.post(route, data={**form, field: "202::exclude"})
        assert excluded.status_code == 200
        assert "0 total, 0 1st/Sr author" in excluded.text


def test_review_dropdown_controls_which_pubmed_search_matches_count(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    run = _run_state("Jeffrey Rice", 2020, 2026)
    article = _citation("38422172")
    review = _citation("40987283", year=2025)
    review.publication_types = ["Review"]
    run.citations = [article, review]
    for citation in run.citations:
        citation.source_tags = {"pubmed_search"}
        citation.authors = [
            Author(1, "Lee", "Alex", "A", "Inst B"),
            Author(2, "Rice", "Jeffrey", "J", "Inst A"),
            Author(3, "Doe", "Jane", "J", "Inst C"),
        ]
        run.matches.append(AuthorMatch(citation.pmid, 2, "given", citation.authors[1], "selected"))

    monkeypatch.setattr(main_module, "_load_run", lambda run_id: run)
    client = TestClient(fastapi_app)
    form = {"run_id": "a" * 32, "selected_cluster_ids": "selected"}
    page = client.post("/analyze", data=form)
    assert page.status_code == 200
    assert "Priority checks (2)" in page.text
    assert '<select name="review_entries"' in page.text
    assert 'name="accepted_row_indices"' not in page.text
    for citation in run.citations:
        assert re.search(rf'value="{citation.pmid}::exclude"\s+selected', page.text)

    roles = ["38422172::coauthor", "40987283::coauthor_review"]
    for fields in (
        {"review_entries": ["38422172::exclude", "40987283::exclude"]},
        {"correction_entries": roles},  # An older form with its checkboxes unchecked.
    ):
        excluded = client.post("/finalize", data={**form, **fields})
        assert excluded.status_code == 200
        assert 'id="report-pmid-38422172" class="excluded"' in excluded.text
        assert 'id="report-pmid-40987283" class="excluded"' in excluded.text

    included = client.post("/finalize", data={**form, "review_entries": roles})
    assert included.status_code == 200
    for publication_type in ("Original articles", "Reviews"):
        assert re.search(
            rf'<th scope="row">{publication_type}</th>\s*<td>1</td>\s*<td>0</td>\s*<td>1</td>\s*<td>0</td>',
            included.text,
        )


def test_fifth_of_sixteen_in_pubmed_only_bylines_skips_role_review(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    run = _run_state("Jeffrey Rice", 2020, 2026)
    citation = _citation("101", year=2025)
    citation.source_tags = {"qvr"}
    citation.source_for_roles = "pubmed"
    citation.authors = [Author(position, "Lee", "Alex", "A", "") for position in range(1, 17)]
    investigator = Author(5, "Rice", "Jeffrey", "J", "")
    citation.authors[4] = investigator
    run.citations = [citation]
    run.matches = [AuthorMatch("101", 5, "given", investigator, "selected")]
    monkeypatch.setattr(main_module, "_load_run", lambda _: run)

    result = TestClient(fastapi_app).post(
        "/citation-select", data={"run_id": "a" * 32, "selected_cluster_ids": "selected"},
    )

    assert result.status_code == 200
    assert 'id="summary-line"' in result.text
    assert "1 total, 0 1st/Sr author." in result.text
    assert re.search(
        r'<th scope="row">Original articles</th>\s*<td>1</td>\s*<td>0</td>\s*<td>1</td>\s*<td>0</td>',
        result.text,
    )


def test_ambiguous_shared_roles_and_conflicting_bylines_are_priority_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import main as main_module

    run = _run_state("Jeffrey Rice", 2020, 2026)
    for pmid in ("101", "102", "103"):
        citation = _citation(pmid, year=2025)
        citation.source_tags = {"qvr"}
        citation.source_for_roles = "pubmed"
        investigator = Author(2, "Rice", "Jeffrey", "J", "Example University")
        citation.authors = [Author(1, "Lee", "Alex", "A", ""), investigator, Author(3, "Chen", "Kim", "K", "")]
        run.citations.append(citation)
        run.matches.append(AuthorMatch(pmid, 2, "given", investigator, "selected"))
    run.citations[0].role_review_positions = {2}
    run.citations[1].byline_conflict = True
    monkeypatch.setattr(main_module, "_load_run", lambda _: run)

    result = TestClient(fastapi_app).post(
        "/citation-select", data={"run_id": "a" * 32, "selected_cluster_ids": "selected"},
    )

    assert result.status_code == 200
    priority, optional = result.text.split('<details class="optional-role-checks">', 1)
    assert "Priority checks (2)" in priority
    assert "Optional role checks (1)" in optional
    for pmid, section in (("101", priority), ("102", priority), ("103", optional)):
        assert re.search(rf'value="{pmid}::role_unresolved"\s+selected', section)


def test_xlsx_download_filename_uses_surname_plus_initials_for_full_name() -> None:
    run = _run_state("Jeffrey S Rice", 2021, 2026)
    assert _xlsx_download_filename(run) == "ricejs_publications_2021_2026.xlsx"


def test_xlsx_download_filename_uses_surname_plus_initials_for_pubmed_style_name() -> None:
    run = _run_state("Rice JS", 2021, 2026)
    assert _xlsx_download_filename(run) == "ricejs_publications_2021_2026.xlsx"


def test_xlsx_download_filename_all_years_suffix_when_year_filter_disabled() -> None:
    run = _run_state("Rice JS", None, None)
    assert _xlsx_download_filename(run) == "ricejs_publications_all_years.xlsx"


def test_xlsx_download_filename_falls_back_when_name_cannot_be_parsed() -> None:
    run = _run_state("Cher", 2021, 2026)
    assert _xlsx_download_filename(run) == "cher_publications_2021_2026.xlsx"
