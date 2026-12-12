from app.models import Author, Citation, RoleEvidence
from app.ncbi import (
    NcbiClient,
    _extract_pmc_affiliation_maps,
    _extract_pmc_note_text_by_id,
    _extract_contrib_affiliation,
    _reconcile_bylines,
)
from xml.etree import ElementTree as ET

import pytest


def _author(position: int, last: str, fore: str, initials: str, affiliation: str) -> Author:
    return Author(position=position, last_name=last, fore_name=fore, initials=initials, affiliation=affiliation)




def test_extract_pmc_enrichment_parses_author_orcid() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Rice</surname><given-names>Jeffrey</given-names></name>
              <contrib-id contrib-id-type="orcid">https://orcid.org/0000-0002-1825-0097</contrib-id>
              <xref ref-type="aff" rid="a1" />
            </contrib>
          </contrib-group>
          <aff id="a1">Department of Immunology, Institute A</aff>
        </article-meta>
      </front>
    </article>
    """
    client = NcbiClient()
    authors, _ = client._extract_pmc_enrichment(xml)

    assert len(authors) == 1
    assert authors[0].orcid == "0000-0002-1825-0097"

def test_extract_pmc_enrichment_includes_roles_and_affiliations() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Rice</surname><given-names>Jeffrey</given-names></name>
              <xref ref-type="aff" rid="a1" />
              <xref ref-type="fn" rid="fn1" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>Smith</surname><given-names>Amy</given-names></name>
              <xref ref-type="aff" rid="a2" />
              <xref ref-type="fn" rid="fn2" />
            </contrib>
          </contrib-group>
          <aff id="a1">Department of Immunology, Institute A</aff>
          <aff id="a2">Department of Pathology, Institute B</aff>
          <author-notes>
            <fn id="fn1">These authors contributed equally to this work.</fn>
            <fn id="fn2">These authors are co-senior authors.</fn>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    citation = _parse_pmc_roles(xml)
    authors = citation.authors

    assert citation.co_first_positions == set()
    assert citation.co_senior_positions == {2}
    assert citation.role_review_positions == {1}
    assert authors[0].affiliation.startswith("Department of Immunology")
    assert authors[0].affiliation_blocks == ["Department of Immunology, Institute A"]
    assert authors[1].affiliation.startswith("Department of Pathology")
    assert authors[1].affiliation_blocks == ["Department of Pathology, Institute B"]
    assert len(authors) == 2
    assert authors[0].last_name == "Rice"
    assert authors[0].fore_name == "Jeffrey"


def test_extract_pmc_enrichment_detects_co_senior_from_corresp_note() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Sokhi</surname><given-names>UK</given-names></name>
              <xref ref-type="fn" rid="eq1" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>Donlin</surname><given-names>Laura</given-names></name>
              <xref ref-type="corresp" rid="corr1" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>Ivashkiv</surname><given-names>Lionel</given-names></name>
              <xref ref-type="corresp" rid="corr1" />
            </contrib>
          </contrib-group>
          <author-notes>
            <fn id="eq1">These authors contributed equally.</fn>
            <corresp id="corr1">These authors share senior authorship.</corresp>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    citation = _parse_pmc_roles(xml)

    assert citation.co_first_positions == set()
    assert citation.co_senior_positions == {2, 3}
    assert citation.role_review_positions == {1}
    assert any(item.kind == "corresponding" and item.positions == (2, 3) for item in citation.role_evidence)


def test_extract_pmc_enrichment_interprets_equal_prefix_as_co_first() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>A</surname><given-names>A1</given-names></name>
              <xref ref-type="fn" rid="eq1" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>B</surname><given-names>B1</given-names></name>
              <xref ref-type="fn" rid="eq1" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>C</surname><given-names>C1</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <name><surname>D</surname><given-names>D1</given-names></name>
            </contrib>
          </contrib-group>
          <author-notes>
            <fn id="eq1">These authors contributed equally.</fn>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    citation = _parse_pmc_roles(xml)

    assert citation.co_first_positions == {1, 2}
    assert citation.co_senior_positions == set()


def test_extract_pmc_enrichment_interprets_equal_suffix_as_co_senior() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>A</surname><given-names>A1</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <name><surname>B</surname><given-names>B1</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <name><surname>C</surname><given-names>C1</given-names></name>
              <xref ref-type="fn" rid="eq1" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>D</surname><given-names>D1</given-names></name>
              <xref ref-type="fn" rid="eq1" />
            </contrib>
          </contrib-group>
          <author-notes>
            <fn id="eq1">These authors contributed equally.</fn>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    citation = _parse_pmc_roles(xml)

    assert citation.co_first_positions == set()
    assert citation.co_senior_positions == {3, 4}


def test_extract_pmc_enrichment_detects_equal_contributions_phrase() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>A</surname><given-names>A1</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <name><surname>B</surname><given-names>B1</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <name><surname>C</surname><given-names>C1</given-names></name>
              <xref ref-type="fn" rid="eq2" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>D</surname><given-names>D1</given-names></name>
              <xref ref-type="fn" rid="eq2" />
            </contrib>
          </contrib-group>
          <author-notes>
            <fn id="eq2">The authors made equal contributions.</fn>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    citation = _parse_pmc_roles(xml)

    assert citation.co_first_positions == set()
    assert citation.co_senior_positions == {3, 4}


def test_extract_pmc_enrichment_uses_note_rid_even_with_nonstandard_ref_type() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>A</surname><given-names>A1</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <name><surname>B</surname><given-names>B1</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <name><surname>C</surname><given-names>C1</given-names></name>
              <xref ref-type="author-notes" rid="eq3" />
            </contrib>
            <contrib contrib-type="author">
              <name><surname>D</surname><given-names>D1</given-names></name>
              <xref ref-type="author-notes" rid="eq3" />
            </contrib>
          </contrib-group>
          <author-notes>
            <fn id="eq3">These authors contributed equally.</fn>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    citation = _parse_pmc_roles(xml)

    assert citation.co_first_positions == set()
    assert citation.co_senior_positions == {3, 4}


def _citation(*authors: Author) -> Citation:
    return Citation("1", "PMC1", "Title", "Journal", 2024, "2024", list(authors), "pubmed")


def _parse_pmc_roles(xml: str) -> Citation:
    authors, evidence = NcbiClient()._extract_pmc_enrichment(xml)
    citation = _citation()
    _reconcile_bylines(citation, authors, evidence)
    return citation


@pytest.mark.parametrize(
    ("flagged", "first", "senior", "review"),
    [
        ({1, 2}, {1, 2}, set(), set()),
        ({3, 4}, set(), {3, 4}, set()),
        ({2, 3}, set(), set(), {2, 3}),
        ({1, 4}, set(), set(), {1, 4}),
        ({1, 2, 3, 4}, set(), set(), {1, 2, 3, 4}),
    ],
)
def test_structured_pmc_equal_contribution_flags(flagged, first, senior, review) -> None:
    contribs = []
    for position in range(1, 5):
        flag = ' equal-contrib="yes"' if position in flagged else ""
        contribs.append(
            f'<contrib contrib-type="author"{flag}><name><surname>Name{position}</surname></name></contrib>'
        )
    citation = _parse_pmc_roles(
        "<article><front><article-meta><contrib-group>" + "".join(contribs)
        + "</contrib-group></article-meta></front></article>"
    )

    assert citation.inferred_co_first_positions == first
    assert citation.inferred_co_senior_positions == senior
    assert citation.role_review_positions == review
    assert citation.role_evidence == [
        RoleEvidence("equal-flag", "pmc", tuple(sorted(flagged)), 'equal-contrib="yes"')
    ]


def test_explicit_roles_take_precedence_and_other_contributions_do_not_imply_seniority() -> None:
    citation = _parse_pmc_roles("""
        <article><front><article-meta><contrib-group>
          <contrib contrib-type="author"><name><surname>A</surname></name></contrib>
          <contrib contrib-type="author" equal-contrib="yes" corresp="yes">
            <name><surname>B</surname></name><xref ref-type="fn" rid="first"/>
            <role vocab-term-identifier="https://credit.niso.org/contributor-roles/supervision/">Supervision</role>
          </contrib>
          <contrib contrib-type="author" equal-contrib="yes">
            <name><surname>C</surname></name><xref ref-type="fn" rid="first"/>
          </contrib>
          <contrib contrib-type="author" corresp="yes">
            <name><surname>D</surname></name><role content-type="credit">Supervision</role>
          </contrib>
          <contrib contrib-type="author"><name><surname>E</surname></name></contrib>
        </contrib-group><author-notes>
          <fn id="first">These authors share first authorship.</fn>
        </author-notes></article-meta></front></article>
    """)

    assert citation.co_first_positions == {2, 3}
    assert citation.inferred_co_first_positions == set()
    assert citation.role_review_positions == set()
    assert citation.co_senior_positions == set()
    assert {p for item in citation.role_evidence if item.kind == "corresponding" for p in item.positions} == {2, 4}
    assert {p for item in citation.role_evidence if item.kind == "supervision" for p in item.positions} == {2, 4}


def test_overlapping_equal_contribution_groups_go_to_review() -> None:
    authors = [
        _author(position, surname, "Jane", "J", "")
        for position, surname in enumerate(("Lee", "Reed", "Lopez", "King"), start=1)
    ]
    citation = _citation(*authors)
    citation.role_evidence = [RoleEvidence("equal-flag", "pubmed", (1, 2), 'EqualContrib="Y"')]
    _reconcile_bylines(
        citation, authors,
        [RoleEvidence("equal-note", "pmc", (2, 3), "These authors made equal contributions.")],
    )

    assert citation.co_first_positions == set()
    assert citation.co_senior_positions == set()
    assert citation.role_review_positions == {1, 2, 3}


def test_equal_contribution_to_a_specific_activity_does_not_imply_a_byline_role() -> None:
    citation = _parse_pmc_roles("""
        <article><front><article-meta><contrib-group>
          <contrib contrib-type="author" equal-contrib="yes">
            <name><surname>A</surname></name><xref ref-type="fn" rid="data"/>
          </contrib>
          <contrib contrib-type="author" equal-contrib="yes">
            <name><surname>B</surname></name><xref ref-type="fn" rid="data"/>
          </contrib>
          <contrib contrib-type="author"><name><surname>C</surname></name></contrib>
        </contrib-group><author-notes>
          <fn id="data">These authors contributed equally to data collection.</fn>
        </author-notes></article-meta></front></article>
    """)

    assert citation.co_first_positions == set()
    assert citation.role_review_positions == {1, 2}
    assert any(item.kind == "equal-unclear" for item in citation.role_evidence)


def test_reconcile_bylines_preserves_pubmed_orcid_and_remaps_pmc_roles() -> None:
    pubmed_author = _author(3, "O'Connor", "Kevin C", "KC", "Georgetown University")
    pubmed_author.orcid = "0000-0002-1825-0097"
    citation = _citation(
        _author(1, "Rice", "Jeffrey", "J", ""),
        pubmed_author,
    )
    pmc_authors = [
        _author(1, "Rice", "Jeffrey", "J", "PMC Institute"),
        _author(2, "O'Connor", "Kevin C.", "KC", ""),
    ]

    _reconcile_bylines(citation, pmc_authors, [RoleEvidence("co-senior", "pmc", (1, 2), "Co-senior authors")])

    assert citation.source_for_roles == "pmc"
    assert not citation.byline_conflict
    assert citation.co_senior_positions == {1, 3}
    assert citation.authors[0].affiliation == "PMC Institute"
    assert citation.authors[1].orcid == pubmed_author.orcid
    assert citation.authors[1].affiliation_blocks == ["Georgetown University"]


def test_reconcile_bylines_preserves_better_pubmed_name_fields() -> None:
    citation = _citation(_author(1, "Wu", "Hsin-Jung Joyce", "HJ", ""))
    pmc_authors = [_author(1, "Joyce Wu", "Hsin-Jung", "HJ", "Institute A")]

    _reconcile_bylines(citation, pmc_authors, [])

    assert citation.source_for_roles == "pmc"
    assert citation.authors[0].last_name == "Wu"
    assert citation.authors[0].fore_name == "Hsin-Jung Joyce"
    assert citation.authors[0].affiliation == "Institute A"


def test_reconcile_bylines_keeps_pubmed_order_when_pmc_is_reordered_or_incomplete() -> None:
    jane = _author(1, "Doe", "Jane", "J", "")
    jane.orcid = "0000-0002-1825-0097"
    pmc_jane = _author(2, "Doe", "Jenny", "J", "Jane Institute")
    pmc_jane.orcid = jane.orcid
    john = _author(2, "Doe", "John", "J", "")
    ada = _author(3, "Reed", "Ada", "A", "")
    citation = _citation(jane, john, ada)
    pmc_authors = [_author(1, "Doe", "John", "J", "John Institute"), pmc_jane]

    _reconcile_bylines(citation, pmc_authors, [RoleEvidence("co-first", "pmc", (1, 2), "Co-first authors")])

    assert citation.byline_conflict
    assert citation.source_for_roles == "pubmed"
    assert citation.co_first_positions == set()
    assert [author.fore_name for author in citation.authors] == ["Jane", "John", "Ada"]
    assert [author.affiliation for author in citation.authors] == ["Jane Institute", "John Institute", ""]


def test_reconcile_bylines_does_not_copy_metadata_for_conflicting_or_ambiguous_names() -> None:
    jane = _author(1, "Doe", "Jane", "J", "")
    jane.orcid = "0000-0002-1825-0097"
    citation = _citation(jane, _author(2, "Doe", "John", "J", ""))
    pmc_jane = _author(1, "Doe", "Jane", "J", "Wrong Institute")
    pmc_jane.orcid = "0000-0001-9998-916X"
    pmc_authors = [pmc_jane, _author(2, "Doe", "J", "J", "Ambiguous Institute")]

    _reconcile_bylines(citation, pmc_authors, [RoleEvidence("co-senior", "pmc", (2,), "Co-senior author")])

    assert citation.byline_conflict
    assert citation.source_for_roles == "pubmed"
    assert citation.co_senior_positions == set()
    assert citation.authors[0].orcid == jane.orcid
    assert [author.affiliation for author in citation.authors] == ["", ""]


def test_extract_contrib_affiliation_handles_multi_rid_and_labels() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Rice</surname><given-names>Jeffrey</given-names></name>
              <xref ref-type="aff" rid="a1 a2">1,2</xref>
            </contrib>
          </contrib-group>
          <aff id="a1"><label>1</label>Department of Immunology, Institute A</aff>
          <aff id="a2"><label>2</label>Department of Medicine, Institute B</aff>
        </article-meta>
      </front>
    </article>
    """
    root = ET.fromstring(xml)
    contrib = root.find(".//contrib")
    assert contrib is not None
    aff_by_id, aff_by_label = _extract_pmc_affiliation_maps(root)
    note_by_id = _extract_pmc_note_text_by_id(root)

    affiliation = _extract_contrib_affiliation(
        contrib,
        aff_by_id=aff_by_id,
        aff_by_label=aff_by_label,
        note_by_id=note_by_id,
    )

    assert "Department of Immunology" in affiliation
    assert "Department of Medicine" in affiliation


def test_extract_contrib_affiliation_prefers_rid_over_label_text() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Rice</surname><given-names>Jeffrey</given-names></name>
              <xref ref-type="aff" rid="a1">1,2</xref>
            </contrib>
          </contrib-group>
          <aff id="a1"><label>1</label>Department of Medicine, Columbia University, New York, USA.</aff>
          <aff id="a2"><label>2</label>Department of Microbiology, Albert Einstein College of Medicine, Bronx, NY, USA.</aff>
        </article-meta>
      </front>
    </article>
    """
    root = ET.fromstring(xml)
    contrib = root.find(".//contrib")
    assert contrib is not None
    aff_by_id, aff_by_label = _extract_pmc_affiliation_maps(root)
    note_by_id = _extract_pmc_note_text_by_id(root)

    affiliation = _extract_contrib_affiliation(
        contrib,
        aff_by_id=aff_by_id,
        aff_by_label=aff_by_label,
        note_by_id=note_by_id,
    )

    assert "Columbia University" in affiliation
    assert "Albert Einstein" not in affiliation


def test_extract_contrib_affiliation_uses_fn_note_when_affiliation_like() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Rice</surname><given-names>Jeffrey</given-names></name>
              <xref ref-type="fn" rid="fn_aff" />
            </contrib>
          </contrib-group>
          <author-notes>
            <fn id="fn_aff">Division of Allergy and Immunology, NIH, Bethesda, MD, USA.</fn>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    root = ET.fromstring(xml)
    contrib = root.find(".//contrib")
    assert contrib is not None
    aff_by_id, aff_by_label = _extract_pmc_affiliation_maps(root)
    note_by_id = _extract_pmc_note_text_by_id(root)

    affiliation = _extract_contrib_affiliation(
        contrib,
        aff_by_id=aff_by_id,
        aff_by_label=aff_by_label,
        note_by_id=note_by_id,
    )

    assert "NIH" in affiliation


def test_extract_contrib_affiliation_prefers_direct_aff_over_note_fallback() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Rice</surname><given-names>Jeffrey</given-names></name>
              <xref ref-type="aff" rid="a1" />
              <xref ref-type="fn" rid="fn_aff" />
            </contrib>
          </contrib-group>
          <aff id="a1">Department of Medicine, Columbia University, New York, USA.</aff>
          <author-notes>
            <fn id="fn_aff">Department of Microbiology, Albert Einstein College of Medicine, Bronx, NY, USA.</fn>
          </author-notes>
        </article-meta>
      </front>
    </article>
    """
    root = ET.fromstring(xml)
    contrib = root.find(".//contrib")
    assert contrib is not None
    aff_by_id, aff_by_label = _extract_pmc_affiliation_maps(root)
    note_by_id = _extract_pmc_note_text_by_id(root)

    affiliation = _extract_contrib_affiliation(
        contrib,
        aff_by_id=aff_by_id,
        aff_by_label=aff_by_label,
        note_by_id=note_by_id,
    )

    assert "Columbia University" in affiliation
    assert "Albert Einstein" not in affiliation


def test_extract_pmc_affiliation_maps_prefers_article_meta_aff_when_ids_repeat() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <aff id="a1">Department of Medicine, Columbia University, New York, USA.</aff>
        </article-meta>
      </front>
      <body>
        <sec>
          <aff id="a1">Department of Microbiology, Albert Einstein College of Medicine, Bronx, NY, USA.</aff>
        </sec>
      </body>
    </article>
    """
    root = ET.fromstring(xml)
    article_meta = root.find(".//front/article-meta")
    assert article_meta is not None

    aff_by_id, _ = _extract_pmc_affiliation_maps(article_meta)

    assert aff_by_id["a1"].startswith("Department of Medicine, Columbia University")
