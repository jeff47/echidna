# Project history

## Unreleased

- Deferred PMC enrichment for date- and type-excluded papers until a reviewer restores them.
- Reused PMCIDs from PubMed XML and pooled HTTP connections to NCBI and ORCID.
- Shared the NCBI request throttle across app workers on the same host.
- Added a separate publication breakdown table and kept unresolved roles out of the copyable summary line.
- Limited role review for PubMed-only bylines without documented shared roles to second and next-to-last authors.
- Put identity and conflicting authorship evidence in the main review queue and collapsed routine role checks into an optional section.
- Query PubMed Computed Authors from up to three verified seed papers, starting with QVR and ORCID overlap when possible. Track the seed PMIDs that returned each candidate.
- Count confirmed publications while author roles are unresolved and show pending roles in the review page, report, and Excel export.
- Read structured equal-contribution evidence from PubMed and PMC, expose sources and inference in the report, and send ambiguous groups to review. Show corresponding authorship and CRediT Supervision separately.
- Tightened author matching and added evidence-ordered review with explicit byline choices for same-paper namesakes. PubMed article affiliations are kept as context.
- Added publication discovery from public ORCID work identifiers and date-bounded PubMed author searches. The author confirmation page identifies ORCID works with unmatched bylines.
- Fixed full-name parsing for short surnames such as Lu and Ng.
- Reconciled PubMed and PMC bylines by author, preserved matching metadata, and flagged conflicting bylines for role review. First and last positions use named individuals when the byline includes a group.
- Enabled **Include preprints** by default on the start page.
- Added a **Clear** button to reset the query inputs and publication filters on the start page.
- Added [PI seed JSON import](README.md#pi-seed-json-format) to prefill editable author name, ORCID, and affiliation fields and load curated PMIDs separately from manual input.
- Highlighted Step 1 institutions that match the normalized seed affiliation.
- Added the **QVR** badge for seed PMIDs and preserved provenance in diagnostic replays. Additional pasted or uploaded PMIDs use the **user** badge.
- Used the PubMed byline to count first, last, and sole authors without a missing co-first or co-senior warning. Sole authors count as both first and senior.
- Treated QVR and ORCID author or publication matches as definitive when the available metadata supports a consistent first and senior authorship count. LitSense and manual input follow the existing review rules.
- Omitted zero counts for included preprints and senior-author reviews from the copyable report summary and added a **Start a new PI query** link to the final report.
- Kept superseded-preprint notices in the report table and removed them from the copyable summary.
- Placed superseded preprints directly below their published versions in the report and linked the related rows.
- Clarified which report corrections are pending and preserved the applied status when a dropdown is left on its existing value.
- Moved publication matches supported only by manual PMID input or LitSense to the top of the final report.
- Clarified the query-to-report workflow with a progress indicator, grouped inputs, clearer review actions, and horizontally scrollable tables.
- Summarized bylines with more than 25 authors in the final report, with the matched author’s role and an expandable full list.
- Accepted seed JSON with an empty PMID list and enabled ORCID-only publication searches through LitSense.
