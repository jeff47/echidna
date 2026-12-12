# ECHIDNA

Extract Citations, Handle Institutional Data, and Normalize Authors.

Precision-first webapp for publication counting from PMID lists with author disambiguation and optional manual review.

## Features

- Browser workflow with a progress indicator:
  - **Set up query** with the investigator, seed or manual publication inputs, and filters.
  - **Confirm author** by checking author and affiliation groups.
  - **Review if needed** by verifying ambiguous publication matches or author roles.
  - **Publication report** with a copyable summary, citation table, Excel export, and a **Start a new PI query** link.
- Accepted `/disambiguate` submissions redirect to a live progress page and automatically advance to Step 1 when server-side clustering finishes.
- PMID input supports both pasted text and optional `.txt` file upload (one PMID per line).
- The start page can import a [PI seed JSON file](#pi-seed-json-format) to populate the query.
- Uses PubMed metadata for citation details and print dates.
- Discovers publications from public ORCID works by PMID and by resolving DOI and PMCID identifiers to PubMed. The author confirmation page lists ORCID works in the reporting window whose bylines could not be matched.
- Searches PubMed by ORCID, full name, initials, and up to three verified byline variants. Each search uses the selected year window and returns up to 200 candidate PMIDs. The author confirmation page reports when a search reaches the limit.
- Uses PMC XML as the primary source for author-level metadata. Role evidence includes linked author notes, JATS equal-contribution flags, corresponding authorship, and CRediT Supervision.
- Uses PubMed byline data when PMC is unavailable or its byline cannot be reconciled. PubMed equal-contribution flags can supply evidence even when PMC is unavailable.
- Optional ORCiD cross-checks: publication identifier matches (DOI/PMID/PMCID) and affiliation name matches are shown as badges in review/report tables.
- QVR citations and ORCID byline matches can skip citation review when the available metadata supports the role. A public ORCID work confirms the publication and still requires review when the byline matches only by initials or has multiple possible authors.
- Publication-type filtering controls with default exclusions for editorials, comments, letters, news, and other types. **Include preprints** is checked by default on Step 0.
- Review articles are tracked separately: senior-author reviews are counted separately and excluded from the overall publication total.
- The copyable summary lists included preprints only when the count is positive. The report table identifies preprints excluded as superseded.
- The report shows a separate breakdown for original articles and reviews by first/senior, middle, and unresolved roles. The copyable summary includes confirmed original articles in the total and counts assigned first/senior roles in its authorship subtotal.

See [project history](CHANGELOG.md) for recent changes.

## Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`.

## PI seed JSON format

Save one JSON object per PI in a `.json` file. Include all four fields.

```json
{
  "full_pi_name": "Doe, Jane",
  "affiliation": "Department of Medicine\nExample University",
  "orcid": "",
  "pmids": ["12345678", "23456789"]
}
```

| Field | Expected value |
| --- | --- |
| `full_pi_name` | A nonempty string with the PI's name, such as `"Doe, Jane"` or `"Jane Doe"`. |
| `affiliation` | A string used to highlight matching institutions in Step 1. Use escaped line breaks (`\n`) for multiple lines or `""` if unknown. |
| `orcid` | A string containing an ORCID in hyphenated form or as an ORCID URL. Use `""` if unknown. |
| `pmids` | An array of quoted, digit-only PMID strings. Use `[]` if none are available. The run accepts up to 500 distinct submitted PMIDs across the seed, text box, and text upload. |

On the start page, choose **Import PI Seed** and select the file. The import fills the editable author name, ORCID, and affiliation. Update or clear the affiliation before choosing **Find author matches**. Step 1 uses the submitted affiliation to highlight matching institutions. The imported PMID count appears next to the seed control. Use **Remove QVR PMIDs** to clear the seed list or import another seed to replace it.

For manual entry, use given name followed by surname (`Zhiyong Lu`) or put the surname first with a comma (`Lu, Zhiyong`). Use the comma form for compound surnames and standard capitalization for full names. Use capital letters or periods for initials (`Lu Z` or `Lu, Z.`).

Use **Paste PMIDs** or upload a PMID text file to add publications. The seed list is submitted separately and carries the **QVR** badge, including duplicates in the manual sources. Additional PMIDs from the text box or text upload carry the **user** badge. LitSense can add a badge independently. Set the year and publication filters, then choose **Find author matches**.

ECHIDNA searches PubMed Computed Authors using up to three submitted papers with clear investigator bylines. It starts with a QVR paper also listed in the investigator’s public ORCID works when available, preferring a matching byline ORCID among those papers. Additional searches favor different published names, affiliations, and career periods. Papers outside the reporting window can help find candidates. The LitSense badge identifies the seed PMIDs that returned each candidate, and ORCID searches also run independently.

Choose **Clear** to empty the query inputs and restore the default publication filters.

With no submitted PMIDs, ECHIDNA can discover indexed articles from the investigator’s public ORCID works, LitSense, and PubMed. If the ORCID is unknown, supply at least one PMID. ORCID works without a resolvable PubMed record are outside this report’s coverage.

In Step 1, look for the **QVR** badge next to institutions that match the seed after normalization. Use the badge as a hint when confirming the author’s clusters.

## Build metadata in footer

Set build-time values when creating the Docker image so the footer shows a fixed build timestamp and app commit:

```bash
ECHIDNA_BUILD_DATETIME="$(date -u '+%Y-%m-%d %H:%M:%S UTC')" \
ECHIDNA_APP_COMMIT="$(git rev-parse HEAD)" \
docker compose build
docker compose up -d
```

## Runtime Logging

- Set `ECHIDNA_LOG_LEVEL` in the service environment to `DEBUG` when troubleshooting metadata extraction.
- Set `ECHIDNA_PERF_LOG=1` in `.runtime/echidna.env` to emit opt-in one-line timing summaries for `/disambiguate`, NCBI fetches, ORCiD matching, and cluster analysis.
- Logs include PMID-level notes for PMCID mapping, PMC parsing, and affiliation backfill behavior.
- Set `NCBI_API_KEY` (optional but recommended) to reduce `429 Too Many Requests` responses from NCBI E-utilities.
- Optional `NCBI_EMAIL` can also be set for API identification.
- `ECHIDNA_NCBI_FETCH_WORKERS` controls parallel chunk fetches during `/disambiguate`; default is `4`.
- NCBI requests share a rate budget across workers on the same host. The SQLite budget defaults to `ncbi-rate-limit.sqlite3` inside `ECHIDNA_RUNS_DIR`. If overriding `ECHIDNA_NCBI_RATE_LIMIT_DB_PATH`, point all workers at the same writable file on local storage.
- ECHIDNA uses PMCIDs supplied in PubMed records and asks the ID Converter for missing identifiers. Each worker keeps HTTP pools for NCBI and ORCID requests. New runs retrieve fresh publication and author records.
- Date and publication-type filters run on PubMed metadata before routine PMC enrichment. Excluded citations retain their PubMed metadata and can still supply discovery seeds. Selecting an excluded paper fetches its PMC details for the report.
- Multi-step run state is persisted on disk for multi-worker deployments; default path is `/tmp/echidna-runs` and can be overridden with `ECHIDNA_RUNS_DIR`.
- Usage audit records are stored in SQLite at `ECHIDNA_USAGE_DB_PATH`. Default path is the runtime volume at `usage.db` next to `ECHIDNA_RUNS_DIR`.
- Persisted run state expires after `ECHIDNA_RUN_TTL_SECONDS` seconds. Default is `86400` (24 hours). Expired runs are rejected and cleaned up opportunistically on save/load.
- `ECHIDNA_MAX_CONCURRENT_DISAMBIGUATIONS` limits concurrent expensive `/disambiguate` runs per app process. Default is `1`.
- When the app is saturated it returns `503 Server busy, retry shortly.` with a `Retry-After` header. `ECHIDNA_BUSY_RETRY_AFTER_SECONDS` controls that header value and defaults to `30`.
- Successful `POST /disambiguate` submissions return a `303` redirect to `/runs/{run_id}/progress`; the browser polls `/runs/{run_id}/status` until results are available at `/runs/{run_id}`.
- Set `ECHIDNA_ADMIN_USER` and `ECHIDNA_ADMIN_PASSWORD_HASH` to enable the password-protected `GET /admin/usage` endpoint.
- `ECHIDNA_ADMIN_PASSWORD` is still accepted as a compatibility fallback, but `ECHIDNA_ADMIN_PASSWORD_HASH` is preferred so the password is not stored in plaintext.

## Reverse Proxy

- `docker compose` now starts an internal Nginx sidecar at `echidna_proxy:8080`.
- Route external traffic to `echidna_proxy`, not directly to `echidna`.
- The proxy rate-limits:
  - `POST /disambiguate` to `5` requests/minute per client IP with burst `2`
  - `GET /orcid-search` to `20` requests/minute per client IP with burst `10`

## Usage Audit

- `GET /admin/usage` returns recent audited runs as JSON.
- Each usage item includes a `rerun_url`. Open `GET /admin/usage/{id}/rerun` to load the saved request back into the normal start form and rerun it through the standard `/disambiguate` flow.
- Diagnostic replays restore QVR provenance and the seed affiliation when they were saved with the request.
- The endpoint is protected with HTTP Basic auth using `ECHIDNA_ADMIN_USER` and `ECHIDNA_ADMIN_PASSWORD_HASH`.
- Audit records include the submitted author name, PMID text or uploaded file contents, parsed PMID list, and run outcome.
- The app does not currently link usage-audit records to client IP addresses or user accounts.
- Query parameters:
  - `limit` limits the number of rows returned, default `50`
  - `author_name` filters by partial author name
  - `status` filters by exact run status

Generate a password hash for `ECHIDNA_ADMIN_PASSWORD_HASH` with:

```bash
python -m app.admin_password_hash
```

The command prompts for the password twice and prints the hash to stdout.

## Test

```bash
python -m pytest
```

## Counting rules

- Overall: selected investigator appears in citation and citation year is within configured range.
- First: investigator is first author or has documented or inferred co-first authorship.
- Senior: investigator is last author or has documented or inferred co-senior authorship.
- An author-linked statement of shared first or senior authorship takes precedence. An equal-contribution flag or note can imply a shared role for a contiguous group of two or more authors at one end of the personal byline. The whole byline, middle, overlapping, and conflicting groups go to review.
- The report and Excel export retain the role evidence and source. Corresponding author and CRediT Supervision labels describe contributions separately from the first and senior counts.
- First and last positions refer to named individuals in the byline. A sole individual counts as both.
- With a PubMed-only byline and no documented shared role, the second and next-to-last personal author positions go to role review. Other interior positions count as middle authorship unless the metadata flags ambiguous shared authorship.
- A confirmed publication stays in its publication total while its author role is unresolved. The review page, report, and Excel export label the pending role. Choose a verified role to apply authorship credit or select **exclude** to remove the paper.
- When PubMed and PMC disagree on the people or their order, the report keeps the PubMed byline and asks the user to verify the role. Metadata can be carried across only for a uniquely matched author.
- Conflicting middle names or initials prevent name-based attribution. A paper with multiple plausible byline positions requires a specific author choice. Article-level PubMed affiliations are shown as context and contribute no evidence about an individual author.
- A PubMed-only match can skip identity review when it has the investigator’s byline ORCID, or when one compatible name has an author-linked affiliation seen on verified papers within three years and at least two coauthors each recur on at least two verified papers. Any unresolved roles still go to review.
- The review page prioritizes uncertain identities, conflicting bylines, and ambiguous shared-authorship evidence. Routine role checks for confirmed PubMed-only papers appear in a collapsed optional section. Identity checks start unchecked and can show recurring coauthors, dated affiliations, verified name variants, and conflicting ORCIDs.

## Current limitations

- The publication workflow is unauthenticated. Admin audit access can be enabled separately with HTTP Basic auth.
- Shared authorship statements in unlinked prose or nonstandard publisher markup can require manual review.
