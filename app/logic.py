from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from affiliation_normalizer import match_affiliation, match_record

from app.models import Author, AuthorMatch, Citation, Cluster, ReportRow, TargetName
from app.perf import perf_logging_enabled


logger = logging.getLogger(__name__)


NON_ALPHA_NUM = re.compile(r"[^a-z0-9]+")
FOUR_DIGIT_YEAR = re.compile(r"(19|20)\d{2}")
ORCID_CANONICAL = re.compile(r"(\d{4})-?(\d{4})-?(\d{4})-?(\d{3}[\dXx])")
ORCID_COMPACT = re.compile(r"^\d{15}[\dXx]$")
EXCLUDED_TYPE_KEYWORDS = (
    "preprint",
    "editorial",
    "comment",
    "letter",
    "news",
    "newspaper article",
    "published erratum",
    "retraction of publication",
    "retracted publication",
    "expression of concern",
    "corrected and republished article",
    "patient education handout",
)
UNIT_PREFIX_PATTERN = re.compile(
    r"^(department|departments|division|center|centre|laboratory|lab|program|section|unit|faculty)\b",
    flags=re.IGNORECASE,
)
TRAILING_PUNCT = re.compile(r"[.;,\s]+$")
AMPERSAND = re.compile(r"\s*&\s*")
APOSTROPHE_VARIANTS = re.compile(r"[’`´]")
AFFILIATION_PIECE_SPLIT = re.compile(r"[;|]+")
AFFILIATION_AND_SPLIT = re.compile(r"\band\b", flags=re.IGNORECASE)
AFFILIATION_AND_DELIMITER_SPLIT = re.compile(r"\band\b(?!\s+[A-Za-z]+'s\b)", flags=re.IGNORECASE)
AFFILIATION_NARRATIVE_WITH_RE = re.compile(r"\b(?:is|are)\s+(?:also\s+)?with\b", flags=re.IGNORECASE)
INSTITUTION_HINTS = (
    "university",
    "hospital",
    "institute",
    "college",
    "school",
    "clinic",
    "health",
)
SECONDARY_INSTITUTION_HINTS = (
    "medicine",
    "foundation",
)
COMPANY_HINT_WORDS = {
    "biologics",
    "biopharma",
    "biopharmaceuticals",
    "biosciences",
    "biotech",
    "biotherapeutics",
    "diagnostics",
    "genomics",
    "medicines",
    "pharmaceuticals",
    "pharma",
    "therapeutics",
}
UNIT_WORDS = (
    "department",
    "departments",
    "division",
    "center",
    "centre",
    "laboratory",
    "lab",
    "program",
    "section",
    "unit",
)
AFFILIATION_ANCHOR_WORDS = {
    "clinic",
    "college",
    "foundation",
    "hospital",
    "institute",
    "institutes",
    "school",
    "system",
    "university",
}
ORG_SUFFIX_WORDS = {
    "inc",
    "incorporated",
    "ltd",
    "llc",
    "corp",
    "corporation",
    "gmbh",
    "sa",
    "ag",
    "bv",
    "plc",
    "medicines",
    "pharmaceuticals",
    "therapeutics",
    "biotherapeutics",
    "biologics",
    "biosciences",
}
UNIT_ONLY_WORDS = {
    "center",
    "centre",
    "department",
    "departments",
    "division",
    "faculty",
    "lab",
    "laboratory",
    "program",
    "section",
    "unit",
}
US_STATE_CODES = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "dc", "de", "fl", "ga", "hi", "ia", "id", "il", "in", "ks",
    "ky", "la", "ma", "md", "me", "mi", "mn", "mo", "ms", "mt", "nc", "nd", "ne", "nh", "nj", "nm", "nv",
    "ny", "oh", "ok", "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "va", "vt", "wa", "wi", "wv", "wy",
}
US_STATE_NAMES = (
    "Alabama",
    "Alaska",
    "Arizona",
    "Arkansas",
    "California",
    "Colorado",
    "Connecticut",
    "Delaware",
    "Florida",
    "Georgia",
    "Hawaii",
    "Idaho",
    "Illinois",
    "Indiana",
    "Iowa",
    "Kansas",
    "Kentucky",
    "Louisiana",
    "Maine",
    "Maryland",
    "Massachusetts",
    "Michigan",
    "Minnesota",
    "Mississippi",
    "Missouri",
    "Montana",
    "Nebraska",
    "Nevada",
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Ohio",
    "Oklahoma",
    "Oregon",
    "Pennsylvania",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "Tennessee",
    "Texas",
    "Utah",
    "Vermont",
    "Virginia",
    "Washington",
    "West Virginia",
    "Wisconsin",
    "Wyoming",
)
US_STATE_NAME_KEYS = {state.lower() for state in US_STATE_NAMES}
US_STATE_NAME_PATTERN = "|".join(sorted((re.escape(state) for state in US_STATE_NAMES), key=len, reverse=True))
STATE_UNIVERSITY_RE = re.compile(rf"\b(?:the\s+)?un(?:i)?versity\s+of\s+(?P<state>{US_STATE_NAME_PATTERN})\b", flags=re.IGNORECASE)
STATE_UNIVERSITY_AT_CAMPUS_RE = re.compile(
    r"^\s+at\s+(?P<campus>[A-Za-z][A-Za-z .'\-]{1,80}?)(?=$|[,;|.])",
    flags=re.IGNORECASE,
)
STATE_UNIVERSITY_HIGH_CONFIDENCE_SUFFIXES = (
    "school of medicine",
    "medical school",
    "medical center",
    "health center",
    "health science center",
    "health sciences center",
    "health sciences",
    "school of public health",
    "college of medicine",
    "school of pharmacy",
    "college of pharmacy",
    "school of dentistry",
    "school of nursing",
)
STATE_UNIVERSITY_RETAINED_SUFFIX_LABELS: dict[str, str] = {
    "medical center": "Medical Center",
    "medical school": "Medical School",
    "school of medicine": "School of Medicine",
}
STATE_UNIVERSITY_CAMPUS_SUFFIX_ALIASES: dict[str, tuple[tuple[str, str], ...]] = {
    "alabama": (("huntsville", "Huntsville"),),
    "hawaii": (("manoa", "Manoa"),),
    "louisiana": (("lafayette", "Lafayette"), ("monroe", "Monroe")),
    "missouri": (("kansas city", "Kansas City"), ("st louis", "St. Louis")),
    "nebraska": (("lincoln", "Lincoln"), ("omaha", "Omaha")),
    "nevada": (("las vegas", "Las Vegas"), ("reno", "Reno")),
    "tennessee": (("southern", "Southern"),),
}
LITERAL_INSTITUTION_ALLOWLIST = (
    "Alabama State University",
    "Albany College of Pharmacy and Health Sciences",
    "Albany Medical Center",
    "Arkansas Children's Research Institute",
    "Augusta University School of Medicine",
    "Florida Atlantic University",
)
LITERAL_INSTITUTION_SUFFIXES = (
    "College of Pharmacy and Health Sciences",
    "University School of Medicine",
    "School of Public Health",
    "Medicines",
    "Pharmaceuticals",
    "Therapeutics",
    "Biotherapeutics",
    "Biologics",
    "Biosciences",
    "Incorporated",
    "Corporation",
    "State University",
    "Research Institute",
    "Medical Center",
    "College",
    "University",
    "Ltd",
    "LLC",
    "Inc",
    "Corp",
    "GmbH",
    "PLC",
    "BV",
    "AG",
    "SA",
)
LITERAL_INSTITUTION_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<label>(?:The\s+)?[A-Z][A-Za-z0-9'’&()./\-]*"
    rf"(?:\s+[A-Z][A-Za-z0-9'’&()./\-]*){{0,12}}\s+"
    rf"(?:{'|'.join(re.escape(suffix) for suffix in LITERAL_INSTITUTION_SUFFIXES)}))"
    rf"(?=\s*(?:$|[,;|.]))"
)
LITERAL_UNIVERSITY_OF_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<label>(?:The\s+)?University\s+of\s+[A-Z][A-Za-z0-9'’&()./\-]*"
    r"(?:\s+[A-Z][A-Za-z0-9'’&()./\-]*){0,8})"
    r"(?=\s*(?:$|[,;|.]))"
)
LITERAL_INSTITUTION_BLOCKED_CONTEXT_PREFIXES = (
    "project",
    "projects",
    "global project",
    "global projects",
)
LITERAL_INSTITUTION_BLOCKED_LABEL_TOKENS = {
    "project",
    "projects",
    "program",
    "programs",
    "network",
    "networks",
    "consortium",
    "consortia",
    "initiative",
    "initiatives",
}
GEO_TOKENS = {
    "country",
    "state",
    "city",
    "county",
    "province",
    "usa",
    "us",
    "united",
    "states",
    "massachusetts",
    "boston",
}
NON_US_COUNTRY_CANONICAL = (
    "Afghanistan",
    "Albania",
    "Algeria",
    "Andorra",
    "Angola",
    "Argentina",
    "Armenia",
    "Australia",
    "Austria",
    "Azerbaijan",
    "Bahrain",
    "Bangladesh",
    "Belarus",
    "Belgium",
    "Belize",
    "Benin",
    "Bhutan",
    "Bolivia",
    "Bosnia and Herzegovina",
    "Botswana",
    "Brazil",
    "Brunei",
    "Bulgaria",
    "Burkina Faso",
    "Burundi",
    "Cambodia",
    "Cameroon",
    "Canada",
    "Cape Verde",
    "Central African Republic",
    "Chad",
    "Chile",
    "China",
    "Colombia",
    "Comoros",
    "Congo",
    "Costa Rica",
    "Croatia",
    "Cuba",
    "Cyprus",
    "Czech Republic",
    "Czechia",
    "Denmark",
    "Djibouti",
    "Dominica",
    "Dominican Republic",
    "Ecuador",
    "Egypt",
    "El Salvador",
    "Equatorial Guinea",
    "Eritrea",
    "Estonia",
    "Eswatini",
    "Ethiopia",
    "Fiji",
    "Finland",
    "France",
    "Gabon",
    "Gambia",
    "Georgia",
    "Germany",
    "Ghana",
    "Greece",
    "Guatemala",
    "Guinea",
    "Guinea-Bissau",
    "Guyana",
    "Haiti",
    "Honduras",
    "Hungary",
    "Iceland",
    "India",
    "Indonesia",
    "Iran",
    "Iraq",
    "Ireland",
    "Israel",
    "Italy",
    "Jamaica",
    "Japan",
    "Jordan",
    "Kazakhstan",
    "Kenya",
    "Kuwait",
    "Kyrgyzstan",
    "Laos",
    "Latvia",
    "Lebanon",
    "Lesotho",
    "Liberia",
    "Libya",
    "Lithuania",
    "Luxembourg",
    "Madagascar",
    "Malawi",
    "Malaysia",
    "Mali",
    "Malta",
    "Mauritania",
    "Mauritius",
    "Mexico",
    "Moldova",
    "Monaco",
    "Mongolia",
    "Montenegro",
    "Morocco",
    "Mozambique",
    "Myanmar",
    "Namibia",
    "Nepal",
    "Netherlands",
    "New Zealand",
    "Nicaragua",
    "Niger",
    "Nigeria",
    "North Macedonia",
    "Norway",
    "Oman",
    "Pakistan",
    "Panama",
    "Papua New Guinea",
    "Paraguay",
    "Peru",
    "Philippines",
    "Poland",
    "Portugal",
    "Qatar",
    "Romania",
    "Russia",
    "Rwanda",
    "Saudi Arabia",
    "Senegal",
    "Serbia",
    "Sierra Leone",
    "Singapore",
    "Slovakia",
    "Slovenia",
    "Somalia",
    "South Africa",
    "South Korea",
    "South Sudan",
    "Spain",
    "Sri Lanka",
    "Sudan",
    "Sweden",
    "Switzerland",
    "Syria",
    "Taiwan",
    "Tanzania",
    "Thailand",
    "Tunisia",
    "Turkey",
    "Uganda",
    "Ukraine",
    "United Arab Emirates",
    "United Kingdom",
    "Uruguay",
    "Uzbekistan",
    "Venezuela",
    "Vietnam",
    "Yemen",
    "Zambia",
    "Zimbabwe",
)
POSTAL_CODE_TOKEN = re.compile(r"^\d{5}(?:-\d{4})?$")
AFFILIATION_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AFFILIATION_ROR_URL_RE = re.compile(r"https?://(?:www\.)?ror\.org/[0-9a-z]{9}", flags=re.IGNORECASE)
AFFILIATION_ROR_HOST_RE = re.compile(r"\bror\.org/[0-9a-z]{9}\b", flags=re.IGNORECASE)
AFFILIATION_ROR_SPACED_URL_RE = re.compile(
    r"https?://(?:www\.)?ror\.org/\s*0(?:\s*[0-9a-z]){8}",
    flags=re.IGNORECASE,
)
AFFILIATION_ROR_SPACED_HOST_RE = re.compile(
    r"\bror\.org/\s*0(?:\s*[0-9a-z]){8}",
    flags=re.IGNORECASE,
)
AFFILIATION_ROR_PREFIX_RE = re.compile(
    r"\bror(?:\s*id)?\s*[:#-]?\s*(0(?:\s*[0-9a-z]){8})\b",
    flags=re.IGNORECASE,
)
AFFILIATION_GRID_RE = re.compile(r"\bgrid\s*\.\s*[a-z0-9]+\.[a-z0-9]+\b", flags=re.IGNORECASE)
GENERIC_INSTITUTION_TOKENS = {
    "and",
    "at",
    "center",
    "centre",
    "college",
    "department",
    "departments",
    "division",
    "faculty",
    "for",
    "health",
    "hospital",
    "in",
    "institute",
    "institutes",
    "lab",
    "laboratory",
    "medical",
    "medicine",
    "of",
    "program",
    "school",
    "state",
    "system",
    "the",
    "university",
    "unit",
}
SHORT_DISTINCTIVE_TOKENS = {"nih", "nyu", "mit", "ucla", "ucsf"}
CONJUNCTION_ONLY_FRAGMENTS = {"and", "or"}
INSTITUTION_MARKER_WORDS = (
    "center",
    "centre",
    "clinic",
    "college",
    "foundation",
    "hospital",
    "institute",
    "institutes",
    "laboratory",
    "school",
    "system",
    "university",
)
UC_CAMPUS_ALIASES = {
    "berkeley": "Berkeley",
    "davis": "Davis",
    "irvine": "Irvine",
    "los angeles": "Los Angeles",
    "merced": "Merced",
    "riverside": "Riverside",
    "san diego": "San Diego",
    "san francisco": "San Francisco",
    "santa barbara": "Santa Barbara",
    "santa cruz": "Santa Cruz",
}


@dataclass(frozen=True)
class UniversitySystemRule:
    label: str
    system_phrases: tuple[str, ...]
    system_tokens: frozenset[str]
    campus_aliases: tuple[tuple[str, str], ...]


US_UNIVERSITY_SYSTEM_RULES: tuple[UniversitySystemRule, ...] = (
    UniversitySystemRule(
        label="University of California",
        system_phrases=("university of california", "university of california system"),
        system_tokens=frozenset(
            {
                "uc",
                "ucb",
                "ucberkeley",
                "ucd",
                "ucdavis",
                "uci",
                "ucirvine",
                "ucla",
                "ucm",
                "ucmerced",
                "ucr",
                "ucriverside",
                "ucsb",
                "ucsantabarbara",
                "ucsc",
                "ucsantacruz",
                "ucsd",
                "ucsf",
            }
        ),
        campus_aliases=tuple(UC_CAMPUS_ALIASES.items()),
    ),
    UniversitySystemRule(
        label="University of North Carolina",
        system_phrases=("university of north carolina", "unc system"),
        system_tokens=frozenset({"unc", "uncch", "uncc", "uncg", "uncw", "ncsu", "ncstate"}),
        campus_aliases=(
            ("chapel hill", "Chapel Hill"),
            ("charlotte", "Charlotte"),
            ("greensboro", "Greensboro"),
            ("wilmington", "Wilmington"),
            ("asheville", "Asheville"),
            ("pembroke", "Pembroke"),
            ("boone", "Boone"),
            ("cullowhee", "Cullowhee"),
            ("greenville", "Greenville"),
            ("raleigh", "Raleigh"),
            ("fayetteville", "Fayetteville"),
            ("elizabeth city", "Elizabeth City"),
            ("winston salem", "Winston-Salem"),
        ),
    ),
    UniversitySystemRule(
        label="University of Texas",
        system_phrases=("university of texas", "ut system"),
        system_tokens=frozenset(
            {
                "utaustin",
                "utarlington",
                "utdallas",
                "utep",
                "utrgv",
                "utsa",
                "uttyler",
                "utpb",
                "utpermianbasin",
                "utmb",
                "uthealth",
                "uthouston",
                "utsouthwestern",
                "utmda",
                "mdanderson",
            }
        ),
        campus_aliases=(
            ("austin", "Austin"),
            ("arlington", "Arlington"),
            ("dallas", "Dallas"),
            ("el paso", "El Paso"),
            ("rio grande valley", "Rio Grande Valley"),
            ("san antonio", "San Antonio"),
            ("tyler", "Tyler"),
            ("permian basin", "Permian Basin"),
            ("galveston", "Galveston"),
            ("houston", "Houston"),
            ("md anderson", "Houston"),
            ("southwestern", "Dallas"),
        ),
    ),
    UniversitySystemRule(
        label="University of Colorado",
        system_phrases=("university of colorado", "cu system"),
        system_tokens=frozenset({"cuboulder", "cudenver", "uccs", "cuanschutz"}),
        campus_aliases=(
            ("boulder", "Boulder"),
            ("denver", "Denver"),
            ("colorado springs", "Colorado Springs"),
            ("anschutz", "Anschutz Medical Campus"),
        ),
    ),
    UniversitySystemRule(
        label="University of Massachusetts",
        system_phrases=("university of massachusetts", "umass system"),
        system_tokens=frozenset({"umass", "umassamherst", "umassboston", "umassdartmouth", "umasslowell", "umasschan"}),
        campus_aliases=(
            ("amherst", "Amherst"),
            ("boston", "Boston"),
            ("dartmouth", "Dartmouth"),
            ("lowell", "Lowell"),
            ("worcester", "Chan Medical School"),
            ("chan", "Chan Medical School"),
        ),
    ),
    UniversitySystemRule(
        label="University of Wisconsin",
        system_phrases=("university of wisconsin", "uw system"),
        system_tokens=frozenset({"uwmadison", "uwmilwaukee", "uwgreenbay", "uweauclaire", "uwlacrosse"}),
        campus_aliases=(
            ("madison", "Madison"),
            ("milwaukee", "Milwaukee"),
            ("green bay", "Green Bay"),
            ("eau claire", "Eau Claire"),
            ("la crosse", "La Crosse"),
            ("oshkosh", "Oshkosh"),
            ("platteville", "Platteville"),
            ("river falls", "River Falls"),
            ("stevens point", "Stevens Point"),
            ("stout", "Stout"),
            ("superior", "Superior"),
            ("whitewater", "Whitewater"),
            ("parkside", "Parkside"),
        ),
    ),
    UniversitySystemRule(
        label="State University of New York",
        system_phrases=("state university of new york", "suny"),
        system_tokens=frozenset({"suny"}),
        campus_aliases=(
            ("albany", "Albany"),
            ("binghamton", "Binghamton"),
            ("buffalo", "Buffalo"),
            ("stony brook", "Stony Brook"),
            ("new paltz", "New Paltz"),
            ("oswego", "Oswego"),
            ("geneseo", "Geneseo"),
            ("purchase", "Purchase"),
            ("potsdam", "Potsdam"),
            ("plattsburgh", "Plattsburgh"),
            ("fredonia", "Fredonia"),
            ("cortland", "Cortland"),
            ("brockport", "Brockport"),
            ("oneonta", "Oneonta"),
            ("upstate", "Upstate Medical University"),
            ("750 east adams street", "Upstate Medical University"),
            ("downstate", "Downstate Health Sciences University"),
            ("polytechnic", "Polytechnic Institute"),
            ("esf", "College of Environmental Science and Forestry"),
            ("optometry", "College of Optometry"),
            ("maritime", "Maritime College"),
        ),
    ),
    UniversitySystemRule(
        label="City University of New York",
        system_phrases=("city university of new york", "cuny"),
        system_tokens=frozenset({"cuny"}),
        campus_aliases=(
            ("baruch", "Baruch College"),
            ("brooklyn college", "Brooklyn College"),
            ("city college", "City College"),
            ("hunter college", "Hunter College"),
            ("queens college", "Queens College"),
            ("lehman college", "Lehman College"),
            ("john jay", "John Jay College"),
            ("staten island", "College of Staten Island"),
            ("medgar evers", "Medgar Evers College"),
            ("borough of manhattan", "Borough of Manhattan Community College"),
            ("bmcc", "Borough of Manhattan Community College"),
            ("kingsborough", "Kingsborough Community College"),
            ("queensborough", "Queensborough Community College"),
            ("laguardia", "LaGuardia Community College"),
            ("graduate center", "Graduate Center"),
            ("school of law", "School of Law"),
            ("school of public health", "School of Public Health"),
        ),
    ),
)


def normalize_token(value: str) -> str:
    return NON_ALPHA_NUM.sub("", value.lower())


def normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


def _country_key(value: str) -> str:
    lowered = normalize_text(value)
    lowered = re.sub(r"[.]", "", lowered)
    lowered = re.sub(r"^the\s+", "", lowered)
    return lowered.strip()


US_COUNTRY_KEYS = {
    "us",
    "usa",
    "u s",
    "u s a",
    "united states",
    "united states of america",
    "america",
}


NON_US_COUNTRY_ALIAS_TO_CANONICAL: dict[str, str] = {
    _country_key(name): name for name in NON_US_COUNTRY_CANONICAL
}
NON_US_COUNTRY_ALIAS_TO_CANONICAL.update(
    {
        "uk": "United Kingdom",
        "u k": "United Kingdom",
        "great britain": "United Kingdom",
        "england": "United Kingdom",
        "scotland": "United Kingdom",
        "wales": "United Kingdom",
        "northern ireland": "United Kingdom",
        "uae": "United Arab Emirates",
        "u a e": "United Arab Emirates",
        "russian federation": "Russia",
        "republic of korea": "South Korea",
        "korea republic of": "South Korea",
        "viet nam": "Vietnam",
        "turkiye": "Turkey",
        "cote d'ivoire": "Cote d'Ivoire",
        "cote divoire": "Cote d'Ivoire",
        "ivory coast": "Cote d'Ivoire",
        "cabo verde": "Cape Verde",
    }
)


def extract_initials(given: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z]+", given) if p]
    return "".join(p[0].lower() for p in parts)


def _normalized_name_tokens(tokens: list[str]) -> list[str]:
    cleaned = [normalize_token(token) for token in tokens]
    return [token for token in cleaned if token]


def _looks_like_initial_token(token: str) -> bool:
    cleaned = normalize_token(token)
    if not cleaned or len(cleaned) > 4:
        return False
    if len(cleaned) == 1:
        return True
    return token.isupper() or "." in token or (len(cleaned) == 2 and token[-1].isupper())


def _surname_tokens(value: str) -> list[str]:
    return [token for token in re.split(r"[^A-Za-z0-9]+", value) if token]


def _surname_matches(author_last_name: str, target_surname: str) -> bool:
    normalized_author = normalize_token(author_last_name)
    if normalized_author == target_surname:
        return True

    parts = _normalized_name_tokens(_surname_tokens(author_last_name))
    if len(parts) > 1 and parts[-1] == target_surname:
        return True

    return False

def parse_pmids(raw_text: str) -> list[str]:
    candidates = re.findall(r"\d+", raw_text)
    seen: set[str] = set()
    ordered: list[str] = []
    for pmid in candidates:
        if pmid not in seen:
            seen.add(pmid)
            ordered.append(pmid)
    return ordered


def parse_target_name(raw_name: str) -> TargetName:
    raw = raw_name.strip()
    if not raw:
        raise ValueError("Author name must include at least given name and surname")

    if "," in raw:
        surname_part, given_part = raw.split(",", 1)
        surname = normalize_token(surname_part)
        given_tokens = [t for t in re.split(r"[,\s]+", given_part.strip()) if t]
        cleaned_given_tokens = _normalized_name_tokens(given_tokens)
        if surname and cleaned_given_tokens:
            if all(_looks_like_initial_token(token) for token in given_tokens):
                initials = "".join(normalize_token(token) for token in given_tokens)
                return TargetName(
                    raw=raw,
                    surname=surname,
                    given=" ".join(cleaned_given_tokens),
                    initials=initials,
                    style="initials",
                )
            given = " ".join(cleaned_given_tokens)
            initials = extract_initials(given)
            return TargetName(raw=raw, surname=surname, given=given, initials=initials, style="full")

    tokens = [t for t in raw.split() if t]
    if len(tokens) < 2:
        raise ValueError("Author name must include at least given name and surname")

    first = tokens[0]
    rest = tokens[1:]
    if all(_looks_like_initial_token(token) for token in rest):
        initials = "".join(normalize_token(token) for token in rest)
        return TargetName(
            raw=raw,
            surname=normalize_token(first),
            given=" ".join(_normalized_name_tokens(rest)),
            initials=initials,
            style="initials",
        )

    surname = normalize_token(tokens[-1])
    given_tokens = tokens[:-1]
    if all(_looks_like_initial_token(token) for token in given_tokens):
        initials = "".join(normalize_token(token) for token in given_tokens)
        return TargetName(
            raw=raw,
            surname=surname,
            given=" ".join(_normalized_name_tokens(given_tokens)),
            initials=initials,
            style="initials",
        )

    given = " ".join(_normalized_name_tokens(given_tokens))
    initials = extract_initials(given)
    return TargetName(raw=raw, surname=surname, given=given, initials=initials, style="full")


def normalize_orcid(value: str) -> str:
    raw = value.strip()
    if not raw:
        return ""
    lowered = raw.lower()
    for prefix in ("https://orcid.org/", "http://orcid.org/", "orcid.org/"):
        if lowered.startswith(prefix):
            raw = raw[len(prefix):].strip()
            break

    canonical = ORCID_CANONICAL.search(raw)
    if canonical is not None:
        return f"{canonical.group(1)}-{canonical.group(2)}-{canonical.group(3)}-{canonical.group(4).upper()}"

    compact = re.sub(r"[^0-9Xx]", "", raw)
    if ORCID_COMPACT.fullmatch(compact):
        compact = compact.upper()
        return f"{compact[0:4]}-{compact[4:8]}-{compact[8:12]}-{compact[12:16]}"

    return ""


def parse_target_orcid(raw_orcid: str) -> str:
    normalized = normalize_orcid(raw_orcid)
    if raw_orcid.strip() and not normalized:
        raise ValueError("ORCID must be in the form 0000-0000-0000-0000 (or an ORCID URL)")
    return normalized


def parse_year(pub_date: str) -> int | None:
    match = FOUR_DIGIT_YEAR.search(pub_date)
    if not match:
        return None
    return int(match.group(0))


def normalize_publication_type(value: str) -> str:
    return normalize_text(value)


def parse_type_terms(raw_text: str) -> list[str]:
    terms = [normalize_publication_type(part) for part in re.split(r"[,\n;]+", raw_text) if part.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term in seen:
            continue
        seen.add(term)
        deduped.append(term)
    return deduped


def default_excluded_type_terms() -> list[str]:
    return list(EXCLUDED_TYPE_KEYWORDS)


def citation_matches_excluded_type(citation: Citation, excluded_terms: list[str]) -> tuple[bool, list[str]]:
    normalized_types = [normalize_publication_type(value) for value in citation.publication_types]
    matched: list[str] = []
    for pub_type in normalized_types:
        for term in excluded_terms:
            if term and term in pub_type:
                matched.append(pub_type)
                break
    seen: set[str] = set()
    deduped: list[str] = []
    for value in matched:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return bool(deduped), deduped


def is_preprint_article(citation: Citation) -> bool:
    for pub_type in citation.publication_types:
        if "preprint" in normalize_publication_type(pub_type):
            return True
    return False


def is_review_article(citation: Citation) -> bool:
    for pub_type in citation.publication_types:
        if "review" in normalize_publication_type(pub_type):
            return True
    return False


def match_author(
    author: Author, target: TargetName, target_orcid: str = ""
) -> tuple[bool, Literal["orcid", "given", "initials"] | None]:
    if target_orcid:
        author_orcid = normalize_orcid(author.orcid)
        if author_orcid:
            if author_orcid == target_orcid:
                return True, "orcid"
            return False, None

    if not _surname_matches(author.last_name, target.surname):
        return False, None

    author_given = _normalized_name_tokens(author.fore_name.split())
    target_given = target.given.split()
    author_initials = normalize_token(author.initials).lower() or extract_initials(author.fore_name)

    if target.style == "initials":
        if author_initials and target.initials:
            if author_initials.startswith(target.initials) or target.initials.startswith(author_initials):
                return True, "initials"
        return False, None

    if author_given and target_given:
        # Compare normalized first tokens to tolerate punctuation in user input.
        author_first_token = author_given[0]
        target_first_token = target_given[0]
        if author_first_token == target_first_token:
            if any(
                left != right and (min(len(left), len(right)) > 1 or left[0] != right[0])
                for left, right in zip(author_given[1:], target_given[1:])
            ):
                return False, None
            if len(target_given) > 1 and author_initials and not (
                author_initials.startswith(target.initials) or target.initials.startswith(author_initials)
            ):
                return False, None
            return True, "given"
        # Precision-first: if a full given name is present and does not match,
        # do not fall back to initials (prevents Jeffrey vs James merges).
        if len(author_first_token) > 1:
            return False, None

    if author_initials and target.initials and (
        author_initials.startswith(target.initials) or target.initials.startswith(author_initials)
    ):
        return True, "initials"

    return False, None


def affiliation_fingerprint(affiliation: str) -> str:
    return affiliation_blocks_fingerprint([], fallback_affiliation=affiliation)


def affiliation_blocks_fingerprint(affiliation_blocks: list[str], *, fallback_affiliation: str = "") -> str:
    blocks = _author_affiliation_blocks(affiliation_blocks=affiliation_blocks, fallback_affiliation=fallback_affiliation)
    if not blocks:
        return "no-affiliation"

    us_system_context: set[str] = set()
    for block in blocks:
        us_system_context.update(_mentioned_us_university_systems(block))
    keys: set[str] = set()
    for block in blocks:
        institutions = _extract_institution_names(block, us_system_context=us_system_context)
        keys.update(_institution_key(name) for name in institutions if _institution_key(name))
    sorted_keys = sorted(keys)
    if sorted_keys:
        return "|".join(sorted_keys)[:120]

    raw_affiliation = "; ".join(blocks)
    if not raw_affiliation:
        raw_affiliation = fallback_affiliation.strip()
    fallback = _institution_key(raw_affiliation) or normalize_token(raw_affiliation)
    return fallback[:120] if fallback else "no-affiliation"


def _author_affiliation_blocks(affiliation_blocks: list[str], *, fallback_affiliation: str = "") -> list[str]:
    cleaned_blocks = [block.strip() for block in affiliation_blocks if block and block.strip()]
    if cleaned_blocks:
        return cleaned_blocks

    raw_affiliation = fallback_affiliation.strip()
    if not raw_affiliation:
        return []
    return [piece.strip() for piece in AFFILIATION_PIECE_SPLIT.split(raw_affiliation) if piece.strip()]


def _author_record_affiliation_blocks(author: Author) -> list[str]:
    return _author_affiliation_blocks(
        affiliation_blocks=getattr(author, "affiliation_blocks", []),
        fallback_affiliation=author.affiliation or "",
    )


def _extract_trailing_non_us_country_label(affiliation: str) -> str:
    # Country appears at the end of many affiliation strings.
    clauses = [
        _normalize_institution_label(part)
        for part in re.split(r"[,;|]+", affiliation)
        if _normalize_institution_label(part)
    ]
    if not clauses:
        return ""
    last = clauses[-1]
    key = _country_key(last)
    if not key:
        return ""
    if key in US_COUNTRY_KEYS:
        return ""
    if key in US_STATE_NAME_KEYS:
        return ""
    if key in US_STATE_CODES:
        return ""
    if re.search(r"\d", key):
        return ""
    return NON_US_COUNTRY_ALIAS_TO_CANONICAL.get(key, "")


def _append_non_us_country_suffix(names: list[str], affiliation: str) -> list[str]:
    country = _extract_trailing_non_us_country_label(affiliation)
    if not country:
        return names
    out: list[str] = []
    seen: set[str] = set()
    country_key = _country_key(country)
    for name in names:
        normalized_name = _normalize_institution_label(name)
        if not normalized_name:
            continue
        if _country_key(normalized_name).endswith(country_key):
            label = normalized_name
        else:
            label = f"{normalized_name}, {country}"
        dedupe_key = _institution_key(label) or normalize_token(label)
        if not dedupe_key or dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        out.append(label)
    return out


def _extract_institution_names(affiliation: str, *, us_system_context: set[str] | None = None) -> list[str]:
    raw_affiliation = affiliation.strip()
    if not raw_affiliation:
        return []
    if _is_ambiguous_multi_assignment_narrative(raw_affiliation):
        return []

    ror_ids, grid_ids, emails = _extract_affiliation_record_signals(raw_affiliation)
    preferred_ror = ror_ids[0] if len(ror_ids) == 1 else ""
    preferred_grid = grid_ids[0] if len(grid_ids) == 1 else ""
    preferred_email = emails[0] if len(emails) == 1 else ""

    id_names: list[str] = []
    email_names: list[str] = []
    text_names: list[str] = []
    seen_keys: set[str] = set()

    def add_match(target: list[str], result_status: str, canonical_name: str | None) -> None:
        if result_status != "matched" or not canonical_name:
            return
        label = _normalize_institution_label(canonical_name)
        key = _institution_key(label)
        if not key or key in seen_keys:
            return
        seen_keys.add(key)
        target.append(label)

    # Prefer record-level identifiers and email-domain signals before free text.
    for ror_id in ror_ids:
        result = match_record(ror_id=ror_id, affiliation_text=raw_affiliation)
        add_match(id_names, result.status, result.canonical_name)
    for grid_id in grid_ids:
        for grid_candidate in _grid_signal_candidates(grid_id):
            result = match_record(grid_id=grid_candidate, affiliation_text=raw_affiliation)
            add_match(id_names, result.status, result.canonical_name)
            if result.status == "matched":
                break
    if id_names:
        return _append_non_us_country_suffix(id_names, raw_affiliation)

    for email in emails:
        result = match_record(email=email, affiliation_text=raw_affiliation)
        add_match(email_names, result.status, result.canonical_name)
    if email_names:
        return _append_non_us_country_suffix(email_names, raw_affiliation)

    for candidate in _affiliation_match_candidates(raw_affiliation):
        if preferred_ror or preferred_grid or preferred_email:
            result = match_record(
                affiliation_text=candidate,
                ror_id=preferred_ror,
                grid_id=preferred_grid,
                email=preferred_email,
            )
        else:
            result = match_affiliation(candidate)
        add_match(text_names, result.status, result.canonical_name)

    if text_names:
        retained_state_label = _infer_retained_state_university_label(raw_affiliation)
        base_state_label = _state_university_base_label(raw_affiliation)
        if retained_state_label and base_state_label:
            retained = _normalize_institution_label(retained_state_label)
            base_key = _institution_key(base_state_label)
            replaced = False
            adjusted: list[str] = []
            seen_adjusted: set[str] = set()
            for label in text_names:
                replacement = retained if _institution_key(label) == base_key else label
                if replacement == retained:
                    replaced = True
                key = _institution_key(replacement)
                if not key or key in seen_adjusted:
                    continue
                seen_adjusted.add(key)
                adjusted.append(replacement)
            if replaced and adjusted:
                return _append_non_us_country_suffix(adjusted, raw_affiliation)
        return _append_non_us_country_suffix(text_names, raw_affiliation)

    # Support US university-system strings where campus is present elsewhere
    # in the AD line, including split blocks like:
    # "Davis, CA | University of California System".
    inferred_system_label = _infer_us_university_system_label(
        raw_affiliation,
        us_system_context=us_system_context,
    )
    if inferred_system_label:
        result = match_affiliation(inferred_system_label)
        if result.status == "matched" and result.canonical_name:
            return _append_non_us_country_suffix([_normalize_institution_label(result.canonical_name)], raw_affiliation)
        return _append_non_us_country_suffix([_normalize_institution_label(inferred_system_label)], raw_affiliation)

    # Stage 1 fallback for explicit "University of {State}" patterns that are
    # frequently absent from affiliation_normalizer aliases.
    inferred_state_university = _infer_us_state_university_label(raw_affiliation)
    if inferred_state_university:
        result = match_affiliation(inferred_state_university)
        if result.status == "matched" and result.canonical_name:
            return _append_non_us_country_suffix([_normalize_institution_label(result.canonical_name)], raw_affiliation)
        return _append_non_us_country_suffix([_normalize_institution_label(inferred_state_university)], raw_affiliation)

    literal_names = _infer_literal_institution_labels(raw_affiliation)
    if literal_names:
        return _append_non_us_country_suffix(literal_names, raw_affiliation)

    company_like_label = _infer_company_like_institution_label(raw_affiliation)
    if company_like_label:
        return _append_non_us_country_suffix([company_like_label], raw_affiliation)

    return []


def _affiliation_match_candidates(affiliation: str) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def add(value: str, *, force: bool = False) -> None:
        normalized = _normalize_institution_label(value)
        if not normalized:
            return
        if not force and not _is_match_worthy_affiliation_candidate(normalized):
            return
        key = normalized.lower()
        if key in seen:
            return
        seen.add(key)
        candidates.append(normalized)

    add(affiliation, force=True)
    # Split only on explicit affiliation delimiters (';' and '|').
    # Do not split on commas: commas are usually intra-affiliation structure
    # (department/institution/address), not reliable affiliation boundaries.
    pieces = [piece.strip() for piece in AFFILIATION_PIECE_SPLIT.split(affiliation) if piece.strip()]
    for piece in pieces:
        add(piece)
        for conjunct_segment in _conjunction_split_candidates(piece):
            add(conjunct_segment)
    return candidates


def _extract_affiliation_record_signals(value: str) -> tuple[list[str], list[str], list[str]]:
    ror_ids: list[str] = []
    grid_ids: list[str] = []
    emails: list[str] = []
    seen_ror: set[str] = set()
    seen_grid: set[str] = set()
    seen_email: set[str] = set()

    def add_ror(raw: str) -> None:
        cleaned = _normalize_ror_signal(raw)
        if not cleaned or cleaned in seen_ror:
            return
        seen_ror.add(cleaned)
        ror_ids.append(cleaned)

    def add_grid(raw: str) -> None:
        cleaned = _normalize_grid_signal(raw)
        if not cleaned or cleaned in seen_grid:
            return
        seen_grid.add(cleaned)
        grid_ids.append(cleaned)

    def add_email(raw: str) -> None:
        cleaned = raw.strip()
        if not cleaned or cleaned in seen_email:
            return
        seen_email.add(cleaned)
        emails.append(cleaned)

    for match in AFFILIATION_ROR_URL_RE.findall(value):
        add_ror(match)
    for match in AFFILIATION_ROR_HOST_RE.findall(value):
        add_ror(match)
    for match in AFFILIATION_ROR_SPACED_URL_RE.findall(value):
        add_ror(match)
    for match in AFFILIATION_ROR_SPACED_HOST_RE.findall(value):
        add_ror(match)
    for match in AFFILIATION_ROR_PREFIX_RE.findall(value):
        add_ror(match)
    for match in AFFILIATION_GRID_RE.findall(value):
        add_grid(match)
    for match in AFFILIATION_EMAIL_RE.findall(value):
        add_email(match)

    return ror_ids, grid_ids, emails


def _normalize_ror_signal(value: str) -> str:
    collapsed = re.sub(r"\s+", "", value.strip().lower())
    if not collapsed:
        return ""
    if collapsed.startswith("ror.org/"):
        collapsed = f"https://{collapsed}"
    if re.fullmatch(r"0[0-9a-z]{8}", collapsed):
        collapsed = f"https://ror.org/{collapsed}"
    if not re.fullmatch(r"https?://(?:www\.)?ror\.org/0[0-9a-z]{8}", collapsed):
        return ""
    collapsed = re.sub(r"^https?://(?:www\.)?", "https://", collapsed)
    return collapsed


def _normalize_grid_signal(value: str) -> str:
    collapsed = re.sub(r"\s+", "", value.strip().lower())
    if not collapsed.startswith("grid."):
        return ""
    match = re.match(r"^grid\.[a-z0-9]+\.[a-z0-9]+", collapsed)
    if match is None:
        return ""
    return match.group(0)


def _grid_signal_candidates(value: str) -> list[str]:
    normalized = _normalize_grid_signal(value)
    if not normalized:
        return []
    candidates: list[str] = [normalized]
    match = re.fullmatch(r"(grid\.[a-z0-9]+\.)([a-z0-9]+)", normalized)
    if match is None:
        return candidates
    prefix = match.group(1)
    suffix = match.group(2)
    if len(suffix) <= 4:
        return candidates
    for width in (2, 1, 3, 4):
        if len(suffix) < width:
            continue
        candidate = f"{prefix}{suffix[:width]}"
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _contains_institution_marker(value: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", normalize_text(value)))
    return bool(tokens & set(INSTITUTION_MARKER_WORDS))


def _looks_like_location_tail(value: str) -> bool:
    normalized = normalize_text(value)
    if not normalized:
        return False
    if _looks_like_geo_only_phrase(normalized):
        return True
    tokens = re.findall(r"[a-z0-9]+", normalized)
    if not tokens:
        return False
    geo_like = 0
    for token in tokens:
        if token in US_STATE_CODES or token in GEO_TOKENS or POSTAL_CODE_TOKEN.fullmatch(token):
            geo_like += 1
    return geo_like >= max(1, len(tokens) // 2)


def _infer_company_like_institution_label(value: str) -> str:
    clauses = [_normalize_institution_label(part) for part in re.split(r"[,;|]+", value) if _normalize_institution_label(part)]
    if not clauses:
        return ""

    first_clause = clauses[0]
    normalized_first = normalize_text(first_clause)
    if not normalized_first:
        return ""
    if UNIT_PREFIX_PATTERN.match(normalized_first):
        return ""
    if _looks_like_geo_only_phrase(normalized_first):
        return ""

    tokens = [normalize_token(token) for token in re.findall(r"[A-Za-z0-9]+", first_clause)]
    tokens = [token for token in tokens if token]
    if len(tokens) < 2 or len(tokens) > 6:
        return ""
    if any(token in LITERAL_INSTITUTION_BLOCKED_LABEL_TOKENS for token in tokens):
        return ""
    if any(token in GENERIC_INSTITUTION_TOKENS for token in tokens):
        return ""

    has_company_hint = any(token in COMPANY_HINT_WORDS for token in tokens)
    tail = ", ".join(clauses[1:])
    if not has_company_hint and not _looks_like_location_tail(tail):
        return ""

    return first_clause


def _conjunction_split_candidates(value: str) -> list[str]:
    # Some AD lines encode multiple institutions in one clause:
    # "... Hospital and Harvard Medical School". Split these so each institution
    # can be matched independently, but only when both sides look institutional.
    normalized_value = _normalize_institution_label(value)
    parts = [_normalize_institution_label(part) for part in AFFILIATION_AND_DELIMITER_SPLIT.split(normalized_value) if part.strip()]
    if len(parts) < 2:
        return []
    marked_parts = [part for part in parts if _contains_institution_marker(part)]
    if len(marked_parts) < 2:
        return []
    return marked_parts


def _is_match_worthy_affiliation_candidate(value: str) -> bool:
    normalized = normalize_text(value)
    if not normalized:
        return False
    if normalized in CONJUNCTION_ONLY_FRAGMENTS:
        return False
    if _looks_like_geo_only_phrase(normalized):
        return False
    tokens = re.findall(r"[a-z0-9]+", normalized)
    if not tokens:
        return False
    if any(token in AFFILIATION_ANCHOR_WORDS for token in tokens):
        return True
    if any(token in ORG_SUFFIX_WORDS for token in tokens):
        return True
    if any(token in UNIT_ONLY_WORDS for token in tokens):
        return False
    if len(tokens) == 1:
        return tokens[0] in SHORT_DISTINCTIVE_TOKENS
    return True


def _is_ambiguous_multi_assignment_narrative(value: str) -> bool:
    # PubMed occasionally emits full author-note prose ("X is with ... Y is with ...")
    # that can mention multiple institutions in one block. Treat these as ambiguous
    # so we do not force a single institution label.
    if len(AFFILIATION_NARRATIVE_WITH_RE.findall(value)) < 2:
        return False
    punctuation_breaks = len(re.findall(r"[.;]", value))
    return punctuation_breaks >= 2


def _looks_like_geo_only_phrase(normalized: str) -> bool:
    tokens = re.findall(r"[a-z0-9]+", normalized)
    if not tokens:
        return False
    geo_like = 0
    for token in tokens:
        if token in US_STATE_CODES or token in GEO_TOKENS or POSTAL_CODE_TOKEN.fullmatch(token):
            geo_like += 1
    if geo_like == len(tokens):
        return True
    if len(tokens) <= 4 and geo_like >= len(tokens) - 1:
        return True
    return False


def _uc_campus_from_text(value: str) -> str:
    return _campus_from_clauses(_affiliation_clauses(value), tuple(UC_CAMPUS_ALIASES.items()))


def _institution_candidates(piece: str, *, uc_campus_hint: str = "") -> list[tuple[int, str, str]]:
    clauses = [clause.strip() for clause in piece.split(",") if clause.strip()]
    candidates: list[tuple[int, str, str]] = []
    for clause in clauses:
        display = _expand_institution_clause(clause, clauses, uc_campus_hint=uc_campus_hint)
        normalized = normalize_text(display)
        if not normalized:
            continue
        key = _institution_key(display)
        if not key or UNIT_PREFIX_PATTERN.match(normalized):
            continue
        score = 0
        if any(hint in normalized for hint in INSTITUTION_HINTS):
            score += 3
        if any(hint in normalized for hint in SECONDARY_INSTITUTION_HINTS):
            score += 1
        if any(word in normalized for word in UNIT_WORDS):
            score -= 2
        if score <= 0:
            continue
        candidates.append((score, key, display))
    return candidates


def _expand_institution_clause(clause: str, clauses: list[str], *, uc_campus_hint: str = "") -> str:
    display = _normalize_institution_label(clause)
    normalized = normalize_text(display)
    if normalized in {"university of california", "university of california system"}:
        campus = _uc_campus_from_clauses(clauses) or uc_campus_hint
        if campus:
            return f"University of California, {campus}"
    return display


def _uc_campus_from_clauses(clauses: list[str]) -> str:
    return _campus_from_clauses(clauses, tuple(UC_CAMPUS_ALIASES.items()))


def _affiliation_clauses(value: str) -> list[str]:
    clauses: list[str] = []
    for piece in AFFILIATION_PIECE_SPLIT.split(value):
        if not piece.strip():
            continue
        clauses.extend(clause.strip() for clause in piece.split(",") if clause.strip())
    return clauses


def _campus_from_clauses(clauses: list[str], campus_aliases: tuple[tuple[str, str], ...]) -> str:
    for clause in clauses:
        normalized_clause = normalize_text(_normalize_institution_label(clause))
        if not normalized_clause:
            continue
        for alias, campus in campus_aliases:
            if _phrase_in_text(alias, normalized_clause):
                return campus
    return ""


def _phrase_in_text(phrase: str, text: str) -> bool:
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text))


def _mentions_university_system(value: str, rule: UniversitySystemRule) -> bool:
    normalized = normalize_text(_normalize_institution_label(value))
    if any(phrase in normalized for phrase in rule.system_phrases):
        return True
    tokens = set(re.findall(r"[a-z0-9]+", normalized))
    return bool(tokens & rule.system_tokens)


def _mentioned_us_university_systems(value: str) -> set[str]:
    labels: set[str] = set()
    for rule in US_UNIVERSITY_SYSTEM_RULES:
        if _mentions_university_system(value, rule):
            labels.add(rule.label)
    return labels


def _infer_us_university_system_label(value: str, *, us_system_context: set[str] | None = None) -> str:
    clauses = _affiliation_clauses(value)
    context_labels = us_system_context or set()
    for rule in US_UNIVERSITY_SYSTEM_RULES:
        if rule.label not in context_labels and not _mentions_university_system(value, rule):
            continue
        campus = _campus_from_clauses(clauses, rule.campus_aliases)
        if campus:
            return f"{rule.label}, {campus}"
    return ""


def _title_case_words(value: str) -> str:
    return " ".join(part.capitalize() for part in value.split())


def _infer_us_state_university_label(value: str) -> str:
    match = STATE_UNIVERSITY_RE.search(value)
    if match is None:
        return ""

    state = _title_case_words(match.group("state"))
    after_state = value[match.end() :]

    campus_match = STATE_UNIVERSITY_AT_CAMPUS_RE.match(after_state)
    if campus_match is not None:
        campus = _normalize_institution_label(campus_match.group("campus") or "")
        if campus:
            return f"University of {state}, {campus}"

    retained_label = _infer_retained_state_university_label(value)
    if retained_label:
        return retained_label

    suffix_segment = _state_university_suffix_segment(after_state)
    if not suffix_segment:
        return f"University of {state}"

    if any(suffix_segment.startswith(prefix) for prefix in STATE_UNIVERSITY_HIGH_CONFIDENCE_SUFFIXES):
        return f"University of {state}"

    campus = _state_university_campus_from_suffix(state.lower(), suffix_segment)
    if campus:
        return f"University of {state}, {campus}"

    # Keep precision-first behavior: do not infer for ambiguous suffixes
    # such as "Project Malawi" or broad partner-program phrases.
    return ""


def _state_university_suffix_segment(after_state: str) -> str:
    prefix = re.split(r"[,;|.]", after_state, maxsplit=1)[0]
    normalized = normalize_text(_normalize_institution_label(prefix))
    if normalized.startswith("-"):
        normalized = normalized[1:].strip()
    if normalized.startswith("in "):
        normalized = normalized[3:].strip()
    return normalized


def _state_university_base_label(value: str) -> str:
    match = STATE_UNIVERSITY_RE.search(value)
    if match is None:
        return ""
    state = _title_case_words(match.group("state"))
    return f"University of {state}"


def _infer_retained_state_university_label(value: str) -> str:
    match = STATE_UNIVERSITY_RE.search(value)
    if match is None:
        return ""
    state = _title_case_words(match.group("state"))
    after_state = value[match.end() :]
    suffix_segment = _state_university_suffix_segment(after_state)
    if not suffix_segment:
        return ""
    for prefix, suffix_label in STATE_UNIVERSITY_RETAINED_SUFFIX_LABELS.items():
        if suffix_segment.startswith(prefix):
            return f"University of {state} {suffix_label}"
    return ""


def _state_university_campus_from_suffix(state_key: str, suffix_segment: str) -> str:
    aliases = STATE_UNIVERSITY_CAMPUS_SUFFIX_ALIASES.get(state_key, ())
    for alias, campus in aliases:
        if _phrase_in_text(alias, suffix_segment):
            return campus
    return ""


def _infer_literal_institution_labels(value: str) -> list[str]:
    normalized_value = normalize_text(_normalize_institution_label(value))
    labels: list[str] = []
    seen: set[str] = set()

    def add(label: str) -> None:
        normalized = _normalize_literal_institution_label(label)
        if not _is_literal_institution_candidate(normalized):
            return
        key = _institution_key(normalized) or normalize_token(normalized)
        if not key or key in seen:
            return
        seen.add(key)
        labels.append(normalized)

    # Always accept explicit allowlist phrases when present as contiguous text.
    for label in LITERAL_INSTITUTION_ALLOWLIST:
        if _phrase_in_text(normalize_text(label), normalized_value):
            add(label)

    for match in LITERAL_INSTITUTION_RE.finditer(value):
        candidate = match.group("label")
        if _literal_context_blocked(value[match.end() :]):
            continue
        add(candidate)
    for match in LITERAL_UNIVERSITY_OF_RE.finditer(value):
        candidate = match.group("label")
        if _literal_context_blocked(value[match.end() :]):
            continue
        add(candidate)

    return labels


def _normalize_literal_institution_label(value: str) -> str:
    normalized = _normalize_institution_label(value)
    normalized = re.sub(r"^(?i:the)\s+", "", normalized).strip()
    return normalized


def _is_literal_institution_candidate(value: str) -> bool:
    normalized = normalize_text(value)
    if not normalized:
        return False
    tokens = set(re.findall(r"[a-z0-9]+", normalized))
    if tokens & LITERAL_INSTITUTION_BLOCKED_LABEL_TOKENS:
        return False
    if UNIT_PREFIX_PATTERN.match(normalized):
        return False
    if _looks_like_geo_only_phrase(normalized):
        return False
    has_institution_marker = any(marker in normalized for marker in INSTITUTION_MARKER_WORDS)
    has_org_suffix = bool(tokens & ORG_SUFFIX_WORDS)
    if not has_institution_marker and not has_org_suffix:
        return False
    if has_org_suffix and all(token in ORG_SUFFIX_WORDS for token in tokens):
        return False
    if normalized in {
        "university",
        "college",
        "state university",
        "medical center",
        "research institute",
        "school of public health",
    }:
        return False
    return True


def _literal_context_blocked(tail: str) -> bool:
    normalized_tail = normalize_text(_normalize_institution_label(tail))
    if not normalized_tail:
        return False
    return any(normalized_tail.startswith(prefix) for prefix in LITERAL_INSTITUTION_BLOCKED_CONTEXT_PREFIXES)


def _institution_key(value: str) -> str:
    normalized = normalize_text(value)
    normalized = AMPERSAND.sub(" and ", normalized)
    normalized = APOSTROPHE_VARIANTS.sub("'", normalized)
    return normalize_token(normalized)


def _institution_distinctive_tokens(value: str) -> set[str]:
    normalized = normalize_text(value)
    normalized = AMPERSAND.sub(" and ", normalized)
    normalized = APOSTROPHE_VARIANTS.sub("'", normalized)
    raw_tokens = [token for token in re.split(r"[^a-z0-9]+", normalized) if token]
    distinctive: set[str] = set()
    for token in raw_tokens:
        if token in GENERIC_INSTITUTION_TOKENS:
            continue
        if token.isdigit():
            continue
        if len(token) < 3 and token not in SHORT_DISTINCTIVE_TOKENS:
            continue
        distinctive.add(token)
    return distinctive


def _has_distinctive_institution_overlap(left: str, right: str) -> bool:
    left_tokens = _institution_distinctive_tokens(left)
    right_tokens = _institution_distinctive_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    return bool(left_tokens & right_tokens)


def _clean_clause_label(clause: str) -> str:
    return TRAILING_PUNCT.sub("", " ".join(clause.split()))


def _normalize_texas_a_and_m_label(value: str) -> str:
    return re.sub(r"(?i)\btexas\s+a\s+and\s+m\b", "Texas A&M", value)


def _normalize_institution_label(clause: str) -> str:
    cleaned = APOSTROPHE_VARIANTS.sub("'", clause)
    cleaned = AMPERSAND.sub(" and ", cleaned)
    cleaned = re.sub(r"(?<=[A-Za-z])grid\.(?=\s+[A-Z])", " ", cleaned, flags=re.IGNORECASE)
    cleaned = _normalize_texas_a_and_m_label(cleaned)
    return _clean_clause_label(cleaned)


def select_computed_author_seeds(
    citations: list[Citation],
    target: TargetName,
    *,
    target_orcid: str,
    qvr_pmids: set[str],
    orcid_work_pmids: set[str],
    limit: int = 3,
) -> list[tuple[Citation, Author]]:
    """Choose submitted papers with a uniquely attributable byline entry."""
    candidates: list[tuple[Citation, Author]] = []
    for citation in citations:
        if citation.byline_conflict:
            continue
        matches = [(author, match_author(author, target, target_orcid)[1]) for author in citation.authors]
        attributed = [author for author, method in matches if method == "orcid"]
        if not attributed and not any(method == "initials" for _, method in matches):
            attributed = [author for author, method in matches if method == "given"]
        if len(attributed) == 1 and attributed[0].last_name and (attributed[0].initials or attributed[0].fore_name):
            candidates.append((citation, attributed[0]))

    def has_byline_orcid(author: Author) -> bool:
        return bool(target_orcid and normalize_orcid(author.orcid) == target_orcid)

    def priority(candidate: tuple[Citation, Author]) -> tuple[bool, bool, bool, bool]:
        citation, author = candidate
        qvr = citation.pmid in qvr_pmids
        orcid_work = citation.pmid in orcid_work_pmids
        return qvr and orcid_work, qvr, has_byline_orcid(author), orcid_work

    if any(citation.pmid in qvr_pmids for citation, _ in candidates):
        candidates = [
            (citation, author) for citation, author in candidates
            if citation.pmid in qvr_pmids or has_byline_orcid(author) or citation.pmid in orcid_work_pmids
        ]
    if not candidates or limit < 1:
        return []

    def name_key(author: Author) -> tuple[str, tuple[str, ...]]:
        return normalize_token(author.last_name), tuple(_normalized_name_tokens(author.fore_name.split()))

    def institutions(author: Author) -> set[str]:
        return set(_author_fingerprint(author).split("|")) - {"no-affiliation"}

    institutions_by_pmid = {citation.pmid: institutions(author) for citation, author in candidates}
    first = max(candidates, key=lambda candidate: (
        priority(candidate), candidate[0].print_year or 0, _pmid_sort_key(candidate[0].pmid),
    ))
    chosen = [first]
    candidates.remove(first)
    seen_names = {name_key(first[1])}
    seen_institutions = set(institutions_by_pmid[first[0].pmid])
    seen_years = [first[0].print_year] if first[0].print_year is not None else []

    def diversity(candidate: tuple[Citation, Author]) -> tuple[
        bool, bool, int, tuple[bool, bool, bool, bool], tuple[int, int | str]
    ]:
        citation, author = candidate
        print_year = citation.print_year
        year_gap = min((abs(print_year - year) for year in seen_years), default=0) if print_year is not None else 0
        return (
            name_key(author) not in seen_names,
            bool(institutions_by_pmid[citation.pmid] - seen_institutions),
            year_gap,
            priority(candidate),
            _pmid_sort_key(citation.pmid),
        )

    while candidates and len(chosen) < limit:
        next_seed = max(candidates, key=diversity)
        candidates.remove(next_seed)
        citation, author = next_seed
        chosen.append(next_seed)
        seen_names.add(name_key(author))
        seen_institutions.update(institutions_by_pmid[citation.pmid])
        if citation.print_year is not None:
            seen_years.append(citation.print_year)

    return chosen


def build_clusters(
    citations: list[Citation],
    target: TargetName,
    target_orcid: str = "",
    *,
    verified_aliases: tuple[TargetName, ...] = (),
) -> tuple[list[Cluster], list[AuthorMatch]]:
    perf_enabled = perf_logging_enabled()
    started_at = time.perf_counter() if perf_enabled else 0.0
    match_author_seconds = 0.0
    fingerprint_seconds = 0.0
    merge_seconds = 0.0
    cluster_render_seconds = 0.0
    author_count = 0

    cluster_mentions: dict[str, list[AuthorMatch]] = defaultdict(list)
    matches: list[AuthorMatch] = []

    for citation in citations:
        citation_matches: list[AuthorMatch] = []
        for author in citation.authors:
            author_count += 1
            stage_started_at = time.perf_counter() if perf_enabled else 0.0
            matched, method = match_author(author, target, target_orcid=target_orcid)
            verified_alias = not matched and any(
                match_author(author, alias, target_orcid) == (True, "given") for alias in verified_aliases
            )
            if verified_alias:
                matched, method = True, "given"
            if perf_enabled:
                match_author_seconds += time.perf_counter() - stage_started_at
            if not matched or method is None:
                continue

            author_orcid = normalize_orcid(author.orcid)
            if method == "orcid" and author_orcid:
                cluster_id = f"orcid:{author_orcid}"
            else:
                stage_started_at = time.perf_counter() if perf_enabled else 0.0
                aff_key = affiliation_blocks_fingerprint(
                    _author_record_affiliation_blocks(author),
                    fallback_affiliation=author.affiliation or "",
                )
                if perf_enabled:
                    fingerprint_seconds += time.perf_counter() - stage_started_at
                name_key = ".".join(_normalized_name_tokens(author.fore_name.split())) or normalize_token(author.initials)
                if author_orcid:
                    name_key = f"{name_key}:{author_orcid}"
                cluster_id = f"{normalize_token(author.last_name)}|{name_key}|{aff_key}"
                if aff_key == "no-affiliation":
                    # Keep no-affiliation candidates independent so users can include/exclude per citation.
                    cluster_id = f"{cluster_id}|pmid:{citation.pmid}"

            citation_matches.append(
                AuthorMatch(
                    pmid=citation.pmid,
                    position=author.position,
                    method=method,
                    author=author,
                    cluster_id=cluster_id,
                    verified_alias=verified_alias,
                )
            )

        if target_orcid:
            orcid_matches = [match for match in citation_matches if match.method == "orcid"]
            if orcid_matches:
                citation_matches = orcid_matches

        for match in citation_matches:
            matches.append(match)
            cluster_mentions[match.cluster_id].append(match)

    stage_started_at = time.perf_counter() if perf_enabled else 0.0
    cluster_mentions, merged_cluster_id_map = _merge_subset_affiliation_clusters(cluster_mentions)
    if perf_enabled:
        merge_seconds = time.perf_counter() - stage_started_at
    for match in matches:
        match.cluster_id = merged_cluster_id_map.get(match.cluster_id, match.cluster_id)

    stage_started_at = time.perf_counter() if perf_enabled else 0.0
    clusters: list[Cluster] = []
    for cluster_id, cluster_matches in cluster_mentions.items():
        years = sorted(
            {
                citation.print_year
                for citation in citations
                for cm in cluster_matches
                if citation.pmid == cm.pmid and citation.print_year is not None
            }
        )
        affiliations = _cluster_affiliation_labels(cluster_matches)
        exemplar = cluster_matches[0].author
        label = f"{exemplar.last_name}, {exemplar.fore_name or exemplar.initials}"
        clusters.append(
            Cluster(
                cluster_id=cluster_id,
                label=label,
                mention_count=len(cluster_matches),
                years=years,
                affiliations=affiliations or ["(no affiliation listed)"],
            )
        )
    if perf_enabled:
        cluster_render_seconds = time.perf_counter() - stage_started_at

    clusters.sort(key=lambda c: c.mention_count, reverse=True)

    if perf_enabled:
        logger.info(
            (
                "perf build_clusters citations=%d authors=%d matches=%d clusters=%d "
                "match_author_seconds=%.3f fingerprint_seconds=%.3f merge_seconds=%.3f "
                "cluster_render_seconds=%.3f total_seconds=%.3f"
            ),
            len(citations),
            author_count,
            len(matches),
            len(clusters),
            match_author_seconds,
            fingerprint_seconds,
            merge_seconds,
            cluster_render_seconds,
            time.perf_counter() - started_at,
        )
    return clusters, matches


def _merge_subset_affiliation_clusters(
    cluster_mentions: dict[str, list[AuthorMatch]],
) -> tuple[dict[str, list[AuthorMatch]], dict[str, str]]:
    mention_counts = {cluster_id: len(matches) for cluster_id, matches in cluster_mentions.items()}

    by_name_key: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
    for cluster_id in cluster_mentions:
        parsed = _parse_name_affiliation_cluster_id(cluster_id)
        if parsed is None:
            continue
        name_key, affiliation_keys = parsed
        if not affiliation_keys:
            continue
        by_name_key[name_key].append((cluster_id, affiliation_keys))

    merge_to: dict[str, str] = {}
    for candidates in by_name_key.values():
        for cluster_id, affiliation_keys in candidates:
            supersets = [
                (other_id, other_keys)
                for other_id, other_keys in candidates
                if cluster_id != other_id and affiliation_keys < other_keys and mention_counts.get(other_id, 0) >= mention_counts.get(cluster_id, 0)
            ]
            if not supersets:
                continue
            supersets.sort(
                key=lambda item: (mention_counts.get(item[0], 0), len(item[1]), item[0]),
                reverse=True,
            )
            merge_to[cluster_id] = supersets[0][0]

    if not merge_to:
        identity_map = {cluster_id: cluster_id for cluster_id in cluster_mentions}
        return cluster_mentions, identity_map

    def canonical_cluster_id(cluster_id: str) -> str:
        current = cluster_id
        seen: set[str] = set()
        while current in merge_to and current not in seen:
            seen.add(current)
            current = merge_to[current]
        return current

    merged: dict[str, list[AuthorMatch]] = defaultdict(list)
    canonical_map: dict[str, str] = {}
    for cluster_id, items in cluster_mentions.items():
        canonical = canonical_cluster_id(cluster_id)
        canonical_map[cluster_id] = canonical
        merged[canonical].extend(items)
    return merged, canonical_map


def _parse_name_affiliation_cluster_id(cluster_id: str) -> tuple[str, set[str]] | None:
    if cluster_id.startswith("orcid:"):
        return None
    parts = cluster_id.split("|")
    if len(parts) < 3:
        return None
    if parts[-1].startswith("pmid:"):
        # Keep no-affiliation per-PMID clusters independent by design.
        return None
    name_key = "|".join(parts[:2])
    affiliation_keys = {part for part in parts[2:] if part}
    return name_key, affiliation_keys


def _cluster_affiliation_labels(matches: list[AuthorMatch]) -> list[str]:
    seen: set[str] = set()
    labels: dict[str, str] = {}
    for match in matches:
        affiliation_blocks = _author_record_affiliation_blocks(match.author)
        us_system_context: set[str] = set()
        for block in affiliation_blocks:
            us_system_context.update(_mentioned_us_university_systems(block))
        for raw_affiliation in affiliation_blocks:
            names = _extract_institution_names(raw_affiliation, us_system_context=us_system_context)
            for name in names:
                key = _institution_key(name)
                if not key:
                    key = normalize_token(name)
                if not key or key in seen:
                    continue
                seen.add(key)
                labels[key] = _normalize_institution_label(name)
    return sorted(labels.values(), key=str.lower)


def citation_in_window(citation: Citation, start_year: int | None, end_year: int | None) -> bool:
    if start_year is None or end_year is None:
        return True
    if citation.print_year is None:
        return False
    return start_year <= citation.print_year <= end_year


@dataclass(slots=True)
class AnalysisResult:
    rows: list[ReportRow]
    uncertain_indices: list[int]


def _pmid_sort_key(value: str) -> tuple[int, int | str]:
    if value.isdigit():
        return (0, int(value))
    return (1, value)


def _normalize_doi_for_match(value: str | None) -> str:
    if value is None:
        return ""
    return value.strip().lower()


def _superseded_preprint_targets(citations: list[Citation]) -> dict[str, list[str]]:
    by_pmid = {citation.pmid: citation for citation in citations}
    non_preprint_by_doi: dict[str, set[str]] = defaultdict(set)
    reverse_update_links: dict[str, set[str]] = defaultdict(set)

    for citation in citations:
        if not is_preprint_article(citation):
            doi = _normalize_doi_for_match(citation.doi)
            if doi:
                non_preprint_by_doi[doi].add(citation.pmid)
        if is_preprint_article(citation):
            continue
        for prior_pmid in citation.update_of_pmids:
            reverse_update_links[prior_pmid].add(citation.pmid)

    superseded: dict[str, list[str]] = {}
    for citation in citations:
        if not is_preprint_article(citation):
            continue
        targets: set[str] = set()
        for updated_pmid in citation.update_in_pmids:
            linked = by_pmid.get(updated_pmid)
            if linked is not None and is_preprint_article(linked):
                continue
            targets.add(updated_pmid)
        targets.update(reverse_update_links.get(citation.pmid, set()))

        doi = _normalize_doi_for_match(citation.doi)
        if doi:
            targets.update(non_preprint_by_doi.get(doi, set()))

        targets.discard(citation.pmid)
        if not targets:
            continue
        superseded[citation.pmid] = sorted(targets, key=_pmid_sort_key)

    return superseded


def has_confident_definitive_match(
    citation: Citation, positions: set[int], *, orcid_confirmed: bool
) -> bool:
    """Check whether definitive citation evidence supports a consistent author-role count."""
    if len(positions) != 1 or not (orcid_confirmed or "qvr" in citation.source_tags):
        return False

    return not unresolved_author_role(citation, positions)


def unresolved_author_role(citation: Citation, positions: set[int]) -> str:
    if citation.byline_conflict:
        return "PubMed and PMC bylines differ; verify author position and role"
    if positions & citation.role_review_positions:
        return "Shared authorship evidence is ambiguous; verify the author role"
    if citation.source_for_roles == "pubmed" and len(citation.authors) >= 3:
        undocumented = positions - citation.co_first_positions - citation.co_senior_positions
        if undocumented:
            # Collective authors can leave gaps in the stored positions.
            personal_byline = sorted(author.position for author in citation.authors)
            if undocumented & {personal_byline[1], personal_byline[-2]}:
                return "Second or next-to-last on a PubMed-only byline. Check for shared authorship."
    return ""


def _coauthor_key(author: Author) -> str:
    orcid = normalize_orcid(author.orcid)
    if orcid:
        return f"orcid:{orcid}"
    given = _normalized_name_tokens(author.fore_name.split())
    if given and len(given[0]) > 1 and author.last_name:
        return f"{normalize_token(author.last_name)}, {' '.join(given)}"
    return ""


def _author_fingerprint(author: Author) -> str:
    return affiliation_blocks_fingerprint(_author_record_affiliation_blocks(author))


@dataclass(slots=True)
class _VerifiedBylines:
    coauthor_pmids: dict[str, set[str]]
    institution_years: dict[str, set[tuple[str, int]]]

    @classmethod
    def from_citations(
        cls,
        citations: list[Citation],
        by_pmid: dict[str, list[AuthorMatch]],
        orcid_works: dict[str, list[str]],
    ) -> _VerifiedBylines:
        coauthor_pmids: dict[str, set[str]] = defaultdict(set)
        institution_years: dict[str, set[tuple[str, int]]] = defaultdict(set)
        seen_dois: set[str] = set()
        for citation in citations:
            matches = by_pmid.get(citation.pmid, [])
            if citation.byline_conflict or len(matches) != 1 or is_preprint_article(citation):
                continue
            match = matches[0]
            if match.method != "orcid" and not (
                match.method == "given" and ("qvr" in citation.source_tags or orcid_works.get(citation.pmid))
            ):
                continue
            doi = _normalize_doi_for_match(citation.doi)
            if doi:
                if doi in seen_dois:
                    continue
                seen_dois.add(doi)
            for author in citation.authors:
                if author.position != match.position and (key := _coauthor_key(author)):
                    coauthor_pmids[key].add(citation.pmid)
            affiliation = _author_fingerprint(match.author)
            if affiliation != "no-affiliation" and citation.print_year is not None:
                for institution in affiliation.split("|"):
                    institution_years[institution].add((citation.pmid, citation.print_year))
        return cls(coauthor_pmids, institution_years)

    def evidence(self, citation: Citation, match: AuthorMatch) -> tuple[int, bool, list[str], set[str]]:
        evidence: list[str] = []
        supporting_pmids: set[str] = set()
        recurring: dict[str, str] = {}
        for author in citation.authors:
            if author.position == match.position:
                continue
            key = _coauthor_key(author)
            observed = self.coauthor_pmids.get(key, set()) - {citation.pmid}
            if len(observed) >= 2:
                recurring[key] = f"{author.fore_name} {author.last_name}".strip()
                supporting_pmids.update(observed)
        if recurring:
            evidence.append("Recurring coauthors on verified papers: " + ", ".join(list(recurring.values())[:4]))

        nearby_papers = {
            (pmid, year)
            for institution in _author_fingerprint(match.author).split("|")
            for pmid, year in self.institution_years.get(institution, ())
            if pmid != citation.pmid and citation.print_year is not None and abs(year - citation.print_year) <= 3
        }
        if nearby_papers:
            years = ", ".join(map(str, sorted({year for _, year in nearby_papers})))
            evidence.append(f"Author affiliation seen on verified papers in {years}: {match.author.affiliation}")
            supporting_pmids.update(pmid for pmid, _ in nearby_papers)
        if match.verified_alias:
            evidence.append("Name variant verified by the investigator’s byline ORCID")
        supported = len(recurring) >= 2 and bool(nearby_papers)
        rank = min(len(recurring), 2) + bool(nearby_papers) + match.verified_alias
        return rank, supported, evidence, supporting_pmids


def analyze_citations(
    citations: list[Citation],
    matches: list[AuthorMatch],
    selected_cluster_ids: set[str],
    start_year: int | None,
    end_year: int | None,
    forced_include_pmids: set[str] | None = None,
    excluded_pmids: set[str] | None = None,
    orcid_identifier_matches: dict[str, list[str]] | None = None,
    *,
    identity_matches: list[AuthorMatch] | None = None,
) -> AnalysisResult:
    perf_enabled = perf_logging_enabled()
    started_at = time.perf_counter() if perf_enabled else 0.0

    if forced_include_pmids is None:
        forced_include_pmids = set()
    if excluded_pmids is None:
        excluded_pmids = set()
    by_pmid: dict[str, list[AuthorMatch]] = defaultdict(list)
    for match in matches:
        by_pmid[match.pmid].append(match)
    identity_by_pmid = by_pmid
    if identity_matches is not None:
        identity_by_pmid = defaultdict(list)
        for match in identity_matches:
            identity_by_pmid[match.pmid].append(match)
    orcid_works = orcid_identifier_matches or {}
    verified_bylines = _VerifiedBylines.from_citations(citations, identity_by_pmid, orcid_works)

    rows: list[ReportRow] = []
    uncertain_indices: list[int] = []
    superseded_preprints = _superseded_preprint_targets(citations)

    for citation in citations:
        force_included = citation.pmid in forced_include_pmids
        if citation.pmid in excluded_pmids and not force_included:
            continue
        if not citation_in_window(citation, start_year, end_year) and not force_included:
            continue

        eligible_mentions = by_pmid.get(citation.pmid, [])
        matched_mentions = identity_by_pmid.get(citation.pmid, [])
        selected_mentions = [m for m in eligible_mentions if m.cluster_id in selected_cluster_ids]
        if not selected_mentions and not force_included:
            continue
        # Forced-excluded citations can be explicitly restored at step 1.
        if force_included:
            selected_mentions = matched_mentions

        reasons: list[str] = []
        if force_included and not selected_mentions:
            reasons.append("Could not match the investigator on the restored byline")

        has_author_orcid = any(m.method == "orcid" for m in selected_mentions)
        work_from_orcid = bool(orcid_works.get(citation.pmid))
        has_work_orcid = work_from_orcid
        if "orcid_works" in citation.source_tags:
            has_work_orcid = (
                has_work_orcid and len(matched_mentions) == 1 and matched_mentions[0].method == "given"
            )
        positions = {match.position for match in matched_mentions}
        review_positions = positions if len(positions) > 1 else set()
        work_confirmed = has_work_orcid or "qvr" in citation.source_tags
        if citation.byline_conflict:
            work_confirmed = work_confirmed and any(match.method == "given" for match in selected_mentions)
        confirmed_identity = len(positions) == 1 and (has_author_orcid or work_confirmed)
        if review_positions:
            reasons.append("multiple matching authors with same/similar name")

        if any(m.method == "initials" for m in selected_mentions) and not confirmed_identity:
            reasons.append("matched by initials fallback")
        evidence_by_position = {
            match.position: verified_bylines.evidence(citation, match)
            for match in (matched_mentions if review_positions else selected_mentions)
        }
        supported = any(item[1] for item in evidence_by_position.values())
        if citation.source_tags == {"pubmed_search"} and not (
            has_author_orcid or (supported and not reasons and not citation.byline_conflict)
        ):
            reasons.append("PubMed search match needs author verification")
        first_position = citation.first_author_position
        last_position = citation.last_author_position
        selected_positions = {m.position for m in selected_mentions}
        first_positions = {first_position} | citation.co_first_positions
        senior_positions = {last_position} | citation.co_senior_positions
        role_issue = (
            unresolved_author_role(citation, review_positions or selected_positions)
            if selected_positions else "The investigator's author role is unresolved"
        )
        if role_issue and not confirmed_identity and selected_mentions and all(
            not _author_record_affiliation_blocks(match.author) for match in selected_mentions
        ):
            reasons.append("No affiliation listed for matched author")
        identity_review = bool(reasons) or (citation.byline_conflict and not confirmed_identity)
        if role_issue:
            reasons.append(role_issue)

        counted_first = not role_issue and bool(first_positions & selected_positions)
        counted_senior = not role_issue and bool(senior_positions & selected_positions)
        preprint_article = is_preprint_article(citation)
        review_article = is_review_article(citation)
        counted_review_senior = review_article and counted_senior
        superseded_by = list(superseded_preprints.get(citation.pmid, []))
        superseded_preprint = preprint_article and bool(superseded_by)

        row = ReportRow(
            citation=citation,
            counted_overall=not (review_article or preprint_article),
            counted_first=counted_first,
            counted_senior=counted_senior,
            counted_review_senior=counted_review_senior,
            is_review=review_article,
            is_preprint=preprint_article,
            uncertainty_reasons=reasons,
            include=not identity_review and not superseded_preprint,
            role_unresolved=bool(role_issue),
            forced_include=force_included,
            matched_positions=set(selected_positions),
            preprint_superseded_by=superseded_by,
            identity_review=identity_review,
            review_positions=review_positions,
            identity_support=(
                6 * has_author_orcid + 3 * ("qvr" in citation.source_tags or work_from_orcid)
                + max((item[0] for item in evidence_by_position.values()), default=0)
            ),
            identity_evidence=[
                f"Byline position {position}: {message}" if review_positions else message
                for position, (_, _, evidence, _) in evidence_by_position.items() for message in evidence
            ],
            identity_evidence_pmids=sorted({
                pmid for _, _, _, pmids in evidence_by_position.values() for pmid in pmids
            }, key=_pmid_sort_key)[:4],
        )
        rows.append(row)
        if reasons:
            uncertain_indices.append(len(rows) - 1)

    rows.sort(
        key=lambda r: (
            r.citation.print_year is None,
            -(r.citation.print_year or 0),
            r.citation.journal.lower(),
        )
    )
    # Recompute after sorting so review indices map to the rendered row order.
    uncertain_indices = [idx for idx, row in enumerate(rows) if row.uncertainty_reasons]

    if perf_enabled:
        logger.info(
            (
                "perf analyze_citations citations=%d matches=%d selected_clusters=%d "
                "rows=%d uncertain_rows=%d total_seconds=%.3f"
            ),
            len(citations),
            len(matches),
            len(selected_cluster_ids),
            len(rows),
            len(uncertain_indices),
            time.perf_counter() - started_at,
        )

    return AnalysisResult(rows=rows, uncertain_indices=uncertain_indices)


def publication_breakdown(rows: list[ReportRow]) -> list[dict[str, str | int]]:
    included = [row for row in rows if row.include and not row.is_preprint]
    groups = (
        ("Original articles", [row for row in included if row.counted_overall]),
        ("Reviews", [row for row in included if row.is_review]),
    )
    breakdown: list[dict[str, str | int]] = []
    for label, group in groups:
        first_senior = sum(not row.role_unresolved and (row.counted_first or row.counted_senior) for row in group)
        unresolved = sum(row.role_unresolved for row in group)
        breakdown.append({
            "label": label,
            "total": len(group),
            "first_senior": first_senior,
            "middle": len(group) - first_senior - unresolved,
            "unresolved": unresolved,
        })
    return breakdown


def format_summary(
    rows: list[ReportRow],
    start_year: int | None,
    end_year: int | None,
) -> str:
    window_label = f"{start_year}-{end_year}" if start_year is not None and end_year is not None else "all years"
    included = [r for r in rows if r.include]
    overall_included = [r for r in included if r.counted_overall]
    total = len(overall_included)
    first_senior = [r for r in overall_included if not r.role_unresolved and (r.counted_first or r.counted_senior)]
    review_senior_total = sum(1 for r in included if r.counted_review_senior and not r.role_unresolved)
    preprint_total = sum(1 for r in included if r.is_preprint)
    detail = _first_senior_detail(first_senior)
    summary = (
        f"Peer-reviewed Publications ({window_label}): {total} total, "
        f"{len(first_senior)} 1st/Sr author"
    )
    if detail:
        summary += f" ({detail})"
    summary += "."
    additional_counts = []
    if review_senior_total:
        additional_counts.append(f"{review_senior_total} review(s) as Sr author")
    if preprint_total:
        additional_counts.append(f"{preprint_total} preprint(s)")
    if additional_counts:
        summary += f" In addition, {' and '.join(additional_counts)}."
    return summary


# PubMed ISO abbreviations for journals shown individually in the summary detail.
# All other 1st/Sr author publications are rolled up as "N other".
_HIGH_PROFILE_JOURNALS: frozenset[str] = frozenset({
    # Top-tier generalists
    "Nature",
    "Science",
    "Cell",
    "N Engl J Med",
    "Lancet",
    "JAMA",
    "Nat Med",
    "Nat Immunol",
    "Nat Biotechnol",
    "Nat Genet",
    "Nat Cell Biol",
    "Cell Host Microbe",
    "Cell Rep",
    "Nat Commun",
    "Sci Transl Med",
    "Sci Immunol",
    "Proc Natl Acad Sci U S A",
    # High-profile immunology-specific
    "Immunity",
    "J Exp Med",
    "J Clin Invest",
    "J Immunol",
})

_HIGH_PROFILE_JOURNALS_LOWER: frozenset[str] = frozenset(j.lower() for j in _HIGH_PROFILE_JOURNALS)

_JOURNAL_DISPLAY_NAMES: dict[str, str] = {
    "Proc Natl Acad Sci U S A": "PNAS",
}
_JOURNAL_DISPLAY_NAMES_LOWER: dict[str, str] = {k.lower(): v for k, v in _JOURNAL_DISPLAY_NAMES.items()}


def _is_high_profile(journal: str) -> bool:
    return journal.lower() in _HIGH_PROFILE_JOURNALS_LOWER


def _journal_display_name(journal: str) -> str:
    return _JOURNAL_DISPLAY_NAMES_LOWER.get(journal.lower(), journal)


def _first_senior_detail(rows: list[ReportRow]) -> str:
    grouped: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        year = row.citation.print_year
        if year is not None:
            grouped[row.citation.journal].append(year)
        else:
            grouped[row.citation.journal].append(-1)

    parts: list[str] = []
    other_count = 0
    # Sort by descending count then journal name for deterministic output.
    for journal, years in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0].lower())):
        if not _is_high_profile(journal):
            other_count += len(years)
            continue

        count = len(years)
        year_counts: dict[int, int] = defaultdict(int)
        unknown_year_count = 0
        for year in years:
            if year >= 0:
                year_counts[year] += 1
            else:
                unknown_year_count += 1

        year_tokens: list[str] = []
        for year in sorted(year_counts):
            year_count = year_counts[year]
            if year_count > 1:
                year_tokens.append(f"{year_count}x{year}")
            else:
                year_tokens.append(str(year))
        if unknown_year_count > 0:
            if unknown_year_count > 1:
                year_tokens.append(f"{unknown_year_count}xn/a")
            else:
                year_tokens.append("n/a")

        display = _journal_display_name(journal)
        if year_tokens:
            year_text = ", ".join(year_tokens)
            parts.append(f"{count} {display} {year_text}")
        else:
            parts.append(f"{count} {display}")

    if other_count:
        parts.append(f"{other_count} other")

    return "; ".join(parts)
