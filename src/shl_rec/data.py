"""Catalog loading and cleaning.

The raw CSV is a scraped snapshot with messy fields: "Yes"/"No" flags, lengths like
"Untimed, approx. 25" or empty, and comma-trailing lists. Everything is parsed once
here into a typed `Assessment`, so the rest of the code never handles raw strings.
That's what caused the v1 bugs: remote/adaptive always came back "No", and an empty
length crashed the API.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

TEST_TYPE_NAMES: dict[str, str] = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behaviour",
    "S": "Simulations",
}

_TRUE_VALUES = {"yes", "y", "true", "1"}
_INT_RE = re.compile(r"\d+")


def parse_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUE_VALUES


def parse_duration(value: str | None) -> int | None:
    """Return the length in minutes, or None if unknown.

    "30" -> 30, "Untimed, approx. 25" -> 25, "" / "Variable" -> None.
    """
    match = _INT_RE.search(value or "")
    return int(match.group()) if match else None


def parse_list(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").split(",") if part.strip())


@dataclass(frozen=True, slots=True)
class Assessment:
    id: str
    name: str
    url: str
    description: str
    remote_testing: bool
    adaptive_irt: bool
    test_types: tuple[str, ...]
    job_levels: tuple[str, ...]
    languages: tuple[str, ...]
    duration_minutes: int | None
    duration_raw: str

    @property
    def archived_url(self) -> str:
        """The Wayback Machine copy of this assessment's original page.

        SHL retired its per-assessment pages (the old URLs now redirect to generic
        category pages), but the Internet Archive kept them. Asking for the capture
        nearest a date before the redesign avoids landing on a post-redesign redirect.
        """
        return f"https://web.archive.org/web/20250101000000/{self.url}"

    @property
    def test_type_names(self) -> list[str]:
        return [TEST_TYPE_NAMES.get(code, code) for code in self.test_types]

    def to_document(self) -> str:
        """Text that gets embedded and keyword-indexed.

        The language list is left out on purpose: it can run to 30+ entries, adds
        no meaning, and used to eat into MiniLM's 256-token limit, pushing out the
        content that matters. Languages are still kept as metadata.
        """
        parts = [
            f"Assessment: {self.name}",
            f"Description: {self.description}",
            f"Test type: {', '.join(self.test_type_names)}",
        ]
        if self.job_levels:
            parts.append(f"Job levels: {', '.join(self.job_levels)}")
        if self.duration_minutes is not None:
            parts.append(f"Duration: {self.duration_minutes} minutes")
        return "\n".join(parts)


def load_catalog(path: str | Path) -> list[Assessment]:
    """Load and clean the catalog CSV. Raises ValueError on duplicate IDs."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    catalog: list[Assessment] = []
    seen: set[str] = set()
    for row in rows:
        aid = row["id"].strip()
        if aid in seen:
            raise ValueError(f"Duplicate assessment id {aid!r} in {path}")
        seen.add(aid)
        length = (row.get("Assessment Length") or "").strip()
        catalog.append(
            Assessment(
                id=aid,
                name=row["Individual Test Solutions"].strip(),
                url=row["URL"].strip(),
                description=(row.get("Description") or "").strip(),
                remote_testing=parse_bool(row.get("Remote Testing (y/n)")),
                adaptive_irt=parse_bool(row.get("Adaptive/IRT (y/n)")),
                test_types=tuple((row.get("Test Type") or "").split()),
                job_levels=parse_list(row.get("Job Levels")),
                languages=parse_list(row.get("Languages")),
                duration_minutes=parse_duration(length),
                duration_raw=length,
            )
        )
    return catalog


def catalog_fingerprint(catalog: list[Assessment]) -> str:
    """Hash of IDs and document text, used to detect a stale index."""
    h = hashlib.sha256()
    for a in catalog:
        h.update(a.id.encode())
        h.update(a.to_document().encode())
    return h.hexdigest()[:16]
