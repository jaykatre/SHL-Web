"""Live SHL data layer.

Background: SHL redesigned its site and removed the item-level product catalog.
The 377 old `/product-catalog/view/...` URLs now redirect either to a category
page (e.g. Technical Skills) or to the generic /products/ page. So:

- The scraped snapshot stays the item-level index, since it is the only source of
  per-test duration, remote and adaptive data.
- This module scrapes SHL's *current* assessment pages and links each snapshot
  item to its current page, so users get a working, up-to-date link. The page
  text is also available as fresh context for generation.

Freshness:
- The API can refresh in the background at startup (stale-while-revalidate:
  serve the committed copy right away, swap in fresh data when it arrives).
- A weekly GitHub Actions job runs the full refresh, including all 377 link
  checks, and publishes a drift report. If SHL changes its HTML again, the
  scraper's health check fails the job and GitHub emails the repo owner.

Politeness: the scraper honours robots.txt, sends an identifying User-Agent,
waits between requests and retries with backoff.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.robotparser
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

from .data import Assessment

log = logging.getLogger(__name__)

SHL_BASE = "https://www.shl.com"
SEED_URL = f"{SHL_BASE}/products/assessments/"
USER_AGENT = "shl-rec-bot/2.0 (assessment recommender research; respects robots.txt)"
GENERIC_PATHS = {"/", "/products/"}  # redirect targets that say nothing about the test
CRAWL_PREFIXES = ("/products/assessments/", "/products/360/")
MIN_EXPECTED_PAGES = 5  # fewer means the site layout changed and the scraper needs fixing

# Fallback mapping from SHL test-type code to its current category page, ordered
# from most to least specific: an item tagged "K P" maps to the K page.
TEST_TYPE_PAGES: dict[str, str] = {
    "K": "/products/assessments/skills-and-simulations/technical-skills/",
    "S": "/products/assessments/skills-and-simulations/",
    "A": "/products/assessments/cognitive-assessments/",
    "B": "/products/assessments/behavioral-assessments/situation-judgement-tests-sjt/",
    "P": "/products/assessments/personality-assessment/",
    "D": "/products/360/",
    "E": "/products/assessments/assessment-and-development-centers/",
    "C": "/products/assessments/behavioral-assessments/",
}


class ScrapeError(RuntimeError):
    """The live site no longer looks the way the scraper expects."""


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _path(url: str) -> str:
    return urlparse(url).path or "/"


@dataclass(slots=True)
class LivePage:
    url: str
    title: str
    description: str
    headings: list[str]
    text: str
    content_hash: str
    fetched_at: str


@dataclass(slots=True)
class LiveData:
    fetched_at: str
    pages: dict[str, LivePage] = field(default_factory=dict)  # keyed by URL path
    redirects: dict[str, str] = field(default_factory=dict)  # snapshot URL -> final URL
    links_checked_at: str | None = None

    def current_page_for(self, a: Assessment) -> LivePage | None:
        """The current SHL page that best represents a snapshot assessment."""
        target = self.redirects.get(a.url)
        if target and _path(target) not in GENERIC_PATHS and _path(target) in self.pages:
            return self.pages[_path(target)]
        for code in TEST_TYPE_PAGES:  # dict order = specificity order
            if code in a.test_types and TEST_TYPE_PAGES[code] in self.pages:
                return self.pages[TEST_TYPE_PAGES[code]]
        return None

    def age_hours(self) -> float:
        return (datetime.now(UTC) - datetime.fromisoformat(self.fetched_at)).total_seconds() / 3600

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LiveData:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["pages"] = {k: LivePage(**v) for k, v in raw["pages"].items()}
        return cls(**raw)


def parse_page(url: str, html: str, max_text_chars: int = 2000) -> LivePage:
    from bs4 import BeautifulSoup  # lazy: keeps API startup light when live data is off

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form"]):
        tag.decompose()

    def meta(**attrs) -> str:
        tag = soup.find("meta", attrs=attrs)
        return (tag.get("content") or "").strip() if tag else ""

    title = (soup.title.get_text(strip=True) if soup.title else "") or meta(property="og:title")
    title = title.removesuffix("| SHL").strip(" |")
    description = meta(name="description") or meta(property="og:description")
    main = soup.find("main") or soup.body or soup
    headings = [h.get_text(" ", strip=True) for h in main.find_all(["h1", "h2", "h3"])]
    headings = [h for h in dict.fromkeys(headings) if h]  # dedupe, keep order
    paragraphs = [p.get_text(" ", strip=True) for p in main.find_all(["p", "li"])]
    text = " ".join(p for p in paragraphs if len(p) > 40)[:max_text_chars]
    digest = hashlib.sha256(f"{title}|{description}|{headings}|{text}".encode()).hexdigest()[:16]
    return LivePage(url, title, description, headings, text, digest, _now())


class LiveFetcher:
    def __init__(self, delay_s: float = 1.0, timeout_s: float = 20.0, retries: int = 3):
        import httpx

        self.delay_s = delay_s
        self.retries = retries
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=timeout_s
        )
        self._robots = urllib.robotparser.RobotFileParser(f"{SHL_BASE}/robots.txt")
        self._robots.read()
        self._last_request = 0.0

    def _get(self, url: str):
        if not self._robots.can_fetch(USER_AGENT, url):
            raise PermissionError(f"robots.txt disallows {url}")
        for attempt in range(1, self.retries + 1):
            wait = self.delay_s - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            try:
                resp = self._client.get(url)
                if resp.status_code < 500:
                    return resp
                log.warning("HTTP %s for %s (attempt %d)", resp.status_code, url, attempt)
            except Exception as e:  # network errors: retry with backoff
                log.warning("%s for %s (attempt %d)", type(e).__name__, url, attempt)
            time.sleep(2**attempt)
        raise ScrapeError(f"Giving up on {url} after {self.retries} attempts")

    def discover(self) -> list[str]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(self._get(SEED_URL).text, "html.parser")
        urls = {SEED_URL}
        for a in soup.find_all("a", href=True):
            url = urljoin(SHL_BASE, a["href"]).split("#")[0].split("?")[0]
            p = _path(url)
            on_site = urlparse(url).netloc == "www.shl.com"
            if on_site and p.startswith(CRAWL_PREFIXES) and not p.rstrip("/").endswith("rss"):
                urls.add(f"{SHL_BASE}{p}")
        return sorted(urls)

    def fetch_pages(self) -> dict[str, LivePage]:
        pages: dict[str, LivePage] = {}
        for url in self.discover():
            resp = self._get(url)
            if resp.status_code != 200:
                log.warning("Skipping %s (HTTP %s)", url, resp.status_code)
                continue
            page = parse_page(str(resp.url), resp.text)
            pages[_path(str(resp.url))] = page
        _health_check(pages)
        return pages

    def resolve_redirects(self, urls: list[str]) -> dict[str, str]:
        out = {}
        for i, url in enumerate(urls, 1):
            out[url] = str(self._get(url).url)
            if i % 50 == 0:
                log.info("Checked %d/%d snapshot links", i, len(urls))
        return out

    def refresh(
        self, catalog: list[Assessment], previous: LiveData | None, check_links: bool
    ) -> LiveData:
        pages = self.fetch_pages()
        if check_links:
            redirects, checked = self.resolve_redirects([a.url for a in catalog]), _now()
        else:  # quick refresh (API startup): keep the last known link map
            redirects = previous.redirects if previous else {}
            checked = previous.links_checked_at if previous else None
        return LiveData(
            fetched_at=_now(), pages=pages, redirects=redirects, links_checked_at=checked
        )


def _health_check(pages: dict[str, LivePage]) -> None:
    if len(pages) < MIN_EXPECTED_PAGES:
        raise ScrapeError(f"Only {len(pages)} pages found; SHL's site layout may have changed")
    empty = [p for p, page in pages.items() if not page.title or not page.description]
    if len(empty) > len(pages) // 2:
        raise ScrapeError(f"Most pages parsed without title/description: {empty[:5]}")


def drift_report(old: LiveData | None, new: LiveData, catalog: list[Assessment]) -> str:
    """Markdown summary of what changed on SHL's site since the committed copy."""
    lines = [f"## SHL live data report ({new.fetched_at})", ""]
    old_pages = old.pages if old else {}
    added = sorted(set(new.pages) - set(old_pages))
    removed = sorted(set(old_pages) - set(new.pages))
    changed = sorted(
        p for p in set(new.pages) & set(old_pages)
        if new.pages[p].content_hash != old_pages[p].content_hash
    )
    lines += [
        f"- Pages scraped: **{len(new.pages)}**",
        f"- Added: {len(added)} {added}",
        f"- Removed: {len(removed)} {removed}",
        f"- Content changed: {len(changed)} {changed}",
    ]
    if new.redirects:
        alive = sum(_path(u) not in GENERIC_PATHS for u in new.redirects.values())
        mapped = sum(new.current_page_for(a) is not None for a in catalog)
        lines += [
            f"- Snapshot links redirecting to a specific page: {alive}/{len(new.redirects)}",
            f"- Snapshot assessments mapped to a current SHL page: {mapped}/{len(catalog)}",
        ]
        if old and old.redirects:
            moved = sum(old.redirects.get(u) != t for u, t in new.redirects.items())
            lines.append(f"- Redirect targets changed since last check: {moved}")
    return "\n".join(lines) + "\n"
