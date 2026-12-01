"""Live-layer tests run fully offline against fixture HTML and hand-built LiveData."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from shl_rec.api import create_app
from shl_rec.live import (
    TEST_TYPE_PAGES,
    LiveData,
    LivePage,
    ScrapeError,
    _health_check,
    drift_report,
    parse_page,
)
from shl_rec.recommender import Recommender

HTML = """<html><head><title>Technical Skill Assessment | SHL</title>
<meta name="description" content="Measure 200+ technical skills in 15 minutes.">
<script>var tracking = 1;</script></head>
<body><nav><a href="/x">Menu item that should be ignored</a></nav>
<main><h1>Fast Technical Skill Assessment</h1><h2>Software Engineering</h2>
<p>Screen candidates for Java, Python, SQL and cloud skills with short adaptive tests.</p>
<p>tinyfrag</p></main><footer>Copyright footer text that should be ignored entirely</footer>
</body></html>"""


def page(path: str, title: str = "T", desc: str = "D") -> LivePage:
    url = f"https://www.shl.com{path}"
    return LivePage(url, title, desc, [], "", path, "2026-01-01T00:00:00+00:00")


@pytest.fixture
def live() -> LiveData:
    pages = {p: page(p, title=p) for p in set(TEST_TYPE_PAGES.values())}
    return LiveData(fetched_at="2026-01-01T00:00:00+00:00", pages=pages)


def test_parse_page_extracts_clean_fields():
    p = parse_page("https://www.shl.com/products/x/", HTML)
    assert p.title == "Technical Skill Assessment"
    assert p.description.startswith("Measure 200+")
    assert p.headings == ["Fast Technical Skill Assessment", "Software Engineering"]
    assert "Java, Python" in p.text
    for junk in ("tracking", "footer", "Menu item", "tinyfrag"):  # script/nav/footer/too-short
        assert junk not in p.text


def test_content_hash_changes_with_content():
    a = parse_page("u", HTML)
    b = parse_page("u", HTML.replace("200+", "300+"))
    assert a.content_hash != b.content_hash


def test_specific_redirect_wins(live, catalog):
    a = next(x for x in catalog if "K" in x.test_types)
    target = "/products/assessments/skills-and-simulations/coding-simulations/"
    live.pages[target] = page(target)
    live.redirects[a.url] = f"https://www.shl.com{target}"
    assert live.current_page_for(a).url.endswith("coding-simulations/")


def test_generic_redirect_falls_back_to_test_type(live, catalog):
    a = next(x for x in catalog if x.test_types == ("K",))
    live.redirects[a.url] = "https://www.shl.com/products/"
    assert live.current_page_for(a).url.endswith("technical-skills/")


def test_most_specific_test_type_wins(live, catalog):
    a = replace(catalog[0], test_types=("P", "K"))  # K is more specific than P
    assert live.current_page_for(a).url.endswith("technical-skills/")


def test_save_load_roundtrip(tmp_path, live):
    live.redirects["https://old"] = "https://new"
    live.save(tmp_path / "live.json")
    assert LiveData.load(tmp_path / "live.json") == live


def test_health_check_rejects_broken_scrape():
    with pytest.raises(ScrapeError):
        _health_check({"/a/": page("/a/")})  # too few pages
    with pytest.raises(ScrapeError):
        _health_check({f"/{i}/": page(f"/{i}/", title="", desc="") for i in range(8)})


def test_drift_report_counts_changes(live, catalog):
    new = replace(live, pages=dict(live.pages))
    changed_path = next(iter(new.pages))
    new.pages[changed_path] = replace(new.pages[changed_path], content_hash="different")
    new.pages["/products/new/"] = page("/products/new/")
    report = drift_report(live, new, catalog)
    assert "Added: 1" in report and "Content changed: 1" in report


def test_api_returns_current_url(catalog, embedder, recommender, live):
    rec = Recommender(catalog, recommender.dense, embedder, live)
    with TestClient(create_app(rec)) as client:
        assert client.get("/health").json()["live_data"]["pages"] == len(live.pages)
        recs = client.post("/recommend", json={"query": "java", "top_k": 5}).json()
        assert all(r["current_url"] for r in recs["recommended_assessments"])
