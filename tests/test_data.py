import pytest

from shl_rec.data import parse_bool, parse_duration, parse_list


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Yes", True), ("yes", True), ("Y", True), ("No", False), ("", False), (None, False)],
)
def test_parse_bool(raw, expected):
    # v1 compared "Yes".lower() == "y", so every assessment showed "No".
    assert parse_bool(raw) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("30", 30), ("Untimed, approx. 25", 25), ("", None), (None, None), ("Variable", None)],
)
def test_parse_duration(raw, expected):
    # v1 crashed with a 500 on empty lengths (NaN -> int('')).
    assert parse_duration(raw) == expected


def test_parse_list_drops_trailing_comma():
    assert parse_list("Manager, Graduate,") == ("Manager", "Graduate")


def test_catalog_loads_clean(catalog):
    assert len(catalog) == 377
    assert len({a.id for a in catalog}) == len(catalog)
    assert all(a.name and a.url.startswith("https://") for a in catalog)
    # 61 empty lengths + 23 non-numeric ("Untimed", "-", "Variable", "TBC", "N/A")
    # must load as None instead of crashing.
    assert sum(a.duration_minutes is None for a in catalog) == 84
    has_number = [a for a in catalog if any(ch.isdigit() for ch in a.duration_raw)]
    assert all(a.duration_minutes is not None for a in has_number)


def test_known_row_parsed_correctly(catalog):
    net = next(a for a in catalog if a.name == ".NET Framework 4.5")
    assert net.remote_testing and net.adaptive_irt
    assert net.duration_minutes == 30
    assert net.test_type_names == ["Knowledge & Skills"]


def test_document_excludes_languages(catalog):
    mq = next(a for a in catalog if a.name == "Motivation Questionnaire MQM5")
    assert mq.languages  # still kept as metadata
    assert "Latvian" not in mq.to_document()


def test_archived_url_points_at_the_wayback_copy_of_the_original_page(catalog):
    a = catalog[0]
    assert a.archived_url == f"https://web.archive.org/web/20250101000000/{a.url}"
