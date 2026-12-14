"""The offline source: replaying recorded Adzuna responses with Adzuna's rules."""

from __future__ import annotations

import json

from scout.sources.base import SourceQuery
from scout.sources.offline import OfflineSource, saved_searches
from tests.fakes import adzuna_result


def record(directory, country, results, fetched_at="2026-12-12T18:00:00+00:00", name="r1", params=None):
    path = directory / country / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": "adzuna",
        "country": country,
        "page": 1,
        "params": params or {},
        "fetched_at": fetched_at,
    }
    path.write_text(
        json.dumps({"meta": meta, "payload": {"count": len(results), "results": results}}), encoding="utf-8"
    )


def q(title="Data Analyst", where="Bangalore", scope="city", days=30, page=1, match="title", country="in"):
    return SourceQuery(country, title, match, where, scope, days, page)


def test_title_words_in_any_order_and_place_by_whole_name(tmp_path):
    record(
        tmp_path,
        "in",
        [
            adzuna_result(1, "Senior Analyst, Data Automation"),
            adzuna_result(2, "Data Entry Operator"),
            adzuna_result(
                3, "Data Analyst", location={"display_name": "Mumbai", "area": ["India", "Maharashtra"]}
            ),
        ],
    )
    page = OfflineSource(tmp_path).search(q())
    assert [p.id for p in page.postings] == ["1001"] and page.total_matches == 1


def test_country_scope_takes_the_whole_country(tmp_path):
    record(
        tmp_path, "in", [adzuna_result(1), adzuna_result(3, location={"display_name": "Mumbai", "area": []})]
    )
    assert OfflineSource(tmp_path).search(q(where="India", scope="country")).total_matches == 2


def test_window_counts_back_from_the_recording_not_from_today(tmp_path):
    # Years in the past: counting back from today would find nothing at all.
    old = adzuna_result(1, created="2023-10-01T00:00:00Z")
    new = adzuna_result(2, created="2023-12-10T00:00:00Z")
    record(tmp_path, "in", [old, new], fetched_at="2023-12-12T00:00:00+00:00")
    source = OfflineSource(tmp_path)
    assert [p.id for p in source.search(q(days=30)).postings] == ["1002"]
    assert source.search(q(days=90)).total_matches == 2


def test_a_newer_recording_does_not_empty_older_searches(tmp_path):
    analysts = [adzuna_result(i, created="2026-12-05T00:00:00Z") for i in range(3)]
    record(tmp_path, "in", analysts, fetched_at="2026-12-12T00:00:00+00:00", name="old")
    nurse = adzuna_result(9, "Staff Nurse", created="2027-03-01T00:00:00Z")
    record(tmp_path, "in", [nurse], fetched_at="2027-03-02T00:00:00+00:00", name="new")
    assert OfflineSource(tmp_path).search(q(days=30)).total_matches == 3


def test_york_is_not_new_york(tmp_path):
    new_york = adzuna_result(
        1, location={"display_name": "Manhattan, New York", "area": ["US", "New York", "Manhattan"]}
    )
    york = adzuna_result(2, location={"display_name": "York, North Yorkshire", "area": ["UK", "York"]})
    record(tmp_path, "us", [new_york])
    record(tmp_path, "gb", [york])
    source = OfflineSource(tmp_path)
    assert source.search(q(where="York", country="us")).total_matches == 0
    assert source.search(q(where="New York", scope="region", country="us")).total_matches == 1
    assert source.search(q(where="York", country="gb")).total_matches == 1


def test_malformed_recordings_and_results_are_skipped(tmp_path, caplog):
    for name, content in {
        "null-payload": {
            "meta": {"country": "in", "fetched_at": "2026-12-12T00:00:00+00:00"},
            "payload": None,
        },
        "list-payload": {"meta": {"country": "in", "fetched_at": "2026-12-12T00:00:00+00:00"}, "payload": []},
        "no-meta": {"payload": {"results": []}},
    }.items():
        path = tmp_path / "in" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")
    (tmp_path / "in" / "broken.json").write_text("{not json", encoding="utf-8")
    good = [adzuna_result(1), "junk", adzuna_result(2, location="Bangalore")]  # one odd field, one non-result
    record(tmp_path, "in", good, fetched_at="2026-12-12T00:00:00", name="naive-time")  # no time zone
    source = OfflineSource(tmp_path)
    assert [p.id for p in source.search(q()).postings] == ["1001"]  # 1002 has no usable place
    assert source.search(q(where="India", scope="country")).total_matches == 2
    assert caplog.text.count("skipping unreadable recording") == 4


def test_newest_first_and_fifty_per_page(tmp_path):
    record(tmp_path, "in", [adzuna_result(i) for i in range(60)])
    source = OfflineSource(tmp_path)
    first, second = source.search(q()), source.search(q(page=2))
    assert (first.total_matches, len(first.postings), len(second.postings)) == (60, 50, 10)
    dates = [p.created for p in first.postings]
    assert dates == sorted(dates, reverse=True)


def test_recordings_are_merged_by_id_and_unknown_countries_are_empty(tmp_path):
    record(tmp_path, "in", [adzuna_result(1)], name="a")
    record(tmp_path, "in", [adzuna_result(1), adzuna_result(2)], name="b")
    source = OfflineSource(tmp_path)
    assert source.search(q()).total_matches == 2
    assert source.search(q(country="us")).total_matches == 0
    assert source.name.startswith("offline recordings (2026-12-12")


def test_no_directory_means_no_postings(tmp_path):
    source = OfflineSource(tmp_path / "missing")
    assert source.search(q()).total_matches == 0 and "none found" in source.name


def test_the_newest_recording_of_a_posting_wins(tmp_path):
    record(
        tmp_path,
        "in",
        [adzuna_result(1, "Data Analyst Old")],
        fetched_at="2026-12-12T00:00:00+00:00",
        name="a",
    )
    newer = adzuna_result(1, "Data Analyst New", created="2026-11-20T00:00:00Z")
    record(tmp_path, "in", [newer], fetched_at="2027-01-01T00:00:00+00:00", name="b")
    source = OfflineSource(tmp_path)
    assert source.search(q(days=60)).postings[0].title == "Data Analyst New"
    assert source.search(q(days=30)).total_matches == 0  # the window counts from the newer recording


def test_an_implausible_recording_time_is_skipped(tmp_path, caplog):
    record(tmp_path, "in", [adzuna_result(1)], fetched_at="0001-01-02T00:00:00+00:00")
    assert OfflineSource(tmp_path).search(q()).total_matches == 0
    assert "skipping unreadable recording" in caplog.text


def test_saved_searches_list_each_search_once_so_people_know_what_offline_can_replay(tmp_path):
    for name, country, params in [
        ("a", "in", {"title_only": "Data Analyst", "where": "Bangalore"}),
        ("b", "in", {"title_only": "Data  Analyst", "where": "Bangalore", "max_days_old": 60}),  # same search
        ("c", "us", {"what": "Software Engineer", "where": "Texas"}),
        ("d", "us", {"what": "Engineer"}),  # no place: nothing a person could repeat
    ]:
        record(tmp_path, country, [], name=name, params=params)
    (tmp_path / "in" / "broken.json").write_text("{", encoding="utf-8")
    assert saved_searches(tmp_path) == [
        ("Data Analyst", "Bangalore", "in"),
        ("Software Engineer", "Texas", "us"),
    ]
    assert saved_searches(tmp_path / "missing") == []
