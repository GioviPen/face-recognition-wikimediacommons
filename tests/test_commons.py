# This file is part of Commons Face Finder
# <https://github.com/GioviPen/face-recognition-wikimediacommons>.
# Copyright (C) 2026 Giovanni Pennisi.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test dell'accesso a Commons (API, indicizzazione, download) senza rete."""

import json

import pytest
import requests

import face


class FakeResponse:
    def __init__(self, payload=None, content=b"", error=None):
        self.payload = payload
        self.content = content
        self.error = error

    def raise_for_status(self):
        if self.error is not None:
            raise self.error

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params) if params else None))
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


# ---------- api ----------

def test_api_returns_json():
    session = FakeSession([FakeResponse({"query": {"pages": {}}})])
    assert face.api(session, {"action": "query"}) == {"query": {"pages": {}}}
    assert session.calls[0][0] == face.COMMONS_API


def test_api_raises_on_api_error():
    session = FakeSession([FakeResponse({"error": {"code": "badtitle"}})])
    with pytest.raises(RuntimeError, match="badtitle"):
        face.api(session, {"action": "query"})


def test_api_raises_on_http_error():
    session = FakeSession([FakeResponse(error=requests.HTTPError("500"))])
    with pytest.raises(requests.HTTPError):
        face.api(session, {})


# ---------- list_category ----------

def page(title, mime="image/jpeg", url=None, thumb=None):
    info = {"mime": mime}
    if url:
        info["url"] = url
    if thumb:
        info["thumburl"] = thumb
    return {"title": title, "imageinfo": [info]}


def test_list_category_paginates_and_filters(monkeypatch):
    replies = [
        # file, pagina 1
        {"query": {"pages": {
            "1": page("File:A.jpg", thumb="https://t/A.jpg", url="https://o/A.jpg"),
            "2": page("File:Doc.pdf", mime="application/pdf", url="https://o/Doc.pdf"),
        }}, "continue": {"gcmcontinue": "next", "continue": "gcmcontinue||"}},
        # file, pagina 2
        {"query": {"pages": {
            "3": page("File:B.png", mime="image/png", url="https://o/B.png"),
            "4": {"title": "File:Missing.jpg"},
        }}},
        # sottocategorie
        {"query": {"categorymembers": [
            {"title": "Category:Day 1"}, {"title": "Category:Day 2"},
        ]}},
    ]
    seen = []

    def fake_api(session, params):
        seen.append(dict(params))
        return replies.pop(0)

    monkeypatch.setattr(face, "api", fake_api)
    files, subcats = face.list_category(None, "Event 2026")

    assert files == [
        {"title": "File:A.jpg", "url": "https://t/A.jpg"},
        {"title": "File:B.png", "url": "https://o/B.png"},
    ]
    assert subcats == ["Day 1", "Day 2"]
    assert seen[0]["gcmtitle"] == "Category:Event 2026"
    assert seen[0]["iiurlwidth"] == str(face.THUMB_WIDTH)
    assert seen[1]["gcmcontinue"] == "next"
    assert seen[2]["cmtype"] == "subcat"


# ---------- index_category ----------

TREE = {
    "Root": ([{"title": "File:R.jpg", "url": "u/R"}], ["Child", "child", "Other"]),
    "Child": ([{"title": "File:C.jpg", "url": "u/C"}, {"title": "File:R.jpg", "url": "u/R2"}], ["Deep"]),
    "Other": ([{"title": "File:O.jpg", "url": "u/O"}], ["Root"]),
    "Deep": ([{"title": "File:D.jpg", "url": "u/D"}], []),
}


@pytest.fixture
def fake_tree(monkeypatch):
    visited = []

    def fake_list(session, cat):
        visited.append(cat)
        return TREE[cat]

    monkeypatch.setattr(face, "list_category", fake_list)
    return visited


def titles(files):
    return sorted(f["title"] for f in files)


def test_index_category_respects_depth(tmp_path, fake_tree):
    files = face.index_category(None, "Root", 1, tmp_path / "files.json", refresh=False)
    assert titles(files) == ["File:C.jpg", "File:O.jpg", "File:R.jpg"]
    # "child" e' un duplicato di "Child" (confronto senza maiuscole), "Root" e' gia' visitata
    assert fake_tree == ["Root", "Child", "Other"]
    # il primo URL trovato per un titolo vince
    assert next(f for f in files if f["title"] == "File:R.jpg")["url"] == "u/R"


def test_index_category_unlimited_depth(tmp_path, fake_tree):
    files = face.index_category(None, "Root", -1, tmp_path / "files.json", refresh=False)
    assert titles(files) == ["File:C.jpg", "File:D.jpg", "File:O.jpg", "File:R.jpg"]


def test_index_category_depth_zero(tmp_path, fake_tree):
    files = face.index_category(None, "Root", 0, tmp_path / "files.json", refresh=False)
    assert titles(files) == ["File:R.jpg"]


def test_index_category_uses_cache_unless_refresh(tmp_path, fake_tree):
    cache = tmp_path / "files.json"
    cached = [{"title": "File:Cached.jpg", "url": "u"}]
    cache.write_text(json.dumps(cached), encoding="utf-8")

    assert face.index_category(None, "Root", 0, cache, refresh=False) == cached
    assert fake_tree == []

    refreshed = face.index_category(None, "Root", 0, cache, refresh=True)
    assert titles(refreshed) == ["File:R.jpg"]
    assert json.loads(cache.read_text(encoding="utf-8")) == refreshed


# ---------- download ----------

def test_download_bytes_returns_content():
    session = FakeSession([FakeResponse(content=b"img")])
    assert face.download_bytes(session, "https://x") == b"img"


@pytest.mark.parametrize("failure", [
    requests.ConnectionError("down"),
    FakeResponse(error=requests.HTTPError("404")),
])
def test_download_bytes_returns_none_on_error(failure):
    assert face.download_bytes(FakeSession([failure]), "https://x") is None


def test_iter_downloads_keeps_order_and_failures(monkeypatch):
    items = [{"title": f"File:{i}.jpg", "url": f"u{i}"} for i in range(30)]

    def fake_download(session, url):
        return None if url == "u7" else url.encode()

    monkeypatch.setattr(face, "download_bytes", fake_download)
    out = list(face.iter_downloads(None, items))

    assert [item["title"] for item, _ in out] == [i["title"] for i in items]
    assert out[7][1] is None
    assert out[8][1] == b"u8"


def test_iter_downloads_empty():
    assert list(face.iter_downloads(None, [])) == []
