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

"""Test delle funzioni di utilita': nomi, file JSON, sandbox, sessione HTTP."""

import json

import pytest

import face


@pytest.mark.parametrize("raw, expected", [
    ("Wikimedia Hackathon 2026", "Wikimedia Hackathon 2026"),
    ("Category:Wikimedia Hackathon 2026", "Wikimedia Hackathon 2026"),
    ("category:Wikimedia_Hackathon_2026", "Wikimedia Hackathon 2026"),
    ("  CATEGORY:  Foo_bar  ", "Foo bar"),
    ("Categoryless name", "Categoryless name"),
])
def test_normalize_category(raw, expected):
    assert face.normalize_category(raw) == expected


def test_slugify_replaces_unsafe_characters():
    assert face.slugify("Wikimania 2026: Day 1/2") == "Wikimania_2026_Day_1_2"


def test_slugify_keeps_unicode_letters():
    assert face.slugify("Città di Pisa") == "Città_di_Pisa"


def test_slugify_truncates_and_falls_back():
    assert len(face.slugify("a" * 200)) == 80
    assert face.slugify("???") == "categoria"
    assert face.slugify("") == "categoria"


def test_safe_filename():
    assert face.safe_filename("File:Foto di gruppo.jpg") == "Foto_di_gruppo.jpg"
    assert face.safe_filename('File:a<b>c:d"e/f\\g|h?i*j.png') == "a_b_c_d_e_f_g_h_i_j.png"
    # solo il primo prefisso "File:" viene tolto
    assert face.safe_filename("File:File:x.jpg") == "File_x.jpg"
    assert len(face.safe_filename("File:" + "x" * 300 + ".jpg")) == 150


def test_save_json_is_atomic_and_keeps_unicode(tmp_path):
    path = tmp_path / "state.json"
    data = {"category": "Città", "results": {"File:A.jpg": 0.5, "File:B.jpg": None}}
    face.save_json(path, data)

    assert json.loads(path.read_text(encoding="utf-8")) == data
    assert "Città" in path.read_text(encoding="utf-8")
    assert not (tmp_path / "state.json.tmp").exists()

    face.save_json(path, {"results": {}})
    assert json.loads(path.read_text(encoding="utf-8")) == {"results": {}}


def test_write_sandbox_filters_and_sorts(tmp_path):
    path = tmp_path / "sandbox.wiki"
    results = {
        "File:Low.jpg": 0.30,
        "File:High.jpg": 0.90,
        "File:Mid.jpg": 0.50,
        "File:Edge.jpg": 0.48,
        "File:NoFace.jpg": None,
    }
    n = face.write_sandbox(path, results, 0.48)
    text = path.read_text(encoding="utf-8")

    assert n == 3
    assert "Low.jpg" not in text
    assert "NoFace.jpg" not in text
    assert "''Risultati: 3 (soglia 0.48)''" in text

    gallery = text.split("<gallery")[1].split("</gallery>")[0].splitlines()[1:]
    assert gallery == [
        "High.jpg|similarità: 0.900",
        "Mid.jpg|similarità: 0.500",
        "Edge.jpg|similarità: 0.480",
    ]
    links = [line for line in text.splitlines() if line.startswith("* [[")]
    assert links == [
        "* [[:File:High.jpg]] (similarità: 0.900)",
        "* [[:File:Mid.jpg]] (similarità: 0.500)",
        "* [[:File:Edge.jpg]] (similarità: 0.480)",
    ]


def test_write_sandbox_without_matches(tmp_path):
    path = tmp_path / "sandbox.wiki"
    assert face.write_sandbox(path, {"File:A.jpg": None}, 0.48) == 0
    text = path.read_text(encoding="utf-8")
    assert '<gallery mode="packed" heights="180">\n</gallery>' in text


def test_make_session_sets_user_agent_and_retries():
    session = face.make_session()
    try:
        assert session.headers["User-Agent"] == face.USER_AGENT
        assert "CommonsFaceFinder" in face.USER_AGENT
        retry = session.get_adapter("https://commons.wikimedia.org").max_retries
        assert 429 in retry.status_forcelist
        assert retry.respect_retry_after_header
    finally:
        session.close()


def test_main_requires_contact(monkeypatch):
    monkeypatch.setattr(face, "CONTACT", "TUO_CONTATTO")
    monkeypatch.setattr("sys.argv", ["face.py", "Qualche categoria"])
    with pytest.raises(SystemExit, match="COMMONS_CONTACT"):
        face.main()
