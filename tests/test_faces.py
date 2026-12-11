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

"""Test di decodifica immagini ed estrazione dei volti con un modello finto."""

import numpy as np
import pytest

import face
from conftest import FakeApp, FakeFace


def test_decode_invalid_bytes():
    assert face.decode(b"not an image") is None


def test_decode_keeps_small_images(jpeg_bytes):
    img = face.decode(jpeg_bytes(640, 480))
    assert img.shape == (480, 640, 3)


@pytest.mark.parametrize("w, h, expected", [
    (3840, 2160, (1080, 1920)),
    (1000, 4000, (1920, 480)),
])
def test_decode_downscales_large_images(jpeg_bytes, w, h, expected):
    img = face.decode(jpeg_bytes(w, h))
    assert img.shape[:2] == expected
    assert max(img.shape[:2]) == face.MAX_SIDE


def test_face_embeddings_returns_all_faces(jpeg_bytes):
    app = FakeApp([FakeFace([0, 0, 10, 10], [1, 0]), FakeFace([0, 0, 20, 20], [0, 1])])
    embs = face.face_embeddings(app, jpeg_bytes(100, 100))
    assert len(embs) == 2
    assert np.allclose(embs[0], [1, 0])


def test_face_embeddings_handles_bad_input_and_errors(jpeg_bytes):
    app = FakeApp([FakeFace([0, 0, 10, 10], [1, 0])])
    assert face.face_embeddings(app, b"garbage") == []
    assert app.calls == 0
    assert face.face_embeddings(FakeApp(error=RuntimeError("boom")), jpeg_bytes(50, 50)) == []


def test_biggest_face_embedding_picks_largest_and_crops(jpeg_bytes):
    small = FakeFace([10, 10, 30, 30], [1, 0, 0])
    big = FakeFace([100, 100, 200, 180], [0, 1, 0])
    vec, n_faces, crop = face.biggest_face_embedding(FakeApp([small, big]), jpeg_bytes(400, 300))

    assert n_faces == 2
    assert np.allclose(vec, [0, 1, 0])
    # margine del 25% sul lato maggiore (100 px -> 25 px per parte)
    assert crop.shape[:2] == (80 + 2 * 25, 100 + 2 * 25)


def test_biggest_face_embedding_without_faces(jpeg_bytes):
    assert face.biggest_face_embedding(FakeApp([]), jpeg_bytes(50, 50)) is None
    assert face.biggest_face_embedding(FakeApp([]), b"garbage") is None


def test_load_references_from_folder(tmp_path, monkeypatch, jpeg_bytes):
    refs, check = tmp_path / "refs", tmp_path / "ref_check"
    refs.mkdir()
    (refs / "me.jpg").write_bytes(jpeg_bytes(200, 200))
    (refs / "notes.txt").write_text("ignorato")
    monkeypatch.setattr(face, "REFS_DIR", refs)
    monkeypatch.setattr(face, "CHECK_DIR", check)

    app = FakeApp([FakeFace([50, 50, 150, 150], [3, 4])])
    vectors = face.load_references(app, None, [])

    assert vectors.shape == (1, 2)
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert (check / "me.jpg").exists()
    assert app.calls == 1


def test_load_references_without_valid_faces(tmp_path, monkeypatch, jpeg_bytes):
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "crowd.jpg").write_bytes(jpeg_bytes(100, 100))
    monkeypatch.setattr(face, "REFS_DIR", refs)
    monkeypatch.setattr(face, "CHECK_DIR", tmp_path / "ref_check")

    with pytest.raises(SystemExit, match="Nessuna foto di riferimento"):
        face.load_references(FakeApp([]), None, [])

