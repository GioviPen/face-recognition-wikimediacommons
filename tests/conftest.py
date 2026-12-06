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

"""
Configurazione comune dei test.

I test non usano la GPU, la rete ne' il modello buffalo_l. Se InsightFace non
e' installato (come in CI), viene sostituito da uno stub minimo, cosi' face.py
si puo' importare e le sue funzioni si possono provare con oggetti finti.
"""

import sys
import types

import numpy as np
import pytest

try:
    import insightface.app  # noqa: F401
except ImportError:
    stub = types.ModuleType("insightface")
    stub_app = types.ModuleType("insightface.app")

    class FaceAnalysis:  # pragma: no cover - mai istanziata nei test
        def __init__(self, *args, **kwargs):
            raise RuntimeError("InsightFace non e' disponibile nei test")

    stub_app.FaceAnalysis = FaceAnalysis
    stub.app = stub_app
    sys.modules["insightface"] = stub
    sys.modules["insightface.app"] = stub_app

import face  # noqa: E402


class FakeFace:
    """Volto finto con bounding box ed embedding normalizzato."""

    def __init__(self, bbox, embedding):
        self.bbox = np.asarray(bbox, dtype=float)
        v = np.asarray(embedding, dtype=np.float32)
        self.normed_embedding = v / np.linalg.norm(v)


class FakeApp:
    """Sostituto di FaceAnalysis: restituisce sempre gli stessi volti."""

    def __init__(self, faces=None, error=None):
        self.faces = faces or []
        self.error = error
        self.calls = 0

    def get(self, img):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return list(self.faces)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Elimina le pause di cortesia verso Commons per velocizzare i test."""
    monkeypatch.setattr(face.time, "sleep", lambda s: None)


@pytest.fixture
def jpeg_bytes():
    """Restituisce una funzione che genera un JPEG in memoria di dimensioni date."""
    import cv2

    def make(width, height):
        img = np.full((height, width, 3), 127, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        return buf.tobytes()

    return make
