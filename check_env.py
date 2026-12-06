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
check_env.py - verifica che l'ambiente sia pronto: librerie, GPU, modello, inferenza.

Uso (con la venv attiva):
    python check_env.py                  # controllo generale
    python check_env.py refs/foto.jpg    # in piu' prova il rilevamento su una foto
"""
import sys

import cv2
import numpy as np
import onnxruntime as ort
import insightface
from insightface.app import FaceAnalysis

print(
    f"insightface {insightface.__version__} | onnxruntime {ort.__version__} | "
    f"numpy {np.__version__} | opencv {cv2.__version__}"
)
print("Provider disponibili:", ort.get_available_providers())

print("\nCarico buffalo_l (al primo avvio scarica circa 300 MB)...")
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
try:
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=providers)
except TypeError:
    app = FaceAnalysis(name="buffalo_l", providers=providers)
app.prepare(ctx_id=0, det_size=(640, 640))

gpu_ok = True
print("\nProvider effettivamente in uso per modello:")
for name, model in app.models.items():
    if hasattr(model, "session"):
        used = model.session.get_providers()
        print(f"  {name}: {used}")
        gpu_ok = gpu_ok and "CUDAExecutionProvider" in used
print("GPU (CUDA):", "OK" if gpu_ok else "NON in uso: si lavora sulla CPU (piu' lento)")

print("\nTest di inferenza su un'immagine vuota...")
faces = app.get(np.zeros((640, 640, 3), dtype=np.uint8))
print(f"  completata, volti trovati: {len(faces)} (atteso 0)")

if len(sys.argv) > 1:
    path = sys.argv[1]
    print(f"\nTest su {path}...")
    # np.fromfile evita problemi con i percorsi non ASCII su Windows
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print("  impossibile leggere l'immagine")
        sys.exit(1)
    faces = app.get(img)
    print(f"  volti trovati: {len(faces)}")
    if faces:
        print(f"  dimensione embedding: {faces[0].normed_embedding.shape}")