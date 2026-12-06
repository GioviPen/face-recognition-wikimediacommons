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
face.py – identifica potenziali corrispondenze facciali nelle immagini di una categoria Wikimedia Commons.

Uso (con la venv attiva):
    python face.py "Wikimedia Hackathon 2026"
    python face.py "Category:Wikimedia Hackathon 2026" --depth 2 --threshold 0.45
    python face.py "Nome categoria" --ref-commons "File:Mia foto.jpg"

Foto di riferimento: metti una o piu' immagini nella cartella refs/ accanto allo
script, e/o indica file di Commons con --ref-commons (vengono salvati in refs/).

Per ogni categoria viene creata la cartella work/<categoria>/ con:
    files.json                  elenco dei file indicizzati
    state.json                  similarita' calcolata per ogni file (permette di riprendere)
    cat_a_lot_sandbox.wiki      galleria + elenco link ordinati per similarita'
Le immagini non vengono salvate su disco: sono analizzate in memoria.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm
from insightface.app import FaceAnalysis

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ================= CONFIGURAZIONE =================
CONTACT = os.environ.get("COMMONS_CONTACT", "TUO_CONTATTO")  # utente Wikimedia o email (variabile d'ambiente COMMONS_CONTACT)
USER_AGENT = (
    f"CommonsFaceFinder/3.0 "
    f"(https://github.com/GioviPen/face-recognition-wikimediacommons; "
    f"contact: {CONTACT}) "
    "python-requests"
)
COMMONS_API = "https://commons.wikimedia.org/w/api.php"

BASE_DIR = Path(__file__).resolve().parent
REFS_DIR = BASE_DIR / "refs"
WORK_DIR = BASE_DIR / "work"
CHECK_DIR = BASE_DIR / "ref_check"  # ritagli dei volti di riferimento, da controllare a occhio

MAX_SIDE = 1920          # lato massimo prima del riconoscimento
THUMB_WIDTH = 1280       # misura standard di Commons (20/40/60/120/250/330/500/960/1280/1920/3840): le altre vengono limitate o arrotondate
DOWNLOAD_WORKERS = 3     # download paralleli (tienili bassi, per cortesia verso Commons)
PREFETCH_WINDOW = 12     # quante immagini scaricare in anticipo
API_DELAY = 0.2
CHECKPOINT_EVERY = 50
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# ==================================================


# ---------- utilita' ----------

def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4, connect=4, read=4, backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"], respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=16)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def api(session: requests.Session, params: dict) -> dict:
    time.sleep(API_DELAY)
    r = session.get(COMMONS_API, params=params, timeout=(10, 60))
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def normalize_category(name: str) -> str:
    name = name.strip()
    if name.lower().startswith("category:"):
        name = name[len("category:"):]
    return name.replace("_", " ").strip()


def slugify(text: str) -> str:
    return re.sub(r"[^\w-]+", "_", text, flags=re.UNICODE).strip("_")[:80] or "categoria"


def safe_filename(title: str) -> str:
    name = title.replace("File:", "", 1)
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).replace(" ", "_")[:150]


def save_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# ---------- lettura categorie ----------

def list_category(session, category: str) -> tuple[list[dict], list[str]]:
    files, subcats = [], []

    params = {
        "action": "query", "generator": "categorymembers",
        "gcmtitle": f"Category:{category}", "gcmtype": "file", "gcmlimit": "50",
        "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": str(THUMB_WIDTH),
        "format": "json",
    }
    while True:
        data = api(session, params)
        for page in data.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            url = info.get("thumburl") or info.get("url")
            if url and info.get("mime", "").startswith("image/"):
                files.append({"title": page["title"], "url": url})
        if "continue" not in data:
            break
        params.update(data["continue"])

    params = {
        "action": "query", "list": "categorymembers",
        "cmtitle": f"Category:{category}", "cmtype": "subcat", "cmlimit": "500",
        "format": "json",
    }
    while True:
        data = api(session, params)
        for m in data.get("query", {}).get("categorymembers", []):
            subcats.append(m["title"].replace("Category:", "", 1).strip())
        if "continue" not in data:
            break
        params.update(data["continue"])

    return files, subcats


def index_category(session, root: str, max_depth: int, cache: Path, refresh: bool) -> list[dict]:
    if cache.exists() and not refresh:
        with cache.open(encoding="utf-8") as f:
            files = json.load(f)
        print(f"[+] Indice caricato dalla cache: {len(files)} file ({cache.name})")
        return files

    queue = deque([(root, 0)])
    visited: set[str] = set()
    unique: dict[str, dict] = {}

    limit = "illimitata" if max_depth < 0 else f"max {max_depth}"
    print(f"[*] Indicizzazione di Category:{root} (profondita' {limit})")
    with tqdm(desc="Categorie", unit="cat") as bar:
        while queue:
            cat, depth = queue.popleft()
            key = cat.replace(" ", "_").casefold()
            if key in visited:
                continue
            visited.add(key)
            bar.update(1)
            bar.set_postfix_str(f"{len(unique)} file | L{depth} {cat[:35]}")

            files, subcats = list_category(session, cat)
            for item in files:
                unique.setdefault(item["title"], item)
            if max_depth < 0 or depth < max_depth:
                queue.extend((sc, depth + 1) for sc in subcats)

    result = list(unique.values())
    save_json(cache, result)
    print(f"[+] Indicizzati {len(result)} file")
    return result


# ---------- download ----------

def download_bytes(session, url: str) -> bytes | None:
    time.sleep(0.1)
    try:
        r = session.get(url, timeout=(10, 60))
        r.raise_for_status()
        return r.content
    except requests.RequestException:
        return None


def iter_downloads(session, items: list[dict]):
    """Scarica in parallelo con una finestra limitata e restituisce (item, bytes|None) in ordine."""
    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        it = iter(items)
        pending: deque = deque()
        for item in itertools.islice(it, PREFETCH_WINDOW):
            pending.append((item, pool.submit(download_bytes, session, item["url"])))
        while pending:
            item, fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, pool.submit(download_bytes, session, nxt["url"])))
            yield item, fut.result()


# ---------- riconoscimento facciale ----------

def init_face_app() -> FaceAnalysis:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=providers)
    except TypeError:
        app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=0, det_size=(640, 640))

    used = {n: m.session.get_providers() for n, m in app.models.items() if hasattr(m, "session")}
    for name, prov in used.items():
        print(f"    {name}: {prov}")
    if not all("CUDAExecutionProvider" in p for p in used.values()):
        print("[!] Attenzione: almeno un modello NON usa la GPU (CUDA).")
    return app


def decode(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def face_embeddings(app, data: bytes) -> list[np.ndarray]:
    img = decode(data)
    if img is None:
        return []
    try:
        return [f.normed_embedding for f in app.get(img)]
    except Exception:
        return []


def biggest_face_embedding(app, data: bytes):
    img = decode(data)
    if img is None:
        return None
    faces = app.get(img)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    x1, y1, x2, y2 = (int(v) for v in face.bbox)
    pad = int(0.25 * max(x2 - x1, y2 - y1))
    crop = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    return face.normed_embedding, len(faces), crop


# ---------- foto di riferimento ----------

def fetch_commons_ref(session, title: str) -> Path | None:
    if not title.lower().startswith("file:"):
        title = "File:" + title
    data = api(session, {
        "action": "query", "titles": title, "prop": "imageinfo",
        "iiprop": "url", "iiurlwidth": str(THUMB_WIDTH), "format": "json",
    })
    page = next(iter(data.get("query", {}).get("pages", {}).values()), {})
    info = (page.get("imageinfo") or [{}])[0]
    url = info.get("thumburl") or info.get("url")
    if not url:
        print(f"[!] File di riferimento non trovato su Commons: {title}")
        return None
    content = download_bytes(session, url)
    if not content:
        print(f"[!] Download fallito: {title}")
        return None
    dest = REFS_DIR / safe_filename(title)
    dest.write_bytes(content)
    print(f"[+] Riferimento scaricato: {dest.name}")
    return dest


def load_references(app, session, commons_titles: list[str]) -> np.ndarray:
    REFS_DIR.mkdir(exist_ok=True)
    for title in commons_titles:
        fetch_commons_ref(session, title)

    vectors = []
    for path in sorted(REFS_DIR.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        res = biggest_face_embedding(app, path.read_bytes())
        if res is None:
            print(f"[!] Nessun volto in {path.name}: ignorato")
            continue
        vec, n_faces, crop = res
        CHECK_DIR.mkdir(exist_ok=True)
        ok, buf = cv2.imencode(".jpg", crop)
        if ok:
            (CHECK_DIR / f"{path.stem}.jpg").write_bytes(buf.tobytes())
        note = f" ({n_faces} volti: uso il piu' grande)" if n_faces > 1 else ""
        print(f"[+] Riferimento: {path.name}{note} -> ritaglio in ref_check\\")
        vectors.append(vec)

    if not vectors:
        raise SystemExit(f"Nessuna foto di riferimento valida in {REFS_DIR} (o via --ref-commons).")
    return np.stack(vectors)


# ---------- output ----------

def write_sandbox(path: Path, results: dict, threshold: float) -> int:
    matches = sorted(
        ((t, s) for t, s in results.items() if s is not None and s >= threshold),
        key=lambda x: -x[1],
    )
    lines = [
        "== File identificati tramite Face Recognition ==",
        "''Usa Cat-a-lot in basso a destra per selezionare le immagini e assegnare la categoria.''",
        "",
        f"''Risultati: {len(matches)} (soglia {threshold})''",
        "",
        "=== Galleria ===",
        '<gallery mode="packed" heights="180">',
    ]
    for title, sim in matches:
        lines.append(f"{title.replace('File:', '', 1)}|similarità: {sim:.3f}")
    lines += ["</gallery>", "", "=== Elenco link ==="]
    for title, sim in matches:
        lines.append(f"* [[:{title}]] (similarità: {sim:.3f})")
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(matches)


# ---------- programma principale ----------

def main() -> None:
    ap = argparse.ArgumentParser(description="Cerca il tuo volto in una categoria di Wikimedia Commons.")
    ap.add_argument("category", help='nome della categoria, con o senza "Category:"')
    ap.add_argument("--depth", type=int, default=4, help="profondita' massima delle sottocategorie (default 4; -1 = fino in fondo)")
    ap.add_argument("--threshold", type=float, default=0.48, help="soglia di similarita' (default 0.48)")
    ap.add_argument("--ref-commons", nargs="*", default=[], metavar="FILE",
                    help='file di Commons da usare come riferimento, es. "File:Mia foto.jpg"')
    ap.add_argument("--refresh", action="store_true", help="rifai l'indicizzazione della categoria")
    ap.add_argument("--restart", action="store_true", help="ignora i risultati salvati e rianalizza tutto")
    args = ap.parse_args()

    if "TUO_CONTATTO" in CONTACT:
        raise SystemExit("Imposta la variabile d'ambiente COMMONS_CONTACT (utente Wikimedia o email), oppure CONTACT in cima allo script.")

    category = normalize_category(args.category)
    work = WORK_DIR / slugify(category)
    work.mkdir(parents=True, exist_ok=True)
    files_cache = work / "files.json"
    state_file = work / "state.json"
    sandbox = work / "cat_a_lot_sandbox.wiki"

    session = make_session()

    print("[*] Inizializzazione InsightFace...")
    app = init_face_app()
    refs = load_references(app, session, args.ref_commons)
    print(f"[+] {len(refs)} foto di riferimento in uso")

    files = index_category(session, category, args.depth, files_cache, args.refresh)
    if not files:
        print("[!] Nessun file immagine trovato.")
        return

    results: dict[str, float | None] = {}
    if state_file.exists() and not args.restart:
        try:
            results = json.loads(state_file.read_text(encoding="utf-8")).get("results", {})
        except (OSError, json.JSONDecodeError):
            print("[!] state.json non valido: riparto da zero.")

    remaining = [f for f in files if f["title"] not in results]
    print(f"[*] Da analizzare: {len(remaining)} su {len(files)} file")

    def checkpoint() -> int:
        save_json(state_file, {"category": category, "results": results})
        return write_sandbox(sandbox, results, args.threshold)

    failed = 0
    done = 0
    try:
        for item, data in tqdm(iter_downloads(session, remaining), total=len(remaining), desc="Analisi"):
            if data is None:
                failed += 1  # non lo segno come processato: verra' ritentato alla prossima esecuzione
                continue
            embs = face_embeddings(app, data)
            sim = float(np.max(np.stack(embs) @ refs.T)) if embs else None
            results[item["title"]] = sim
            if sim is not None and sim >= args.threshold:
                tqdm.write(f"-> [MATCH] {item['title']} (sim: {sim:.3f})")
            done += 1
            if done % CHECKPOINT_EVERY == 0:
                checkpoint()
    except KeyboardInterrupt:
        print("\n[!] Interrotto: salvo i progressi...")
    finally:
        n_matches = checkpoint()
        session.close()

    print("\n================================")
    print(f"Categoria:        {category}")
    print(f"File analizzati:  {len(results)} / {len(files)}")
    print(f"Download falliti: {failed} (ritentati alla prossima esecuzione)")
    print(f"Match (>= {args.threshold}):   {n_matches}")
    print(f"Sandbox:          {sandbox}")
    print("================================")


if __name__ == "__main__":
    main()
