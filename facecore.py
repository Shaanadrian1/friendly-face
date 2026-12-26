"""Face quality, database building and ranking. Shared by main.py and build_db.py."""
import gc
import json
import os
import time
from io import BytesIO

import face_recognition
import numpy as np
import requests
from PIL import Image, ImageOps

DB_VERSION     = 2
MAX_IMAGE_SIZE = (800, 800)
TOLERANCE      = float(os.getenv("TOLERANCE", "0.50"))
CLOSE_MARGIN   = float(os.getenv("CLOSE_MARGIN", "0.03"))
BUILD_JITTERS  = int(os.getenv("BUILD_JITTERS", "1"))
KEEP_FACES     = 4     # clearest photos kept per product
AVG_BEST       = 3     # score = average of the best N distances
SAME_PERSON    = 0.55  # used to drop other people's faces


def open_image(data):
    img = Image.open(BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail(MAX_IMAGE_SIZE, Image.LANCZOS)
    return np.array(img)


def face_quality(arr, box):
    """Higher = bigger, sharper and more front-facing face."""
    top, right, bottom, left = box
    crop = arr[max(top, 0):bottom, max(left, 0):right]
    if min(crop.shape[:2]) < 3:
        return 0.0
    size = min(1.0, min(crop.shape[:2]) / 200.0)
    gray = np.array(Image.fromarray(crop).convert("L").resize((128, 128)), dtype=np.float32)
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
           - 4 * gray[1:-1, 1:-1])
    sharp = min(1.0, float(lap.var()) / 300.0)
    frontal = 0.5
    marks = face_recognition.face_landmarks(arr, [box])
    if marks:
        m = marks[0]
        lx = np.mean([p[0] for p in m["left_eye"]])
        rx = np.mean([p[0] for p in m["right_eye"]])
        nx = np.mean([p[0] for p in m["nose_tip"]])
        if abs(rx - lx) > 1:
            frontal = max(0.0, 1.0 - 2.0 * abs((nx - lx) / (rx - lx) - 0.5))
    return round(float(0.35 * size + 0.30 * sharp + 0.35 * frontal), 4)


def select_faces(cands):
    """Keep one face of the same person per photo, then the clearest KEEP_FACES."""
    if not cands:
        return []
    encs = np.array([c["encoding"] for c in cands])

    def support(i):
        d = face_recognition.face_distance(encs, encs[i])
        photos = {cands[j]["source_image"] for j in range(len(cands)) if d[j] <= SAME_PERSON}
        return (len(photos), cands[i]["quality"])

    anchor = max(range(len(cands)), key=support)
    if support(anchor)[0] < 2:  # no two photos agree: keep only the clearest face
        return [max(cands, key=lambda c: c["quality"])]

    dist = face_recognition.face_distance(encs, encs[anchor])
    per_photo = {}
    for c, d in zip(cands, dist):
        url = c["source_image"]
        if d <= SAME_PERSON and (url not in per_photo or d < per_photo[url][0]):
            per_photo[url] = (d, c)
    kept = [c for _, c in per_photo.values()]
    kept.sort(key=lambda c: c["quality"], reverse=True)
    return kept[:KEEP_FACES]


def faces_in_product(urls):
    cands, failed = [], 0
    for url in urls:
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            arr = open_image(r.content)
            locs = face_recognition.face_locations(arr, model="hog")
            if locs:
                encs = face_recognition.face_encodings(arr, locs, num_jitters=BUILD_JITTERS, model="large")
                for box, enc in zip(locs, encs):
                    cands.append({"source_image": url, "encoding": enc.tolist(),
                                  "quality": face_quality(arr, box)})
            del arr
        except Exception as e:
            failed += 1
            print(f"Image failed: {url}: {e}")
        gc.collect()
        time.sleep(0.2)
    return select_faces(cands), failed


def fetch_products(base_url, key, secret):
    products, page = [], 1
    while True:
        resp = requests.get(
            f"{base_url}/wp-json/wc/v3/products",
            params={"per_page": 100, "page": page, "status": "publish",
                    "orderby": "id", "_fields": "id,name,slug,permalink,images"},
            auth=(key, secret), timeout=30)
        if resp.status_code == 401:  # some hosts strip the auth header
            resp = requests.get(resp.url, params={"consumer_key": key, "consumer_secret": secret}, timeout=30)
        resp.raise_for_status()
        batch = resp.json()
        products.extend(batch)
        if len(batch) < 100:
            return products
        page += 1
        time.sleep(0.3)


def read_db(path):
    """Only current-format entries. Old data is ignored and gets replaced."""
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return [p for p in json.load(f) if p.get("version") == DB_VERSION]
    except (ValueError, OSError) as e:
        print(f"Database unreadable: {e}")
        return []


def write_db(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def build(path, base_url, key, secret, progress=print):
    """Sync the database with WooCommerce. Removed products drop out."""
    progress("Fetching products from WooCommerce...")
    products = fetch_products(base_url, key, secret)
    if not products:
        raise RuntimeError("WooCommerce returned no products; old database kept.")
    old = {p["product_id"]: p for p in read_all(path)}
    database, total = [], len(products)
    for i, product in enumerate(products):
        progress(f"Processing {i+1}/{total}: {product['name']}")
        urls = [im["src"] for im in product.get("images", []) if im.get("src")]
        prev = old.get(product["id"])
        # reuse only if photos are unchanged and the last run fully succeeded
        if prev and prev.get("version") == DB_VERSION and prev["images"] == urls and prev["faces"] and not prev["failed"]:
            faces, failed = prev["faces"], 0
        else:
            faces, failed = faces_in_product(urls)
        database.append({
            "version": DB_VERSION, "product_id": product["id"],
            "product_name": product["name"], "product_url": product["permalink"],
            "images": urls, "failed": failed, "faces": faces,
        })
        if (i + 1) % 10 == 0:  # checkpoint keeps not-yet-processed old entries
            done = {p["product_id"] for p in database}
            write_db(path, database + [p for pid, p in old.items() if pid not in done])
    write_db(path, database)
    return total


def read_all(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        return []


def load_models(path):
    models = []
    for p in read_all(path):
        legacy = p.get("version") != DB_VERSION
        if legacy:  # drop other people's faces and keep 4, without re-downloading
            p = {**p, "faces": select_faces([{**f, "quality": 0} for f in p.get("faces", [])])}
        if p["faces"]:
            models.append({
                "legacy": legacy,
                "product_id": p["product_id"], "product_name": p["product_name"],
                "product_url": p["product_url"],
                "images": [f["source_image"] for f in p["faces"]],
                "encodings": np.array([f["encoding"] for f in p["faces"]]),
            })
    return models


def rank(models, query):
    """Return up to 3 matches; more than one only when the top two are close."""
    scored = []
    for m in models:
        d = np.sort(face_recognition.face_distance(m["encodings"], query))[:AVG_BEST]
        score = float(d.mean()) + (0.02 if len(d) < 2 else 0.0)
        if score <= TOLERANCE:
            scored.append((score, m))
    scored.sort(key=lambda s: s[0])
    close = len(scored) > 1 and scored[1][0] - scored[0][0] < CLOSE_MARGIN
    return [{
        "product_id": m["product_id"], "product_name": m["product_name"],
        "product_url": m["product_url"], "image_url": m["images"][0],
        "images": m["images"], "confidence": round((1 - s) * 100, 1),
    } for s, m in scored[:3 if close else 1]]
