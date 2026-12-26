import os
import gc
import random
import asyncio
import requests
import face_recognition
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager

import facecore

# ----------------------------------------------------------
# CONFIG — Environment Variables থেকে নেবে
# ----------------------------------------------------------
DB_PATH            = "face_database.json"
WP_BASE_URL        = os.getenv("WP_BASE_URL",        "https://modelsaler.com")
WC_CONSUMER_KEY    = os.getenv("WC_CONSUMER_KEY",    "")
WC_CONSUMER_SECRET = os.getenv("WC_CONSUMER_SECRET", "")
BUILD_SECRET       = os.getenv("BUILD_SECRET",       "build123")

SELF_URL           = os.getenv("RENDER_EXTERNAL_URL", "https://friendly-face.onrender.com")

face_db      = []
build_status = {"running": False, "progress": "", "done": False, "error": ""}

def load_database():
    global face_db
    face_db = facecore.load_models(DB_PATH)
    gc.collect()
    print(f"Database loaded: {len(face_db)} models found.")

def set_progress(text):
    build_status["progress"] = text

def build_database_task():
    try:
        total = facecore.build(DB_PATH, WP_BASE_URL, WC_CONSUMER_KEY, WC_CONSUMER_SECRET, set_progress)
        load_database()
        build_status.update(done=True, progress=f"Done! {total} products processed. {len(face_db)} models with faces loaded.")
    except Exception as e:
        # requests errors can contain the URL with API keys, so hide them
        msg = str(e)
        for k in (WC_CONSUMER_KEY, WC_CONSUMER_SECRET):
            if k:
                msg = msg.replace(k, "***")
        build_status.update(progress="Failed.", error=msg)
    finally:
        build_status["running"] = False

# ----------------------------------------------------------
# SELF-PING — free instance ঘুমিয়ে (spin down) যাওয়া আটকাতে
# প্রতি ১০-১৪ মিনিট পরপর নিজেকেই ping করে
# ----------------------------------------------------------
async def self_ping_loop():
    await asyncio.sleep(60)  # সার্ভার পুরোপুরি startup হতে সময় দেওয়া হলো
    while True:
        wait_seconds = random.randint(600, 840)  # 10-14 minutes
        await asyncio.sleep(wait_seconds)
        try:
            await asyncio.to_thread(requests.get, f"{SELF_URL}/health", timeout=15)
            print(f"Self-ping OK ({wait_seconds}s gap) -> {SELF_URL}/health")
        except Exception as e:
            print(f"Self-ping failed: {e}")

# ----------------------------------------------------------
# APP
# ----------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_database()
    ping_task = asyncio.create_task(self_ping_loop())
    yield
    ping_task.cancel()
    face_db.clear()

app = FastAPI(title="Visual Face Search API", version="3.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://modelsaler.com", "https://www.modelsaler.com"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# ----------------------------------------------------------
# ROUTES
# ----------------------------------------------------------

@app.get("/")
def root():
    return {"status": "running", "models_loaded": len(face_db), "message": "Visual Face Search API is live!"}

@app.get("/health")
def health():
    return {"status": "ok", "models": len(face_db)}

@app.get("/build-db")
def start_build(secret: str, background_tasks: BackgroundTasks):
    """Browser থেকে একবার call করলেই Railway নিজে database বানাবে"""
    if secret != BUILD_SECRET:
        raise HTTPException(status_code=403, detail="Wrong secret key.")
    if build_status["running"]:
        return {"status": "already_running", "progress": build_status["progress"]}
    if not WC_CONSUMER_KEY:
        raise HTTPException(status_code=500, detail="WC_CONSUMER_KEY not set in Variables.")
    build_status.update(running=True, progress="Starting...", done=False, error="")
    background_tasks.add_task(build_database_task)
    return {"status": "started", "message": "Building... check /build-status for progress"}

@app.get("/build-status")
def get_build_status():
    """Database তৈরির progress দেখুন"""
    return {
        "running":       build_status["running"],
        "progress":      build_status["progress"],
        "done":          build_status["done"],
        "error":         build_status["error"],
        "models_loaded": len(face_db),
    }

@app.get("/download-db")
def download_db(secret: str):
    """
    Build সম্পূর্ণ হওয়ার পর এই URL visit করলে face_database.json ফাইলটা download হবে।
    এই ফাইলটা GitHub repo-তে (main.py-এর পাশেই) commit করে রাখলে, পরবর্তী যেকোনো
    কোড-change deploy-তে এটা আগে থেকেই থাকবে — নতুন করে ৩+ ঘণ্টার build আর লাগবে না।
    শুধু মডেল/ছবি পরিবর্তন হলেই আবার /build-db চালিয়ে নতুন ফাইল download+commit করে দিতে হবে।
    """
    if secret != BUILD_SECRET:
        raise HTTPException(status_code=403, detail="Wrong secret key.")
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=404, detail="face_database.json not found — আগে /build-db চালাও।")
    return FileResponse(DB_PATH, media_type="application/json", filename="face_database.json")

@app.post("/search")
def search_face(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are allowed.")
    contents = file.file.read(5 * 1024 * 1024 + 1)
    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be under 5MB.")
    try:
        img = facecore.open_image(contents)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process image.")
    if not face_db:
        return {"found": False, "message": "Database is not ready yet."}
    locations = face_recognition.face_locations(img, model="hog")
    if not locations:
        return {"found": False, "message": "No face detected in the uploaded image."}
    # use only the biggest face in the photo
    box = max(locations, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
    query = face_recognition.face_encodings(img, [box], num_jitters=2,
                                            model="small" if face_db[0]["legacy"] else "large")[0]
    matches = facecore.rank(face_db, query)
    del img
    gc.collect()
    if not matches:
        return {"found": False, "message": "No matching model found."}
    return {"found": True, **matches[0], "matches": matches}

@app.post("/reload-db")
def reload_db(secret: str = ""):
    if secret != os.getenv("RELOAD_SECRET", "changeme"):
        raise HTTPException(status_code=403, detail="Unauthorized.")
    load_database()
    return {"status": "ok", "models": len(face_db)}
