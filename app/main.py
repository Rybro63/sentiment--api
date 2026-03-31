from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from pathlib import Path
from app.schemas import PredictRequest, PredictResponse, BatchRequest, BatchResponse
from app import model

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    model.load_model()
    yield


app = FastAPI(
    title="Sentiment Analysis API",
    description="Classifies text as positive or negative using a TF-IDF + Logistic Regression model trained on IMDB reviews.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root():
    """Serve the demo UI if it exists, otherwise return API info."""
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {
        "name": "Sentiment Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "POST /predict",
            "batch":   "POST /batch",
            "health":  "GET  /health",
            "docs":    "GET  /docs",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model.is_loaded()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty.")
    return model.predict(req.text)


@app.post("/batch", response_model=BatchResponse)
def batch_predict(req: BatchRequest):
    if not req.texts:
        raise HTTPException(status_code=422, detail="texts list must not be empty.")
    results = [model.predict(t) for t in req.texts]
    return BatchResponse(results=results)
