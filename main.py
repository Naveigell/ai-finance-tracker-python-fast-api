from fastapi import FastAPI
from routes.v1 import router as v1_router

app = FastAPI(title="AI Finance Tracker API")

app.include_router(v1_router, prefix="/api/v1", tags=["predictions"])

@app.get("/")
async def root():
    return {"message": "AI Finance Tracker API", "version": "1.0.0"}

@app.get("/health")
async def health():
    return {"status": "healthy"}
