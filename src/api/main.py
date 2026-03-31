# src/api/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from src.database import init_db
from src.api.routes import router
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s"
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.info("Starting Aura Clinical Agent...")
    init_db()
    logging.info("Database ready")
    yield
    logging.info("Shutting down")

app = FastAPI(
    title="Aura Fem Health — Clinical Agent API",
    description="AI health plan generation using RAG + MCP + LangGraph",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")

@app.get("/")
def root():
    return {"service": "Aura Clinical Agent", "status": "running"}

@app.get("/health")
def health_check():
    return {"status": "ok"}