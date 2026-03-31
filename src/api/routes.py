# src/api/routes.py
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from src.database import get_db
from src.models import User, Assessment, HealthPlan
from src.config import settings
from src.workflow import workflow
from src.api.schemas import (
    UserCreate, UserResponse,
    AssessmentCreate, AssessmentResponse,
    GeneratePlanRequest, GeneratePlanResponse,
    SearchRequest
)
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
import logging

logger = logging.getLogger(__name__)
router = APIRouter()


# ── USERS ──────────────────────────────────────
@router.post("/users", response_model=UserResponse, status_code=201)
def create_user(user: UserCreate, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == user.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    db_user = User(email=user.email, name=user.name)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

@router.get("/users/{user_id}", response_model=UserResponse)
def get_user(user_id: int, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


# ── ASSESSMENTS ────────────────────────────────
@router.post("/assessments", response_model=AssessmentResponse, status_code=201)
def create_assessment(data: AssessmentCreate, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == data.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    assessment = Assessment(
        user_id=data.user_id,
        primary_concern=data.primary_concern,
        symptoms=data.symptoms,
        diet_type=data.diet_type,
        sleep_hours=data.sleep_hours,
        exercise_frequency=data.exercise_frequency,
        stress_level=data.stress_level,
        health_goals=data.health_goals,
        cycle_regularity=data.cycle_regularity,
        hormone_symptoms=data.hormone_symptoms,
    )
    db.add(assessment)
    db.commit()
    db.refresh(assessment)
    return assessment


# ── HEALTH PLAN GENERATION ─────────────────────
@router.post("/health-plans/generate", response_model=GeneratePlanResponse)
def generate_health_plan(req: GeneratePlanRequest, db: Session = Depends(get_db)):
    # Check assessment exists
    assessment = db.query(Assessment).filter(
        Assessment.user_id == req.user_id
    ).first()
    if not assessment:
        raise HTTPException(
            status_code=400,
            detail="No assessment found. Submit assessment first."
        )
    try:
        result = workflow.invoke({
            "user_id": req.user_id,
            "assessment_id": None,
            "client_data": None,
            "knowledge_context": "",
            "health_plan": "",
            "validation_result": {},
            "retry_count": 0,
            "final_output": None,
            "error": None,
        })
        if result.get("error"):
            raise HTTPException(status_code=500, detail=result["error"])
        return result["final_output"]
    except Exception as e:
        logger.error(f"Workflow error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health-plans/{user_id}")
def get_user_plans(user_id: int, db: Session = Depends(get_db)):
    plans = db.query(HealthPlan).filter(
        HealthPlan.user_id == user_id,
        HealthPlan.is_active == True
    ).order_by(HealthPlan.created_at.desc()).all()
    return [
        {
            "id": p.id,
            "created_at": p.created_at,
            "validation_status": p.validation_status,
            "attempts": p.generation_attempts
        }
        for p in plans
    ]


# ── KNOWLEDGE SEARCH ───────────────────────────
@router.post("/knowledge/search")
def search_knowledge(req: SearchRequest):
    embeddings = OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key
    )
    db = PGVector(
        collection_name=settings.collection_name,
        connection=settings.database_url,
        embeddings=embeddings
    )
    kwargs = {"k": req.k}
    if req.category:
        kwargs["filter"] = {"category": req.category}
    docs = db.similarity_search(req.query, **kwargs)
    return [
        {
            "content": d.page_content,
            "source": d.metadata.get("filename", "?"),
            "category": d.metadata.get("category", "?"),
        }
        for d in docs
    ]