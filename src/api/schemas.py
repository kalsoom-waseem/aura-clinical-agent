# src/api/schemas.py
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

class UserCreate(BaseModel):
    email: str
    name: str

class UserResponse(BaseModel):
    id: int
    email: str
    name: str
    class Config:
        from_attributes = True

class AssessmentCreate(BaseModel):
    user_id: int
    primary_concern: str
    symptoms: List[str] = []
    diet_type: str
    sleep_hours: float
    exercise_frequency: str
    stress_level: str
    health_goals: List[str] = []
    cycle_regularity: Optional[str] = None
    hormone_symptoms: Optional[List[str]] = []

class AssessmentResponse(BaseModel):
    id: int
    user_id: int
    primary_concern: str
    created_at: datetime
    class Config:
        from_attributes = True

class GeneratePlanRequest(BaseModel):
    user_id: int

class GeneratePlanResponse(BaseModel):
    plan_id: int
    user_id: int
    client_name: str
    health_plan: str
    validation: dict
    attempts: int

class SearchRequest(BaseModel):
    query: str
    category: Optional[str] = None
    k: int = 4