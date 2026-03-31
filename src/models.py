# src/models.py
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, JSON, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from src.database import Base


# ─────────────────────────────────────────
# USER TABLE
# stores basic user information
# ─────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, nullable=False, index=True)
    name = Column(String, nullable=False)
    created_at = Column(DateTime, server_default=func.now())

    # relationships — lets you do user.assessments to get all assessments
    assessments = relationship("Assessment", back_populates="user")
    health_plans = relationship("HealthPlan", back_populates="user")


# ─────────────────────────────────────────
# ASSESSMENT TABLE
# stores the health questionnaire answers
# ─────────────────────────────────────────
class Assessment(Base):
    __tablename__ = "assessments"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    primary_concern = Column(String, nullable=False)
    symptoms = Column(JSON)
    diet_type = Column(String)
    sleep_hours = Column(Float)
    exercise_frequency = Column(String)
    stress_level = Column(String)
    health_goals = Column(JSON)
    cycle_regularity = Column(String)
    hormone_symptoms = Column(JSON)

    created_at = Column(DateTime, server_default=func.now())
    user = relationship("User", back_populates="assessments")


# ─────────────────────────────────────────
# HEALTH PLAN TABLE
# stores the generated health plans
# ─────────────────────────────────────────
class HealthPlan(Base):
    __tablename__ = "health_plans"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    assessment_id = Column(Integer, ForeignKey("assessments.id"))

    plan_content = Column(Text, nullable=False)
    validation_status = Column(String, default="pending")
    validation_details = Column(JSON)
    generation_attempts = Column(Integer, default=1)
    is_active = Column(Boolean, default=True)

    created_at = Column(DateTime, server_default=func.now())
    user = relationship("User", back_populates="health_plans")


# ─────────────────────────────────────────
# PRACTITIONER TABLE
# stores practitioner information
# ─────────────────────────────────────────
class Practitioner(Base):
    __tablename__ = "practitioners"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, unique=True)
    specialization = Column(String)
    is_active = Column(Boolean, default=True)


# ─────────────────────────────────────────
# BOOKING TABLE
# stores appointments between users and practitioners
# ─────────────────────────────────────────
class Booking(Base):
    __tablename__ = "bookings"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    practitioner_id = Column(Integer, ForeignKey("practitioners.id"))
    scheduled_at = Column(DateTime, nullable=False)
    status = Column(String, default="scheduled")
    notes = Column(Text)
    created_at = Column(DateTime, server_default=func.now())


# ─────────────────────────────────────────
# KNOWLEDGE CHUNK TABLE
# stores RAG embeddings inside PostgreSQL
# this is the pgvector table
# ─────────────────────────────────────────
class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"

    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    source = Column(String)
    page_number = Column(Integer)
    category = Column(String)

    # this is the vector column — stores 1536 numbers per chunk
    # 1536 is the size of OpenAI text-embedding-3-small output
    embedding = Column(Vector(1536))

    created_at = Column(DateTime, server_default=func.now())