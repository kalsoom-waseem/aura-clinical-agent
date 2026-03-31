# src/workflow.py
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from typing import TypedDict, Optional
from sqlalchemy.orm import Session
from src.config import settings
from src.database import SessionLocal
from src.models import Assessment, HealthPlan, User
import json, logging

logger = logging.getLogger(__name__)

# ─────────────────────────────────────
# STATE — shared memory between nodes
# ─────────────────────────────────────
class ClinicalState(TypedDict):
    user_id: int
    assessment_id: Optional[int]
    client_data: Optional[dict]
    knowledge_context: str
    health_plan: str
    validation_result: dict
    retry_count: int
    final_output: Optional[dict]
    error: Optional[str]

# ─────────────────────────────────────
# SETUP LLM AND KNOWLEDGE DB
# ─────────────────────────────────────
llm = ChatOpenAI(
    model=settings.openai_model,
    api_key=settings.openai_api_key,
    temperature=0.3
)

embeddings = OpenAIEmbeddings(
    model=settings.openai_embedding_model,
    api_key=settings.openai_api_key
)

knowledge_db = PGVector(
    collection_name=settings.collection_name,
    connection=settings.database_url,
    embeddings=embeddings
)

# ─────────────────────────────────────
# NODE 1 — fetch client from database
# ─────────────────────────────────────
def fetch_client_node(state: ClinicalState) -> dict:
    logger.info(f"[Node 1] Fetching client {state['user_id']}")
    db: Session = SessionLocal()
    try:
        user = db.query(User).filter(
            User.id == state["user_id"]
        ).first()

        assessment = db.query(Assessment).filter(
            Assessment.user_id == state["user_id"]
        ).order_by(Assessment.created_at.desc()).first()

        if not assessment:
            return {"error": f"No assessment found for user {state['user_id']}"}

        client_data = {
            "name": user.name if user else "Client",
            "assessment_id": assessment.id,
            "primary_concern": assessment.primary_concern,
            "symptoms": assessment.symptoms or [],
            "diet_type": assessment.diet_type,
            "sleep_hours": assessment.sleep_hours,
            "exercise_frequency": assessment.exercise_frequency,
            "stress_level": assessment.stress_level,
            "health_goals": assessment.health_goals or [],
        }
        return {
            "client_data": client_data,
            "assessment_id": assessment.id
        }
    finally:
        db.close()


# ─────────────────────────────────────
# NODE 2 — search knowledge base (RAG)
# ─────────────────────────────────────
def search_knowledge_node(state: ClinicalState) -> dict:
    logger.info("[Node 2] Searching knowledge base")
    client = state["client_data"]
    concern = client["primary_concern"]

    # Run multiple targeted searches to cover all aspects
    queries = [
        concern,
        f"{concern} diet {client.get('diet_type', '')}",
        f"{concern} sleep recommendations",
        f"Ayurveda {concern}",
        f"exercise {concern}",
    ]

    seen = set()
    all_chunks = []

    for query in queries:
        docs = knowledge_db.similarity_search(query, k=2)
        for doc in docs:
            # deduplicate chunks
            key = doc.page_content[:50]
            if key not in seen:
                seen.add(key)
                cat = doc.metadata.get("category", "general")
                src = doc.metadata.get("filename", "?")
                all_chunks.append(
                    f"[{cat.upper()} | {src}]\n{doc.page_content}"
                )

    context = "\n\n---\n\n".join(all_chunks[:8])
    logger.info(f"[Node 2] Retrieved {len(all_chunks)} unique chunks")
    return {"knowledge_context": context}


# ─────────────────────────────────────
# NODE 3 — generate health plan
# ─────────────────────────────────────
def generate_plan_node(state: ClinicalState) -> dict:
    retry = state.get("retry_count", 0)
    logger.info(f"[Node 3] Generating plan (attempt {retry + 1})")

    client = state["client_data"]

    # On retry — tell LLM exactly what is missing
    missing_note = ""
    if retry > 0 and state.get("validation_result", {}).get("missing_sections"):
        missing = state["validation_result"]["missing_sections"]
        missing_note = f"\n\nCRITICAL: Your previous plan was missing: {missing}. You MUST include all of them with clear headings."

    prompt = ChatPromptTemplate.from_template("""
You are an integrative health practitioner at Aura Fem Health.
Create a personalised 4-week health plan combining Ayurveda,
modern medicine, and positive psychology.

CLIENT:
Name: {name}
Primary concern: {concern}
Symptoms: {symptoms}
Diet type: {diet_type}
Sleep: {sleep_hours} hours/night
Exercise: {exercise_frequency}
Stress: {stress_level}
Goals: {health_goals}

CLINICAL KNOWLEDGE (base all recommendations on this):
{knowledge_context}

YOUR PLAN MUST HAVE ALL 4 SECTIONS WITH THESE EXACT HEADINGS:

## DIET PLAN
(specific foods, what to avoid, meal timing)

## EXERCISE PROTOCOL
(type, duration, frequency)

## SLEEP RECOMMENDATIONS
(bedtime routine, sleep window, specific tips)

## SUPPLEMENTS & HERBS
(specific names, dosages, timing)

Be specific and personalised. Use the clinical knowledge provided.{missing_note}
""")

    response = llm.invoke(prompt.format_messages(
        name=client.get("name", "Client"),
        concern=client.get("primary_concern", ""),
        symptoms=", ".join(client.get("symptoms", [])),
        diet_type=client.get("diet_type", ""),
        sleep_hours=client.get("sleep_hours", ""),
        exercise_frequency=client.get("exercise_frequency", ""),
        stress_level=client.get("stress_level", ""),
        health_goals=", ".join(client.get("health_goals", [])),
        knowledge_context=state["knowledge_context"],
        missing_note=missing_note
    ))

    return {
        "health_plan": response.content,
        "retry_count": retry + 1
    }


# ─────────────────────────────────────
# NODE 4 — validate the plan
# ─────────────────────────────────────
def validate_plan_node(state: ClinicalState) -> dict:
    logger.info("[Node 4] Validating health plan")
    plan = state["health_plan"].lower()

    required = {
        "diet_plan": ["diet", "food", "meal", "nutrition", "eat"],
        "exercise_protocol": ["exercise", "yoga", "walk", "workout", "movement"],
        "sleep_recommendations": ["sleep", "bedtime", "rest"],
        "supplements_herbs": [
            "supplement", "herb", "vitamin",
            "shatavari", "ashwagandha", "magnesium"
        ]
    }

    sections = {
        s: "PRESENT" if any(k in plan for k in kw) else "MISSING"
        for s, kw in required.items()
    }
    missing = [k for k, v in sections.items() if v == "MISSING"]

    result = {
        "is_complete": len(missing) == 0,
        "sections": sections,
        "missing_sections": missing
    }

    logger.info(
        f"[Node 4] {'PASSED' if result['is_complete'] else 'FAILED: ' + str(missing)}"
    )
    return {"validation_result": result}


# ─────────────────────────────────────
# NODE 5 — save to database
# ─────────────────────────────────────
def save_plan_node(state: ClinicalState) -> dict:
    logger.info("[Node 5] Saving plan to PostgreSQL")
    db: Session = SessionLocal()
    try:
        plan = HealthPlan(
            user_id=state["user_id"],
            assessment_id=state.get("assessment_id"),
            plan_content=state["health_plan"],
            validation_status="approved",
            validation_details=state["validation_result"],
            generation_attempts=state.get("retry_count", 1),
        )
        db.add(plan)
        db.commit()
        db.refresh(plan)

        return {
            "final_output": {
                "plan_id": plan.id,
                "user_id": state["user_id"],
                "client_name": state["client_data"].get("name"),
                "health_plan": state["health_plan"],
                "validation": state["validation_result"],
                "attempts": state.get("retry_count", 1),
            }
        }
    finally:
        db.close()


# ─────────────────────────────────────
# CONDITIONAL EDGE — the eval loop
# ─────────────────────────────────────
def should_retry_or_save(state: ClinicalState) -> str:
    validation = state.get("validation_result", {})
    retries = state.get("retry_count", 0)

    if validation.get("is_complete"):
        logger.info("[Decision] Plan complete → saving")
        return "save"
    elif retries >= 3:
        logger.warning("[Decision] Max retries reached → saving anyway")
        return "save"
    else:
        logger.info(f"[Decision] Incomplete → retrying (attempt {retries + 1})")
        return "retry"


# ─────────────────────────────────────
# BUILD THE GRAPH
# ─────────────────────────────────────
def build_workflow():
    graph = StateGraph(ClinicalState)

    # Add nodes
    graph.add_node("fetch_client",    fetch_client_node)
    graph.add_node("search_knowledge", search_knowledge_node)
    graph.add_node("generate_plan",   generate_plan_node)
    graph.add_node("validate_plan",   validate_plan_node)
    graph.add_node("save_plan",       save_plan_node)

    # Fixed edges — always in this order
    graph.set_entry_point("fetch_client")
    graph.add_edge("fetch_client",    "search_knowledge")
    graph.add_edge("search_knowledge", "generate_plan")
    graph.add_edge("generate_plan",   "validate_plan")
    graph.add_edge("save_plan",        END)

    # Conditional edge — the evaluation loop
    graph.add_conditional_edges(
        "validate_plan",
        should_retry_or_save,
        {
            "save":  "save_plan",
            "retry": "generate_plan"
        }
    )

    return graph.compile()


# Create the workflow instance
workflow = build_workflow()


# ─────────────────────────────────────
# TEST — run directly to verify
# ─────────────────────────────────────
if __name__ == "__main__":
    from src.database import init_db
    from src.models import User, Assessment

    init_db()

    db = SessionLocal()
    try:
        # Check if test user already exists — use it if so
        user = db.query(User).filter(
            User.email == "test@aura.com"
        ).first()

        if not user:
            user = User(email="test@aura.com", name="Priya Sharma")
            db.add(user)
            db.commit()
            db.refresh(user)
            print(f"Created test user ID: {user.id}")
        else:
            print(f"Using existing user ID: {user.id}")

        # Check if assessment exists for this user
        assessment = db.query(Assessment).filter(
            Assessment.user_id == user.id
        ).first()

        if not assessment:
            assessment = Assessment(
                user_id=user.id,
                primary_concern="PCOS with irregular periods",
                symptoms=["irregular periods", "fatigue", "acne"],
                diet_type="vegetarian",
                sleep_hours=5.5,
                exercise_frequency="rarely",
                stress_level="high",
                health_goals=["regulate periods", "lose weight"]
            )
            db.add(assessment)
            db.commit()
            print(f"Created assessment ID: {assessment.id}")
        else:
            print(f"Using existing assessment ID: {assessment.id}")

    finally:
        db.close()

    # Run the workflow
    print("\nRunning workflow...")
    result = workflow.invoke({
        "user_id": user.id,
        "assessment_id": None,
        "client_data": None,
        "knowledge_context": "",
        "health_plan": "",
        "validation_result": {},
        "retry_count": 0,
        "final_output": None,
        "error": None,
    })

    print("\n=== RESULT ===")
    print(f"Plan ID: {result['final_output']['plan_id']}")
    print(f"Attempts: {result['final_output']['attempts']}")
    print(f"Validation: {result['final_output']['validation']}")
    print(f"\nPlan preview:\n{result['final_output']['health_plan'][:300]}...")