# src/mcp_server.py
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from sqlalchemy.orm import Session
from src.config import settings
from src.database import SessionLocal
from src.models import Assessment, HealthPlan, User
import asyncio, json, logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load knowledge base once when server starts
embeddings = OpenAIEmbeddings(
    model=settings.openai_embedding_model,
    api_key=settings.openai_api_key
)
knowledge_db = PGVector(
    collection_name=settings.collection_name,
    connection=settings.database_url,    # ← changed from connection_string
    embeddings=embeddings                # ← changed from embedding_function
)

# Create the MCP server
server = Server("aura-clinical-tools")


# Tell the LLM what tools exist
@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="search_clinical_knowledge",
            description="""Search the Aura clinical knowledge base containing
            Ayurveda protocols, nutrition guidelines, sleep science, and
            exercise recommendations. Use this to find evidence-based
            recommendations for any health condition or symptom.
            Always call this before generating a health plan.""",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The health topic to search. E.g: 'PCOS diet' or 'sleep hormonal imbalance'"
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional filter: ayurveda, nutrition, sleep, exercise"
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="get_client_assessment",
            description="""Retrieve a client's full health assessment from the
            database. Returns symptoms, diet type, sleep hours, exercise habits,
            stress level, and health goals.
            Always call this first when working with a specific client.""",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "The user ID from the database"
                    }
                },
                "required": ["user_id"]
            }
        ),
        types.Tool(
            name="validate_health_plan",
            description="""Validate that a health plan contains all 4 required
            sections: diet, exercise, sleep, and supplements.
            Call this after generating a plan to check completeness.
            Returns pass or fail per section and overall verdict.""",
            inputSchema={
                "type": "object",
                "properties": {
                    "plan_text": {
                        "type": "string",
                        "description": "The full health plan text to validate"
                    }
                },
                "required": ["plan_text"]
            }
        ),
        types.Tool(
            name="save_health_plan",
            description="""Save a validated health plan to the database.
            Call this only after validate_health_plan returns is_complete true.
            Returns the saved plan ID.""",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_id": {"type": "integer"},
                    "assessment_id": {"type": "integer"},
                    "plan_text": {"type": "string"},
                    "validation_details": {"type": "object"}
                },
                "required": ["user_id", "plan_text"]
            }
        ),
    ]


# What each tool actually does when called
@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:

    # TOOL 1: Search knowledge base
    if name == "search_clinical_knowledge":
        query = arguments["query"]
        category = arguments.get("category")
        search_kwargs = {"k": settings.retrieval_k}
        if category:
            search_kwargs["filter"] = {"category": category}
        docs = knowledge_db.similarity_search(query, **search_kwargs)
        if not docs:
            return [types.TextContent(type="text", text="No relevant knowledge found.")]
        results = []
        for i, doc in enumerate(docs, 1):
            cat = doc.metadata.get("category", "general")
            src = doc.metadata.get("filename", "unknown")
            results.append(f"[Result {i} | {cat} | {src}]\n{doc.page_content}")
        return [types.TextContent(type="text", text="\n\n---\n\n".join(results))]

    # TOOL 2: Get client assessment from database
    elif name == "get_client_assessment":
        user_id = arguments["user_id"]
        db: Session = SessionLocal()
        try:
            user = db.query(User).filter(User.id == user_id).first()
            assessment = db.query(Assessment)\
                .filter(Assessment.user_id == user_id)\
                .order_by(Assessment.created_at.desc())\
                .first()
            if not assessment:
                return [types.TextContent(type="text",
                    text=json.dumps({"error": f"No assessment for user {user_id}"}))]
            data = {
                "user_id": user_id,
                "name": user.name if user else "Unknown",
                "assessment_id": assessment.id,
                "primary_concern": assessment.primary_concern,
                "symptoms": assessment.symptoms,
                "diet_type": assessment.diet_type,
                "sleep_hours": assessment.sleep_hours,
                "exercise_frequency": assessment.exercise_frequency,
                "stress_level": assessment.stress_level,
                "health_goals": assessment.health_goals,
                "cycle_regularity": assessment.cycle_regularity,
            }
            return [types.TextContent(type="text", text=json.dumps(data, indent=2))]
        finally:
            db.close()

    # TOOL 3: Validate health plan
    elif name == "validate_health_plan":
        plan = arguments["plan_text"].lower()
        required = {
            "diet_plan": ["diet", "food", "meal", "nutrition", "eat"],
            "exercise_protocol": ["exercise", "yoga", "walk", "workout", "movement"],
            "sleep_recommendations": ["sleep", "bedtime", "rest"],
            "supplements_herbs": ["supplement", "herb", "vitamin",
                                  "shatavari", "ashwagandha", "magnesium"]
        }
        sections = {
            s: "PRESENT" if any(k in plan for k in kw) else "MISSING"
            for s, kw in required.items()
        }
        missing = [k for k, v in sections.items() if v == "MISSING"]
        result = {
            "is_complete": len(missing) == 0,
            "sections": sections,
            "missing_sections": missing,
            "verdict": "APPROVED" if len(missing) == 0
                       else f"INCOMPLETE — add: {', '.join(missing)}"
        }
        return [types.TextContent(type="text", text=json.dumps(result, indent=2))]

    # TOOL 4: Save health plan to database
    elif name == "save_health_plan":
        db: Session = SessionLocal()
        try:
            plan = HealthPlan(
                user_id=arguments["user_id"],
                assessment_id=arguments.get("assessment_id"),
                plan_content=arguments["plan_text"],
                validation_status="approved",
                validation_details=arguments.get("validation_details", {}),
            )
            db.add(plan)
            db.commit()
            db.refresh(plan)
            return [types.TextContent(type="text",
                text=json.dumps({"plan_id": plan.id, "status": "saved"}))]
        finally:
            db.close()

    return [types.TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )

if __name__ == "__main__":
    asyncio.run(main())