import json

from datetime import datetime

from utils.mongo import db

# Separate collection for per-user persistent facts
user_memory_col = db["user_memory"]


def get_user_facts(user_id: str) -> dict:
    """Return the stored facts dict for a user.

    Example return value:
    {
        "name": "xyz",
        "location": "Delhi",
        "occupation": "engineer"
    }
    Returns {} if no facts stored yet.
    """

    doc = user_memory_col.find_one(
        {"user_id": user_id}
    )

    if doc:
        return doc.get("facts", {})

    return {}


def update_user_facts(
    user_id: str,
    new_facts: dict,
):
    """Merge new_facts into the user's existing
    facts store. Existing keys are overwritten
    only if the new value is non-empty.
    """

    if not new_facts:
        return

    # Load existing facts
    existing = get_user_facts(user_id)

    # Merge: only update keys that have real values
    merged = {**existing}
    for key, value in new_facts.items():
        if value and str(value).strip():
            merged[key] = value

    user_memory_col.update_one(
        {"user_id": user_id},
        {
            "$set": {
                "facts": merged,
                "updated_at": datetime.utcnow(),
            },
            "$setOnInsert": {
                "user_id": user_id,
                "created_at": datetime.utcnow(),
            },
        },
        upsert=True,
    )


def format_facts_for_prompt(facts: dict) -> str:
    """Convert the facts dict into a readable
    string for injection into the system prompt.

    Returns None if facts is empty.
    """

    if not facts:
        return None

    lines = []
    for key, value in facts.items():
        # Capitalize key for readability
        label = key.replace("_", " ").capitalize()
        lines.append(f"  - {label}: {value}")

    return "\n".join(lines)


def extract_facts_from_turn(
    user_message: str,
    ai_response: str,
    llm,
) -> dict:
    """Use the LLM to silently extract any new
    personal facts revealed by the user in this
    conversation turn.

    Returns a dict of extracted facts, e.g.:
    {"name": "Himesh", "location": "Delhi"}
    Returns {} if nothing useful was found.
    """

    extraction_prompt = (
        "You are a user profile extractor. "
        "Given the following conversation turn, "
        "extract any personal facts the user "
        "explicitly revealed about themselves "
        "(e.g. name, location, occupation, age, "
        "interests, preferences, language, etc.).\n\n"
        "Rules:\n"
        "- Only extract facts the USER stated "
        "about themselves, not general questions.\n"
        "- Return a valid JSON object with "
        "snake_case keys and string values.\n"
        "- Return {} if nothing personal was shared.\n"
        "- Do NOT invent or assume anything.\n\n"
        f"User message: {user_message}\n\n"
        f"AI response: {ai_response}\n\n"
        "Extracted facts (JSON only, no explanation):"
    )

    try:
        from langchain_core.messages import HumanMessage

        response = llm.invoke(
            [HumanMessage(content=extraction_prompt)]
        )

        content = response.content.strip()

        # Strip markdown code fences if present
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(
                line for line in lines
                if not line.startswith("```")
            ).strip()

        facts = json.loads(content)

        if isinstance(facts, dict):
            return facts

        return {}

    except Exception:
        # Silently fail — never break the main flow
        return {}
