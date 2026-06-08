import uuid

from datetime import datetime

from utils.mongo import db


# Separate collection just for chat metadata
# (not messages — those stay in chat_collection)
chats_col = db["chat_sessions"]


def get_user_chats(user_id: str) -> list:
    """Return all chats for a user, newest first."""

    return list(
        chats_col.find(
            {"user_id": user_id},
            sort=[("updated_at", -1)],
        )
    )


def create_new_chat(user_id: str) -> str:
    """Create a new chat thread for a user.

    Returns the new thread_id.
    """

    thread_id = (
        f"{user_id}_"
        f"{uuid.uuid4().hex[:10]}"
    )

    chats_col.insert_one({
        "user_id": user_id,
        "thread_id": thread_id,
        "title": "New Chat",
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
        "message_count": 0,
    })

    return thread_id


def update_chat_after_message(
    thread_id: str,
    first_message: str,
    message_count: int,
):
    """Update title (from first message) and timestamp."""

    # Title = first 45 chars of the first human message
    title = (
        first_message[:45] + "..."
        if len(first_message) > 45
        else first_message
    )

    chats_col.update_one(
        {"thread_id": thread_id},
        {
            "$set": {
                "updated_at": datetime.utcnow(),
                "message_count": message_count,
            },
            # Only set title if it is still "New Chat"
            "$setOnInsert": {},
        },
    )

    # Update title only if still default
    doc = chats_col.find_one(
        {"thread_id": thread_id}
    )

    if doc and doc.get("title") == "New Chat":
        chats_col.update_one(
            {"thread_id": thread_id},
            {"$set": {"title": title}},
        )


def delete_chat(
    thread_id: str,
    user_id: str,
):
    """Delete chat metadata and all its messages."""

    from utils.mongo import chat_collection

    # Remove chat metadata
    chats_col.delete_one(
        {
            "thread_id": thread_id,
            "user_id": user_id,
        }
    )

    # Remove all messages for this thread
    chat_collection.delete_many(
        {"session_id": thread_id}
    )


def get_chat(thread_id: str) -> dict:
    """Get a single chat document by thread_id."""

    return chats_col.find_one(
        {"thread_id": thread_id}
    )
