from utils.mongo_history import (
    MongoChatHistory
)


def get_session_history(
    session_id: str,
):

    return MongoChatHistory(
        session_id
    )