from langchain_core.chat_history import (
    BaseChatMessageHistory,
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)

from utils.mongo import (
    chat_collection,
)
from datetime import datetime

class MongoChatHistory(
    BaseChatMessageHistory
):

    def __init__(
        self,
        session_id: str,
    ):

        self.session_id = (
            session_id
        )

    @property
    def messages(self):

        docs = (
            chat_collection.find(
                {
                    "session_id":
                    self.session_id
                }
            )
            .sort("timestamp", 1)
        )

        messages = []

        for doc in docs:

            if (
                doc["role"]
                == "human"
            ):

                messages.append(
                    HumanMessage(
                        content=
                        doc["content"]
                    )
                )

            else:

                messages.append(
                    AIMessage(
                        content=
                        doc["content"]
                    )
                )

        return messages

    def add_message(self,message,):
        role = (
            "human"
            if message.type
            == "human"
            else "ai"
        )

        chat_collection.insert_one(
            {
                "session_id":
                self.session_id,

                "role":
                role,

                "content":
                message.content,

                "timestamp":
                datetime.utcnow()
            }
        )

    def clear(self):
        chat_collection.delete_many(
            {
                "session_id":
                self.session_id
            }
        )