import os

from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME")
CHAT_COLLECTION = os.getenv("CHAT_COLLECTION")

print("DATABASE_NAME =", DATABASE_NAME)
print("CHAT_COLLECTION =", CHAT_COLLECTION)

client = MongoClient(MONGODB_URI)

client.admin.command("ping")

db = client[DATABASE_NAME]

chat_collection = db[CHAT_COLLECTION]