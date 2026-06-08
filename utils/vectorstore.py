import hashlib
import json
import os

from pathlib import Path

import streamlit as st

from langchain_community.document_loaders import (
    PyPDFLoader,
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from langchain_community.vectorstores import (
    FAISS,
)


DATA_DIR = "data"

INDEX_DIR = "faiss_index"

HASH_FILE = os.path.join(
    INDEX_DIR,
    "hash.json",
)


def calculate_hash():

    pdfs = sorted(
        Path(DATA_DIR).glob("*.pdf")
    )

    md5 = hashlib.md5()

    for pdf in pdfs:

        with open(pdf, "rb") as f:

            md5.update(
                f.read()
            )

    return md5.hexdigest()


def needs_reindex():

    current_hash = calculate_hash()

    if not os.path.exists(HASH_FILE):
        return True

    with open(HASH_FILE) as f:

        old_hash = json.load(f)["hash"]

    return current_hash != old_hash


def save_hash():

    os.makedirs(
        INDEX_DIR,
        exist_ok=True,
    )

    with open(HASH_FILE, "w") as f:

        json.dump(
            {
                "hash": calculate_hash()
            },
            f,
        )


@st.cache_resource
def load_vectorstore(
    embeddings,
):

    documents = []

    pdfs = list(
        Path(DATA_DIR).glob("*.pdf")
    )

    if len(pdfs) == 0:

        raise Exception(
            "No PDFs found in data folder"
        )

    for pdf in pdfs:

        loader = PyPDFLoader(
            str(pdf)
        )

        documents.extend(
            loader.load()
        )

    splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
        )
    )

    splits = splitter.split_documents(
        documents
    )

    if (
        needs_reindex()
        or
        not os.path.exists(INDEX_DIR)
    ):

        vectorstore = (
            FAISS.from_documents(
                splits,
                embeddings,
            )
        )

        vectorstore.save_local(
            INDEX_DIR
        )

        save_hash()

    else:

        vectorstore = (
            FAISS.load_local(
                INDEX_DIR,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        )

    return vectorstore, splits