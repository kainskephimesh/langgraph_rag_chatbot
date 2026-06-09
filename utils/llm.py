import os
import streamlit as st

from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings,
)


@st.cache_resource
def get_llm():

    return AzureChatOpenAI(
        azure_endpoint=os.getenv(
            "AZURE_OPENAI_ENDPOINT"
        ),
        api_key=os.getenv(
            "AZURE_OPENAI_API_KEY"
        ),
        api_version="2025-01-01-preview",
        deployment_name="gpt-4.1",
        temperature=0,
        streaming=True,
    )


@st.cache_resource
def get_embeddings():

    return AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv(
            "AZURE_OPENAI_ENDPOINT"
        ),
        api_key=os.getenv(
            "AZURE_OPENAI_API_KEY"
        ),
        api_version="2025-01-01-preview",
        model="text-embedding-ada-002",
    )