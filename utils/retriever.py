import streamlit as st

from langchain_classic.retrievers import (
    EnsembleRetriever,
    ContextualCompressionRetriever,
)

from langchain_community.retrievers import (
    BM25Retriever,
)

from langchain_community.cross_encoders import (
    HuggingFaceCrossEncoder,
)

from langchain_classic.retrievers.document_compressors import (
    CrossEncoderReranker,
)


@st.cache_resource
def get_cross_encoder():

    return HuggingFaceCrossEncoder(
        model_name=
        "BAAI/bge-reranker-base"
    )


def build_retriever(
    vectorstore,
    splits,
):

    bm25 = (
        BM25Retriever
        .from_documents(
            splits
        )
    )

    bm25.k = 10

    faiss = (
        vectorstore.as_retriever(
            search_kwargs={
                "k": 10
            }
        )
    )

    hybrid = EnsembleRetriever(
        retrievers=[
            bm25,
            faiss,
        ],
        weights=[
            0.4,
            0.6,
        ]
    )

    reranker = (
        CrossEncoderReranker(
            model=
            get_cross_encoder(),
            top_n=5,
        )
    )

    return (
        ContextualCompressionRetriever(
            base_retriever=hybrid,
            base_compressor=reranker,
        )
    )