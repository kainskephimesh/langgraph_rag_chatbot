import os
import streamlit as st

from dotenv import load_dotenv

from langchain_community.tools.tavily_search import (
    TavilySearchResults,
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage,
)

from langchain_core.tools import tool

from utils.llm import (
    get_llm,
    get_embeddings,
)

from utils.memory import (
    get_session_history,
)

from utils.vectorstore import (
    load_vectorstore,
)

from utils.retriever import (
    build_retriever,
)

# ==================================================
# ENV
# ==================================================

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "rag-chatbot"

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Chatbot")

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Settings")

    session_id = st.text_input(
        "Session ID",
        value="default_session",
    )

    st.divider()

    st.subheader("Loaded PDFs")

    if os.path.exists("data"):

        pdfs = [
            f
            for f in os.listdir("data")
            if f.endswith(".pdf")
        ]

        for pdf in pdfs:
            st.write(f"📄 {pdf}")

    st.divider()

    if st.button("🗑 Clear Chat"):

        history = get_session_history(
            session_id
        )

        history.clear()

        st.rerun()

# ==================================================
# MODELS
# ==================================================

llm = get_llm()

embeddings = get_embeddings()

# ==================================================
# VECTOR STORE & RETRIEVER
# ==================================================

with st.spinner(
    "Loading knowledge base..."
):

    vectorstore, splits = (
        load_vectorstore(
            embeddings
        )
    )

    retriever = build_retriever(
        vectorstore,
        splits,
    )

# ==================================================
# TOOLS
# ==================================================

tavily_tool = TavilySearchResults(
    max_results=3,
)


@tool
def search_knowledge_base(
    query: str,
) -> str:
    """Search the uploaded PDF documents
    knowledge base. Use this tool for any
    question about the content of uploaded
    documents, papers, or PDFs — such as
    transformers, attention mechanisms,
    or any topic covered in the files."""

    docs = retriever.invoke(query)

    if not docs:
        return "No relevant documents found."

    results = []

    for i, doc in enumerate(docs):

        page = doc.metadata.get(
            "page", "?"
        )
        source = doc.metadata.get(
            "source", "?"
        )

        results.append(
            f"[Chunk {i + 1} | "
            f"Page {page} | "
            f"{source}]\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(results)


# Bind BOTH tools to LLM
all_tools = [
    search_knowledge_base,
    tavily_tool,
]

tool_map = {
    "search_knowledge_base": (
        search_knowledge_base
    ),
    "tavily_search_results_json": (
        tavily_tool
    ),
}

llm_with_tools = llm.bind_tools(
    all_tools
)

# ==================================================
# DISPLAY HISTORY
# ==================================================

history = get_session_history(
    session_id
)

for message in history.messages:

    if message.type == "human":

        with st.chat_message(
            "user"
        ):
            st.markdown(
                message.content
            )

    elif message.type == "ai":

        with st.chat_message(
            "assistant"
        ):
            st.markdown(
                message.content
            )

# ==================================================
# CHAT INPUT
# ==================================================

prompt = st.chat_input(
    "Ask a question..."
)

if prompt:

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.status(
            "⏳ Thinking...",
            expanded=True,
        ) as status:

            # ----- Step 1: Build messages -----
            st.write(
                "🔍 **Step 1:** "
                "Analyzing your query..."
            )

            history = get_session_history(
                session_id
            )

            messages = [
                SystemMessage(
                    content=(
                        "You are a helpful assistant "
                        "with access to two tools:\n\n"
                        "1. **search_knowledge_base** — "
                        "Search the uploaded PDF documents. "
                        "Use this for any question about "
                        "the content of the documents.\n\n"
                        "2. **tavily_search_results_json** — "
                        "Search the internet for real-time "
                        "information. Use this for current "
                        "events, live data, news, weather, "
                        "stock prices, etc.\n\n"
                        "RULES:\n"
                        "- If the query has MULTIPLE parts, "
                        "call the appropriate tool for EACH "
                        "part separately.\n"
                        "- You CAN call both tools in one "
                        "response if needed.\n"
                        "- For greetings or simple chitchat, "
                        "do NOT call any tool.\n"
                        "- Always base your answer on the "
                        "tool results, not your own knowledge."
                    )
                ),
            ]

            for msg in history.messages:
                messages.append(msg)

            messages.append(
                HumanMessage(content=prompt)
            )

            # Show chat history
            chat_msgs = history.messages

            if chat_msgs:
                with st.expander(
                    f"💬 Chat History "
                    f"({len(chat_msgs)} messages)",
                    expanded=False,
                ):
                    for msg in chat_msgs:
                        role = (
                            "🧑 Human"
                            if msg.type == "human"
                            else "🤖 AI"
                        )
                        st.markdown(
                            f"**{role}:**"
                        )
                        st.text(
                            msg.content
                        )
                        st.divider()
            else:
                st.write(
                    "💬 No previous chat history"
                )

            st.markdown(
                f"**📝 Current query:** "
                f"`{prompt}`"
            )

            # ----- Step 2: LLM decides -----
            st.write(
                "🤔 **Step 2:** "
                "LLM deciding which "
                "tool(s) to use..."
            )

            response = (
                llm_with_tools.invoke(
                    messages
                )
            )

            if response.tool_calls:

                # ===== TOOL CALLS PATH =====

                tools_used = set()

                st.write(
                    f"🔧 **Step 3:** "
                    f"Calling "
                    f"{len(response.tool_calls)} "
                    f"tool(s)..."
                )

                messages.append(response)

                for tool_call in (
                    response.tool_calls
                ):
                    tool_name = (
                        tool_call["name"]
                    )
                    tool_args = (
                        tool_call["args"]
                    )

                    tools_used.add(tool_name)

                    st.markdown(
                        f"**Tool:** "
                        f"`{tool_name}` — "
                        f"**Input:** "
                        f"`{tool_args.get('query', tool_args)}`"
                    )

                    # Execute tool
                    selected_tool = (
                        tool_map[tool_name]
                    )

                    tool_result = (
                        selected_tool.invoke(
                            tool_args
                        )
                    )

                    messages.append(
                        ToolMessage(
                            content=str(
                                tool_result
                            ),
                            tool_call_id=(
                                tool_call["id"]
                            ),
                        )
                    )

                    # Display results
                    if tool_name == (
                        "search_knowledge_base"
                    ):
                        with st.expander(
                            "📚 KB Chunks",
                            expanded=False,
                        ):
                            st.text(
                                str(tool_result)
                            )

                    else:
                        with st.expander(
                            "🌐 Web Results",
                            expanded=False,
                        ):
                            if isinstance(
                                tool_result,
                                list,
                            ):
                                for (
                                    i, r
                                ) in enumerate(
                                    tool_result
                                ):
                                    st.markdown(
                                        f"**{i + 1}.** "
                                        f"[{r.get('url', '')}]"
                                        f"({r.get('url', '#')})"
                                    )
                                    st.caption(
                                        r.get(
                                            "content",
                                            "",
                                        )
                                    )
                                    st.divider()
                            else:
                                st.text(
                                    str(
                                        tool_result
                                    )
                                )

                # ----- Generate final answer -----
                st.write(
                    "✍️ **Step 4:** "
                    "Generating final answer..."
                )

                final_response = (
                    llm.invoke(messages)
                )

                answer = (
                    final_response.content
                )

                # Build source label
                has_kb = (
                    "search_knowledge_base"
                    in tools_used
                )
                has_web = (
                    "tavily_search_results_json"
                    in tools_used
                )

                if has_kb and has_web:
                    label = (
                        "📚🌐 Answered from "
                        "Knowledge Base + Web"
                    )
                elif has_kb:
                    label = (
                        "📚 Answered from "
                        "Knowledge Base"
                    )
                else:
                    label = (
                        "🌐 Answered via "
                        "Web Search"
                    )

                # Save to MongoDB
                history.add_message(
                    HumanMessage(
                        content=prompt
                    )
                )

                history.add_message(
                    AIMessage(
                        content=answer
                    )
                )

                status.update(
                    label=label,
                    state="complete",
                    expanded=False,
                )

            else:

                # ===== DIRECT ANSWER =====

                st.write(
                    "💬 **Decision:** "
                    "Direct answer "
                    "(no tools needed)"
                )

                answer = response.content

                # Save to MongoDB
                history.add_message(
                    HumanMessage(
                        content=prompt
                    )
                )

                history.add_message(
                    AIMessage(
                        content=answer
                    )
                )

                status.update(
                    label=(
                        "💬 Direct Answer"
                    ),
                    state="complete",
                    expanded=False,
                )

        # ----- Final answer -----
        st.markdown(answer)