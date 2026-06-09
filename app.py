import os
import json
import time
import requests
import streamlit as st

from typing import Annotated, Set
from typing_extensions import TypedDict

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

from langchain_core.runnables import RunnableConfig

from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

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

from utils.chat_store import (
    get_user_chats,
    create_new_chat,
    update_chat_after_message,
    delete_chat,
)

from utils.user_memory import (
    get_user_facts,
    update_user_facts,
    format_facts_for_prompt,
    extract_facts_from_turn,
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

# ==================================================
# SESSION STATE DEFAULTS
# ==================================================

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "current_thread_id" not in st.session_state:
    st.session_state.current_thread_id = None

# ==================================================
# USER LOGIN SCREEN
# ==================================================

if st.session_state.user_id is None:

    st.title("📚 RAG Chatbot")
    st.markdown("### 👤 Enter your username to start")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:

        st.markdown("")

        username_input = st.text_input(
            "Username",
            placeholder="e.g. alice, bob ...",
            label_visibility="collapsed",
        )

        if st.button(
            "🚀 Start Chatting",
            use_container_width=True,
            type="primary",
        ):
            if username_input.strip():
                st.session_state.user_id = (
                    username_input.strip().lower()
                )
                st.rerun()
            else:
                st.error("Please enter a username.")

    st.stop()

# ==================================================
# MODELS (loaded once per session)
# ==================================================

llm = get_llm()
embeddings = get_embeddings()

# ==================================================
# VECTOR STORE & RETRIEVER
# ==================================================

with st.spinner("Loading knowledge base..."):

    vectorstore, splits = load_vectorstore(
        embeddings
    )

    retriever = build_retriever(
        vectorstore,
        splits,
    )

# ==================================================
# PDF LIST (for system prompt)
# ==================================================

loaded_pdfs = []
if os.path.exists("data"):
    loaded_pdfs = [
        f for f in os.listdir("data")
        if f.endswith(".pdf")
    ]

# ==================================================
# TOOLS
# ==================================================

_tavily_tool = TavilySearchResults(max_results=3)


@tool
def tavily_search_results_json(query: str) -> str:
    """Search the internet for ANY external
    information including general knowledge,
    historical facts, definitions, explanations,
    AND real-time or current data (news, weather,
    stock prices, live events)."""

    try:
        results = _tavily_tool.invoke(query)

        if not results:
            return (
                "Web search returned no results "
                f"for query: '{query}'. "
                "Try rephrasing the query."
            )

        return json.dumps(results)

    except Exception as e:
        return (
            f"[ERROR] Web search failed. "
            f"Error type: {type(e).__name__}. "
            f"Details: {str(e)[:300]}."
        )


@tool
def search_knowledge_base(query: str) -> str:
    """Search the uploaded PDF documents
    knowledge base. Use this tool for any
    question about the content of uploaded
    documents, papers, or PDFs."""

    try:
        docs = retriever.invoke(query)

        if not docs:
            return (
                "No relevant documents found "
                f"in the knowledge base for: '{query}'."
            )

        results = []
        for i, doc in enumerate(docs):
            page = doc.metadata.get("page", "?")
            source = doc.metadata.get("source", "?")
            results.append(
                f"[Chunk {i + 1} | Page {page} | {source}]\n"
                f"{doc.page_content}"
            )

        return "\n\n---\n\n".join(results)

    except Exception as e:
        return (
            f"[ERROR] Knowledge base search failed. "
            f"Error type: {type(e).__name__}. "
            f"Details: {str(e)[:300]}."
        )


@tool
def get_weather(location: str) -> str:
    """Get current weather and forecast for a
    specific city or location. Use this tool
    whenever the user asks about weather,
    temperature, humidity, wind, rain, or
    climate conditions for any location."""

    try:
        url = f"https://wttr.in/{location}?format=j1"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        current = data.get("current_condition", [{}])[0]
        temp_c = current.get("temp_C", "N/A")
        temp_f = current.get("temp_F", "N/A")
        humidity = current.get("humidity", "N/A")
        wind_speed = current.get("windspeedKmph", "N/A")
        wind_dir = current.get("winddir16Point", "N/A")
        feels_like = current.get("FeelsLikeC", "N/A")
        visibility = current.get("visibility", "N/A")
        pressure = current.get("pressure", "N/A")
        uv_index = current.get("uvIndex", "N/A")
        desc_list = current.get("weatherDesc", [{}])
        description = (
            desc_list[0].get("value", "N/A")
            if desc_list else "N/A"
        )

        area = data.get("nearest_area", [{}])[0]
        area_name = (
            area.get("areaName", [{}])[0].get("value", location)
        )
        country = area.get("country", [{}])[0].get("value", "")
        region = area.get("region", [{}])[0].get("value", "")

        result = (
            f"=== Weather for {area_name}, {region}, {country} ===\n"
            f"Condition: {description}\n"
            f"Temperature: {temp_c}°C ({temp_f}°F)\n"
            f"Feels Like: {feels_like}°C\n"
            f"Humidity: {humidity}%\n"
            f"Wind: {wind_speed} km/h ({wind_dir})\n"
            f"Visibility: {visibility} km\n"
            f"Pressure: {pressure} mb\n"
            f"UV Index: {uv_index}\n"
        )

        forecast = data.get("weather", [])
        if forecast:
            result += "\n=== 3-Day Forecast ===\n"
            for day in forecast[:3]:
                date = day.get("date", "N/A")
                max_t = day.get("maxtempC", "N/A")
                min_t = day.get("mintempC", "N/A")
                day_desc = (
                    day.get("hourly", [{}])[4]
                    .get("weatherDesc", [{}])[0]
                    .get("value", "N/A")
                )
                result += (
                    f"{date}: {day_desc}, "
                    f"{min_t}°C - {max_t}°C\n"
                )

        return result

    except requests.exceptions.Timeout:
        return (
            f"[ERROR] Weather request timed out for '{location}'. "
            f"Try tavily_search_results_json instead."
        )
    except requests.exceptions.HTTPError as e:
        return (
            f"[ERROR] Weather API error for '{location}': {str(e)[:200]}. "
            f"Try tavily_search_results_json as fallback."
        )
    except Exception as e:
        return (
            f"[ERROR] Weather lookup failed for '{location}'. "
            f"Error type: {type(e).__name__}. "
            f"Details: {str(e)[:200]}. "
            f"Try tavily_search_results_json instead."
        )


# ==================================================
# LANGGRAPH STATE
# ==================================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    tools_used: Set[str]


# ==================================================
# TOOL MAP
# ==================================================

all_tools = [
    search_knowledge_base,
    tavily_search_results_json,
    get_weather,
]

tool_map = {t.name: t for t in all_tools}
llm_with_tools = llm.bind_tools(all_tools)

# ==================================================
# LANGGRAPH NODES
# ==================================================


def agent_node(state: AgentState, config: RunnableConfig) -> dict:
    """LLM reasoning node."""
    response = llm_with_tools.invoke(state["messages"], config=config)
    return {"messages": [response]}


def tools_node(state: AgentState) -> dict:
    """Custom tool execution node with error handling."""
    last_message = state["messages"][-1]
    tool_messages = []
    new_tools_used = set(state.get("tools_used") or set())

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        try:
            tool_fn = tool_map.get(tool_name)
            if tool_fn is None:
                observation = (
                    f"[ERROR] Unknown tool '{tool_name}'. "
                    f"Available: {list(tool_map.keys())}."
                )
            else:
                observation = tool_fn.invoke(tool_args)
        except Exception as e:
            observation = (
                f"[ERROR] Tool '{tool_name}' failed. "
                f"Error type: {type(e).__name__}. "
                f"Details: {str(e)[:300]}."
            )

        tool_messages.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_id,
                name=tool_name,
            )
        )
        new_tools_used.add(tool_name)

    return {
        "messages": tool_messages,
        "tools_used": new_tools_used,
    }


# ==================================================
# ROUTING
# ==================================================


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if (
        hasattr(last_message, "tool_calls")
        and last_message.tool_calls
    ):
        return "tools"
    return "end"


# ==================================================
# BUILD GRAPH
# ==================================================

workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tools_node)
workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "end": END},
)
workflow.add_edge("tools", "agent")

memory_checkpointer = MemorySaver()
app_graph = workflow.compile(
    checkpointer=memory_checkpointer
)


# ==================================================
# SIDEBAR — CHAT HISTORY (ChatGPT style)
# ==================================================

user_id = st.session_state.user_id

with st.sidebar:

    # ---- User header ----
    st.markdown(
        f"### 👤 {user_id.capitalize()}"
    )

    if st.button(
        "🔓 Switch User",
        use_container_width=True,
    ):
        st.session_state.user_id = None
        st.session_state.current_thread_id = None
        st.rerun()

    st.divider()

    # ---- New Chat button ----
    if st.button(
        "➕ New Chat",
        use_container_width=True,
        type="primary",
    ):
        new_tid = create_new_chat(user_id)
        st.session_state.current_thread_id = new_tid
        st.rerun()

    st.divider()

    # ---- Chat list ----
    st.markdown("#### 💬 Your Chats")

    user_chats = get_user_chats(user_id)

    if not user_chats:
        st.caption(
            "No chats yet. Click **➕ New Chat** to begin."
        )
    else:
        for chat in user_chats:
            tid = chat["thread_id"]
            title = chat.get("title", "New Chat")
            msg_count = chat.get("message_count", 0)
            updated = chat.get("updated_at")

            # Highlight the active chat
            is_active = (
                tid == st.session_state.current_thread_id
            )

            col_title, col_del = st.columns(
                [5, 1]
            )

            with col_title:
                btn_label = (
                    f"**› {title}**"
                    if is_active
                    else title
                )
                if st.button(
                    btn_label,
                    key=f"select_{tid}",
                    use_container_width=True,
                ):
                    st.session_state.current_thread_id = (
                        tid
                    )
                    st.rerun()

            with col_del:
                if st.button(
                    "🗑",
                    key=f"del_{tid}",
                    help="Delete this chat",
                ):
                    delete_chat(tid, user_id)
                    # If deleting active chat, reset it
                    if (
                        st.session_state.current_thread_id
                        == tid
                    ):
                        st.session_state.current_thread_id = (
                            None
                        )
                    st.rerun()

            if updated:
                st.caption(
                    f"  🕐 {updated.strftime('%d %b, %H:%M')}"
                    f"  ·  {msg_count // 2} msg(s)"
                )

    st.divider()

    # ---- Loaded PDFs ----
    st.subheader("📄 Loaded PDFs")
    if loaded_pdfs:
        for pdf in loaded_pdfs:
            st.write(f"📄 {pdf}")
    else:
        st.write("No PDFs loaded yet.")

    st.divider()

    # ---- Workflow Graph ----
    st.subheader("🗺️ Workflow Graph")

    with st.expander(
        "View LangGraph Diagram",
        expanded=False,
    ):
        try:
            # Render via mermaid.ink API (no extra deps)
            from langchain_core.runnables.graph import (
                MermaidDrawMethod,
            )

            png_bytes = (
                app_graph.get_graph()
                .draw_mermaid_png(
                    draw_method=MermaidDrawMethod.API,
                )
            )

            st.image(
                png_bytes,
                caption=(
                    "LangGraph: "
                    "START → agent → [tools → agent]* → END"
                ),
                use_container_width=True,
            )

        except Exception as e:
            st.warning(
                f"Could not render graph image: {e}"
            )

        # Always show raw mermaid code as fallback
        with st.expander(
            "📋 Raw Mermaid Code",
            expanded=False,
        ):
            try:
                mermaid_str = (
                    app_graph.get_graph()
                    .draw_mermaid()
                )
                st.code(
                    mermaid_str,
                    language="mermaid",
                )
                st.caption(
                    "Copy and paste this into "
                    "[mermaid.live](https://mermaid.live) "
                    "to view the diagram."
                )
            except Exception as e:
                st.error(
                    f"Could not generate mermaid: {e}"
                )

# ==================================================
# MAIN AREA — Require an active chat
# ==================================================

st.title("📚 RAG Chatbot")

current_thread_id = st.session_state.current_thread_id

if current_thread_id is None:
    st.markdown(
        "### 👈 Select a chat from the sidebar "
        "or click **➕ New Chat** to begin."
    )
    st.stop()

# ==================================================
# DISPLAY CHAT HISTORY FOR CURRENT THREAD
# ==================================================

history = get_session_history(current_thread_id)

for message in history.messages:
    if message.type == "human":
        with st.chat_message("user"):
            st.markdown(message.content)
    elif message.type == "ai":
        with st.chat_message("assistant"):
            st.markdown(message.content)

# ==================================================
# CHAT INPUT
# ==================================================

prompt = st.chat_input("Ask a question...")

if prompt:

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.status(
            "⏳ Thinking...",
            expanded=True,
        ) as status:

            # ---- Step 1: Analyze query ----
            st.write(
                "🔍 **Step 1:** Analyzing your query..."
            )

            history = get_session_history(
                current_thread_id
            )

            # Load persistent user facts (cross-chat memory)
            user_facts = get_user_facts(user_id)
            facts_str = format_facts_for_prompt(user_facts)

            # Build PDF context for system prompt
            if loaded_pdfs:
                pdf_list_str = "\n".join(
                    f"  - {p}" for p in loaded_pdfs
                )
                kb_description = (
                    f"The knowledge base contains:\n"
                    f"{pdf_list_str}\n\n"
                    f"ALWAYS call search_knowledge_base "
                    f"for questions related to these docs."
                )
            else:
                kb_description = (
                    "No PDFs are currently loaded. "
                    "You CANNOT use search_knowledge_base."
                )

            # Build user context block for system prompt
            if facts_str:
                user_context_block = (
                    "=== KNOWN USER INFORMATION ===\n"
                    "The following facts are known about "
                    "this user from previous conversations. "
                    "Use them to personalize your responses "
                    "(e.g. address them by name):\n"
                    f"{facts_str}\n\n"
                )
            else:
                user_context_block = ""

            system_prompt = SystemMessage(
                content=(
                    "You are a helpful assistant with "
                    "access to three tools. You MUST "
                    "follow these rules STRICTLY:\n\n"
                    f"{user_context_block}"

                    "=== TOOLS ===\n"
                    "1. **search_knowledge_base** — "
                    "Searches the uploaded PDF documents.\n"
                    "2. **tavily_search_results_json** — "
                    "Searches the internet for general "
                    "knowledge, real-time data, news, etc.\n"
                    "3. **get_weather** — Gets current "
                    "weather and 3-day forecast for any "
                    "location.\n\n"

                    "=== KNOWLEDGE BASE CONTENTS ===\n"
                    f"{kb_description}\n\n"

                    "=== MANDATORY RULES ===\n"
                    "RULE 1: NEVER answer factual questions "
                    "from your own training knowledge. "
                    "Always call a tool first.\n"
                    "RULE 2: For topics in the PDFs, call "
                    "search_knowledge_base FIRST.\n"
                    "RULE 3: For real-time or general info "
                    "not in PDFs, call "
                    "tavily_search_results_json.\n"
                    "RULE 4: For multi-topic queries, call "
                    "BOTH tools as needed.\n"
                    "RULE 5: Skip tools ONLY for pure "
                    "greetings or chitchat.\n"
                    "RULE 6: Base your answer ONLY on "
                    "tool results, never training data.\n"
                    "RULE 7 (FALLBACK): If KB returns "
                    "empty/irrelevant results, call "
                    "tavily_search_results_json before "
                    "giving a final answer.\n"
                    "RULE 8 (WEATHER): For any weather "
                    "query, call get_weather FIRST. "
                    "If it returns [ERROR], fall back to "
                    "tavily_search_results_json."
                )
            )

            # Build messages: system + history + query
            messages = [system_prompt]
            for msg in history.messages:
                messages.append(msg)
            messages.append(HumanMessage(content=prompt))

            # Show chat history count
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
                        st.markdown(f"**{role}:**")
                        st.text(msg.content)
                        st.divider()
            else:
                st.write("💬 No previous messages in this chat")

            st.markdown(
                f"**📝 Current query:** `{prompt}`"
            )

            # ---- LangGraph Execution ----
            tools_used = set()
            answer = ""
            iteration = 0
            node_transitions = []
            accumulated_messages = list(messages)
            loop_start_time = time.time()
            phase_start_time = time.time()

            st.divider()
            st.markdown("### 🔁 LangGraph Execution")
            st.caption(
                "🗺️ **Graph:** "
                "`START → agent → [tools → agent]* → END`"
            )

            # Initial state expander
            with st.expander(
                "📋 Initial Graph State",
                expanded=False,
            ):
                st.markdown(
                    f"**Thread ID:** `{current_thread_id}`\n\n"
                    f"**User:** `{user_id}`\n\n"
                    f"**Messages in state:** "
                    f"`{len(accumulated_messages)}`\n\n"
                    f"**tools_used:** `set()` *(empty)*"
                )
                init_data = []
                for m in accumulated_messages:
                    init_data.append({
                        "role": m.type,
                        "content": (
                            str(m.content)[:200] + "..."
                            if len(str(m.content)) > 200
                            else m.content
                        ),
                    })
                st.json(init_data)

            # LangGraph thread config
            graph_config = {
                "configurable": {
                    "thread_id": current_thread_id
                }
            }

            # Stream the graph
            final_answer_container = st.empty()
            streamed_text = ""

            for event in app_graph.stream(
                {
                    "messages": messages,
                    "tools_used": set(),
                },
                config=graph_config,
                stream_mode=["messages", "updates"]
            ):
                if len(event) == 2:
                    stream_type, chunk = event
                else:
                    stream_type = "updates"
                    chunk = event

                # Process raw messages for streaming token-by-token
                if stream_type == "messages":
                    msg_chunk, metadata = chunk
                    # We only stream the final answer from the agent (no tool calls)
                    if metadata.get("langgraph_node") == "agent" and not getattr(msg_chunk, "tool_calls", None):
                        if msg_chunk.content:
                            streamed_text += msg_chunk.content
                            final_answer_container.markdown(streamed_text + "▌")

                # Process state updates for UI logic
                elif stream_type == "updates":
                    # ==============================
                    # AGENT NODE → THINK
                    # ==============================
                    if "agent" in chunk:
                        phase_elapsed = (
                            time.time() - phase_start_time
                        )
                        node_transitions.append("agent")
                        phase_start_time = time.time()

                        for m in chunk["agent"]["messages"]:
                            accumulated_messages.append(m)

                        agent_msg = (
                            chunk["agent"]["messages"][-1]
                        )

                        if agent_msg.tool_calls:
                            iteration += 1
                            st.markdown(
                                f"---\n### 🔄 Iteration {iteration}"
                            )
                            st.caption(
                                f"📍 **Node:** `agent` | "
                                f"**Transition #{len(node_transitions)}** | "
                                f"**Path:** "
                                f"`{' → '.join(node_transitions)}`"
                            )

                            # THINK
                            st.markdown("#### 🧠 THINK")
                            st.caption(
                                "Agent is reasoning about the "
                                "query and deciding what to do."
                            )

                            token_info = ""
                            if (
                                hasattr(
                                    agent_msg, "usage_metadata"
                                )
                                and agent_msg.usage_metadata
                            ):
                                u = agent_msg.usage_metadata
                                token_info = (
                                    f"📊 Input: `{u.get('input_tokens', 0)}` | "
                                    f"Output: `{u.get('output_tokens', 0)}` | "
                                    f"Total: `{u.get('total_tokens', 0)}`"
                                )
                            elif agent_msg.response_metadata.get(
                                "token_usage"
                            ):
                                u = agent_msg.response_metadata[
                                    "token_usage"
                                ]
                                token_info = (
                                    f"📊 Input: `{u.get('prompt_tokens', 0)}` | "
                                    f"Output: `{u.get('completion_tokens', 0)}` | "
                                    f"Total: `{u.get('total_tokens', 0)}`"
                                )

                            model_name = (
                                agent_msg.response_metadata.get(
                                    "model_name", "Azure OpenAI"
                                )
                            )
                            st.caption(
                                f"🤖 **Model:** `{model_name}` | {token_info}"
                            )

                            if agent_msg.content:
                                st.info(
                                    f"💭 **Agent Reasoning:**\n\n"
                                    f"{agent_msg.content}"
                                )
                            else:
                                st.info(
                                    "💭 **Agent Reasoning:** "
                                    "*(Deciding based on context)*"
                                )

                            # ACT
                            st.markdown("#### ⚡ ACT")
                            st.caption(
                                f"Calling "
                                f"{len(agent_msg.tool_calls)} "
                                f"tool(s)."
                            )

                            for tc in agent_msg.tool_calls:
                                tn = tc["name"]
                                ta = tc["args"]
                                tools_used.add(tn)

                                emoji = (
                                    "📚" if tn == "search_knowledge_base"
                                    else "🌤️" if tn == "get_weather"
                                    else "🌐"
                                )
                                label = (
                                    "Knowledge Base"
                                    if tn == "search_knowledge_base"
                                    else "Weather API"
                                    if tn == "get_weather"
                                    else "Web Search (Tavily)"
                                )
                                q = ta.get(
                                    "query",
                                    ta.get("location", str(ta)),
                                )
                                st.markdown(
                                    f"{emoji} **Tool:** `{tn}` ({label})"
                                )
                                st.markdown(
                                    f"📥 **Input:** `{q}`"
                                )
                                st.markdown(
                                    f"🔑 **Call ID:** `{tc['id']}`"
                                )

                            with st.expander(
                                f"⚙️ Raw Agent Message (Iter {iteration})",
                                expanded=False,
                            ):
                                st.json([
                                    {
                                        "role": m.type,
                                        "content": m.content,
                                        "tool_calls": getattr(
                                            m, "tool_calls", None
                                        ),
                                    }
                                    for m in chunk["agent"]["messages"]
                                ])

                            with st.expander(
                                f"🗂️ AgentState (After agent — Iter {iteration})",
                                expanded=False,
                            ):
                                st.markdown(
                                    f"**Node:** `agent`\n\n"
                                    f"**messages:** `{len(accumulated_messages)}`\n\n"
                                    f"**tools_used:** `{tools_used}`\n\n"
                                    f"**Path:** `{' → '.join(node_transitions)}`\n\n"
                                    f"**should_continue →** `'tools'`"
                                )
                                st.json([
                                    {
                                        "index": i,
                                        "type": m.type,
                                        "has_tool_calls": bool(
                                            getattr(m, "tool_calls", None)
                                        ),
                                        "preview": str(m.content)[:100],
                                    }
                                    for i, m in enumerate(
                                        accumulated_messages
                                    )
                                ])

                        else:
                            # Final answer complete, clean up cursor
                            if streamed_text:
                                final_answer_container.markdown(streamed_text)
                                
                            st.markdown("---")
                            st.markdown("### ✅ Final Answer Generation")
                            st.caption(
                                f"📍 **Node:** `agent` (terminal) | "
                                f"**Path:** "
                                f"`{' → '.join(node_transitions)}`"
                            )
                            st.caption(
                                "Agent synthesizing the final response."
                            )

                            token_info = ""
                            if (
                                hasattr(
                                    agent_msg, "usage_metadata"
                                )
                                and agent_msg.usage_metadata
                            ):
                                u = agent_msg.usage_metadata
                                token_info = (
                                    f"Input: `{u.get('input_tokens', 0)}` | "
                                    f"Output: `{u.get('output_tokens', 0)}` | "
                                    f"Total: `{u.get('total_tokens', 0)}`"
                                )
                            elif agent_msg.response_metadata.get(
                                "token_usage"
                            ):
                                u = agent_msg.response_metadata[
                                    "token_usage"
                                ]
                                token_info = (
                                    f"Input: `{u.get('prompt_tokens', 0)}` | "
                                    f"Output: `{u.get('completion_tokens', 0)}` | "
                                    f"Total: `{u.get('total_tokens', 0)}`"
                                )

                            model_name = (
                                agent_msg.response_metadata.get(
                                    "model_name", "Azure OpenAI"
                                )
                            )
                            st.caption(
                                f"🤖 **Model:** `{model_name}` | "
                                f"📊 **Tokens** — {token_info}"
                            )

                            if agent_msg.content:
                                st.success("✍️ **Final answer ready!**")
                                answer = agent_msg.content

                        with st.expander(
                            "⚙️ Raw Final Answer Payload",
                            expanded=False,
                        ):
                            st.json([
                                {
                                    "role": m.type,
                                    "content": m.content,
                                    "tool_calls": getattr(
                                        m, "tool_calls", None
                                    ),
                                }
                                for m in chunk["agent"]["messages"]
                            ])

                        with st.expander(
                            "🗂️ Final AgentState",
                            expanded=False,
                        ):
                            total_time = (
                                time.time() - loop_start_time
                            )
                            st.markdown(
                                f"**Final Node:** `agent` (terminal)\n\n"
                                f"**should_continue →** `'end'` → END\n\n"
                                f"**Total messages:** "
                                f"`{len(accumulated_messages)}`\n\n"
                                f"**tools_used:** `{tools_used}`\n\n"
                                f"**Full Path:** "
                                f"`{' → '.join(node_transitions)} → END`\n\n"
                                f"**Iterations:** `{iteration}`\n\n"
                                f"**Execution Time:** `{total_time:.2f}s`\n\n"
                                f"**Thread ID:** `{current_thread_id}`\n\n"
                                f"**User:** `{user_id}`"
                            )
                            st.json([
                                {
                                    "index": i,
                                    "type": m.type,
                                    "name": getattr(m, "name", None),
                                    "has_tool_calls": bool(
                                        getattr(m, "tool_calls", None)
                                    ),
                                    "content_length": len(str(m.content)),
                                }
                                for i, m in enumerate(
                                    accumulated_messages
                                )
                            ])

                # ==============================
                # TOOLS NODE → OBSERVE
                # ==============================
                elif stream_type == "updates" and "tools" in chunk:
                    phase_elapsed = (
                        time.time() - phase_start_time
                    )
                    node_transitions.append("tools")
                    phase_start_time = time.time()
                    
                    # Clear streamed preamble if a tool is called
                    streamed_text = ""
                    final_answer_container.empty()

                    for m in chunk["tools"]["messages"]:
                        accumulated_messages.append(m)

                    st.markdown("#### 👁️ OBSERVE")
                    st.caption(
                        f"📍 **Node:** `tools` | "
                        f"**Transition #{len(node_transitions)}** | "
                        f"⏱️ `{phase_elapsed:.2f}s`"
                    )
                    st.caption(
                        "Tool execution complete. Agent "
                        "observing results."
                    )

                    for tool_msg in chunk["tools"]["messages"]:
                        tn = tool_msg.name
                        tc = tool_msg.content

                        emoji = (
                            "📚" if tn == "search_knowledge_base"
                            else "🌤️" if tn == "get_weather"
                            else "🌐"
                        )
                        st.markdown(
                            f"{emoji} **Observation from** `{tn}`:"
                        )

                        if tn == "search_knowledge_base":
                            with st.expander(
                                "📚 KB Retrieved Chunks",
                                expanded=False,
                            ):
                                sections = str(tc).split(
                                    "\n\n---\n\n"
                                )
                                for idx, sec in enumerate(sections):
                                    st.markdown(
                                        f"**Chunk {idx + 1}:**"
                                    )
                                    st.text(sec.strip())
                                    if idx < len(sections) - 1:
                                        st.divider()

                        elif tn == "get_weather":
                            with st.expander(
                                "🌤️ Weather Data",
                                expanded=True,
                            ):
                                if "[ERROR]" in str(tc):
                                    st.error(tc)
                                else:
                                    for line in str(tc).split("\n"):
                                        line = line.strip()
                                        if not line:
                                            continue
                                        if line.startswith("==="):
                                            st.markdown(
                                                f"**{line.strip('= ')}**"
                                            )
                                        else:
                                            st.markdown(f"  {line}")

                        elif tn == "tavily_search_results_json":
                            with st.expander(
                                "🌐 Web Search Results",
                                expanded=False,
                            ):
                                try:
                                    res_list = json.loads(tc)
                                    if isinstance(res_list, list):
                                        for i, r in enumerate(res_list):
                                            st.markdown(
                                                f"**Result {i + 1}:** "
                                                f"[{r.get('url', '')}]"
                                                f"({r.get('url', '#')})"
                                            )
                                            st.caption(
                                                r.get("content", "")
                                            )
                                            if i < len(res_list) - 1:
                                                st.divider()
                                    else:
                                        st.text(tc)
                                except Exception:
                                    st.text(tc)
                        else:
                            with st.expander(
                                f"🔧 {tn} Output",
                                expanded=False,
                            ):
                                st.text(tc)

                        st.caption(
                            f"🔑 Tool Call ID: `{tool_msg.tool_call_id}`"
                        )

                    with st.expander(
                        f"🗂️ AgentState (After tools — Iter {iteration})",
                        expanded=False,
                    ):
                        st.markdown(
                            f"**Node:** `tools`\n\n"
                            f"**messages:** `{len(accumulated_messages)}`\n\n"
                            f"**tools_used:** `{tools_used}`\n\n"
                            f"**Path:** `{' → '.join(node_transitions)}`\n\n"
                            f"**Next:** back to `agent` node"
                        )
                        st.json([
                            {
                                "index": i,
                                "type": m.type,
                                "name": getattr(m, "name", None),
                                "has_tool_calls": bool(
                                    getattr(m, "tool_calls", None)
                                ),
                                "preview": str(m.content)[:100],
                            }
                            for i, m in enumerate(
                                accumulated_messages
                            )
                        ])

            # ---- Source label ----
            sources = []
            if "search_knowledge_base" in tools_used:
                sources.append("📚 Knowledge Base")
            if "get_weather" in tools_used:
                sources.append("🌤️ Weather API")
            if "tavily_search_results_json" in tools_used:
                sources.append("🌐 Web Search")

            label = (
                "Answered from " + " + ".join(sources)
                if sources
                else "💬 Direct Answer"
            )

            # ---- Save to MongoDB ----
            history.add_message(HumanMessage(content=prompt))
            history.add_message(AIMessage(content=answer))

            # ---- Extract & persist new user facts ----
            # (runs silently, never blocks the response)
            new_facts = extract_facts_from_turn(
                user_message=prompt,
                ai_response=answer,
                llm=llm,
            )
            if new_facts:
                update_user_facts(user_id, new_facts)

            # ---- Update chat metadata ----
            all_msgs = get_session_history(
                current_thread_id
            ).messages
            update_chat_after_message(
                thread_id=current_thread_id,
                first_message=prompt,
                message_count=len(all_msgs),
            )

            status.update(
                label=label,
                state="complete",
                expanded=False,
            )

        # ---- Final answer (already streamed) ----
        # we don't need to rewrite the answer here because it is already inside `final_answer_container`
        pass