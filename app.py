import os
import json
import time
import requests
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
from langgraph.prebuilt import create_react_agent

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
# PDF LIST (used in system prompt)
# ==================================================

loaded_pdfs = []
if os.path.exists("data"):
    loaded_pdfs = [
        f for f in os.listdir("data")
        if f.endswith(".pdf")
    ]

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

    if loaded_pdfs:
        for pdf in loaded_pdfs:
            st.write(f"📄 {pdf}")
    else:
        st.write("No PDFs loaded yet.")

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

_tavily_tool = TavilySearchResults(
    max_results=3,
)


@tool
def tavily_search_results_json(
    query: str,
) -> str:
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
        error_type = type(e).__name__
        return (
            f"[ERROR] Web search failed. "
            f"Error type: {error_type}. "
            f"Details: {str(e)[:300]}. "
            f"You may inform the user that "
            f"web search is temporarily "
            f"unavailable."
        )


@tool
def search_knowledge_base(
    query: str,
) -> str:
    """Search the uploaded PDF documents
    knowledge base. Use this tool for any
    question about the content of uploaded
    documents, papers, or PDFs
    or any topic covered in the files."""

    try:
        docs = retriever.invoke(query)

        if not docs:
            return (
                "No relevant documents found "
                f"in the knowledge base for "
                f"query: '{query}'."
            )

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

    except Exception as e:
        error_type = type(e).__name__
        return (
            f"[ERROR] Knowledge base search "
            f"failed. Error type: {error_type}. "
            f"Details: {str(e)[:300]}. "
            f"You may try web search instead "
            f"or inform the user."
        )


@tool
def get_weather(
    location: str,
) -> str:
    """Get current weather and forecast for a
    specific city or location. Use this tool
    whenever the user asks about weather,
    temperature, humidity, wind, rain, or
    climate conditions for any location."""

    try:
        url = (
            f"https://wtt.in/"
            f"{location}?format=j1"
        )
        response = requests.get(
            url, timeout=10
        )
        response.raise_for_status()

        data = response.json()

        current = data.get(
            "current_condition", [{}]
        )[0]

        # Current conditions
        temp_c = current.get(
            "temp_C", "N/A"
        )
        temp_f = current.get(
            "temp_F", "N/A"
        )
        humidity = current.get(
            "humidity", "N/A"
        )
        wind_speed = current.get(
            "windspeedKmph", "N/A"
        )
        wind_dir = current.get(
            "winddir16Point", "N/A"
        )
        feels_like = current.get(
            "FeelsLikeC", "N/A"
        )
        visibility = current.get(
            "visibility", "N/A"
        )
        pressure = current.get(
            "pressure", "N/A"
        )
        uv_index = current.get(
            "uvIndex", "N/A"
        )

        # Weather description
        desc_list = current.get(
            "weatherDesc", [{}]
        )
        description = (
            desc_list[0].get("value", "N/A")
            if desc_list else "N/A"
        )

        # Location info
        area = data.get(
            "nearest_area", [{}]
        )[0]
        area_name = (
            area.get("areaName", [{}])[0]
            .get("value", location)
        )
        country = (
            area.get("country", [{}])[0]
            .get("value", "")
        )
        region = (
            area.get("region", [{}])[0]
            .get("value", "")
        )

        result = (
            f"=== Weather for {area_name}, "
            f"{region}, {country} ===\n"
            f"Condition: {description}\n"
            f"Temperature: {temp_c}°C "
            f"({temp_f}°F)\n"
            f"Feels Like: {feels_like}°C\n"
            f"Humidity: {humidity}%\n"
            f"Wind: {wind_speed} km/h "
            f"({wind_dir})\n"
            f"Visibility: {visibility} km\n"
            f"Pressure: {pressure} mb\n"
            f"UV Index: {uv_index}\n"
        )

        # 3-day forecast
        forecast = data.get("weather", [])
        if forecast:
            result += "\n=== 3-Day Forecast ===\n"
            for day in forecast[:3]:
                date = day.get(
                    "date", "N/A"
                )
                max_t = day.get(
                    "maxtempC", "N/A"
                )
                min_t = day.get(
                    "mintempC", "N/A"
                )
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
            f"[ERROR] Weather request timed "
            f"out for '{location}'. "
            f"Try using tavily_search_results_json "
            f"to search for the weather instead."
        )
    except requests.exceptions.HTTPError as e:
        return (
            f"[ERROR] Weather API returned an "
            f"error for '{location}': {str(e)[:200]}. "
            f"The location may not exist. "
            f"Try using tavily_search_results_json "
            f"as a fallback."
        )
    except Exception as e:
        error_type = type(e).__name__
        return (
            f"[ERROR] Weather lookup failed "
            f"for '{location}'. "
            f"Error type: {error_type}. "
            f"Details: {str(e)[:200]}. "
            f"Try using tavily_search_results_json "
            f"to search for weather instead."
        )


# Initialize ReAct agent
all_tools = [
    search_knowledge_base,
    tavily_search_results_json,
    get_weather,
]

agent_executor = create_react_agent(
    model=llm,
    tools=all_tools,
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

            # Build PDF context string for system prompt
            if loaded_pdfs:
                pdf_list_str = "\n".join(
                    f"  - {p}" for p in loaded_pdfs
                )
                kb_description = (
                    f"The knowledge base contains the "
                    f"following uploaded PDF document(s):\n"
                    f"{pdf_list_str}\n\n"
                    f"ALWAYS call search_knowledge_base "
                    f"for ANY question related to these "
                    f"documents or their topics."
                )
            else:
                kb_description = (
                    "No PDFs are currently loaded. "
                    "You CANNOT use search_knowledge_base."
                )

            messages = [
                SystemMessage(
                    content=(
                        "You are a helpful assistant with "
                        "access to three tools. You MUST "
                        "follow these rules STRICTLY:\n\n"

                        "=== TOOLS ===\n"
                        "1. **search_knowledge_base** — "
                        "Searches the uploaded PDF documents "
                        "in the knowledge base.\n"
                        "2. **tavily_search_results_json** — "
                        "Searches the internet for ANY "
                        "external information including "
                        "general knowledge, historical facts, "
                        "definitions, explanations, AND "
                        "real-time or current data (news, "
                        "stock prices, live events).\n"
                        "3. **get_weather** — Gets current "
                        "weather conditions and 3-day forecast "
                        "for a specific city or location. "
                        "Returns temperature, humidity, wind, "
                        "visibility, UV index, and forecast.\n\n"

                        "=== KNOWLEDGE BASE CONTENTS ===\n"
                        f"{kb_description}\n\n"

                        "=== MANDATORY RULES (follow exactly) ===\n"
                        "RULE 1: NEVER answer any factual or "
                        "topic-related question from your own "
                        "training knowledge. You MUST call a "
                        "tool first and base your response "
                        "ONLY on what the tools return.\n"
                        "RULE 2: If the question is about "
                        "any topic covered in the PDF documents "
                        "(e.g. their subject, methodology, "
                        "concepts, findings, authors, etc.), "
                        "you MUST call search_knowledge_base "
                        "FIRST. Do NOT answer from memory.\n"
                        "RULE 3: If the question needs "
                        "real-time data, general knowledge, "
                        "historical facts, or ANY information "
                        "NOT specific to the uploaded PDFs, "
                        "call tavily_search_results_json.\n"
                        "RULE 4: If the question spans MULTIPLE "
                        "topics — some in the KB, some needing "
                        "external data — call BOTH tools, one "
                        "for each part.\n"
                        "RULE 5: Only skip tools entirely for "
                        "pure greetings or simple chitchat "
                        "(e.g. 'hello', 'thank you').\n"
                        "RULE 6: Do NOT fall back to your own "
                        "training knowledge. Base your answer "
                        "ONLY on tool results.\n"
                        "RULE 7 (FALLBACK): If you called "
                        "search_knowledge_base and the results "
                        "are empty, irrelevant, or do not "
                        "answer the question, you MUST then "
                        "call tavily_search_results_json as a "
                        "fallback BEFORE generating your final "
                        "answer. Never stop after an empty KB "
                        "result without trying web search.\n"
                        "RULE 8 (WEATHER): If the user asks "
                        "about weather, temperature, climate, "
                        "rain, humidity, wind, or forecast for "
                        "ANY location, you MUST call get_weather "
                        "FIRST with the location name. If "
                        "get_weather returns an [ERROR], then "
                        "fall back to tavily_search_results_json "
                        "to search for the weather."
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

            # ----- ReAct Loop Visualizer -----
            tools_used = set()
            answer = ""
            iteration = 0  # tracks the ReAct loop cycle number

            # --- Internal State Tracking ---
            node_transitions = []  # e.g. ["agent", "tools", "agent"]
            accumulated_messages = list(messages)  # start with input messages
            state_snapshots = []  # full state after each node
            phase_timings = []  # (phase_name, duration_seconds)
            loop_start_time = time.time()
            phase_start_time = time.time()

            st.divider()
            st.markdown("### 🔁 ReAct Agent Execution Loop")

            # Show initial state
            with st.expander(
                "📋 Initial Graph State (Input Messages)",
                expanded=False,
            ):
                st.markdown(
                    f"**Messages in state:** "
                    f"`{len(accumulated_messages)}`"
                )
                init_state_data = []
                for m in accumulated_messages:
                    init_state_data.append({
                        "role": m.type,
                        "content": (
                            m.content[:200] + "..."
                            if len(m.content) > 200
                            else m.content
                        ),
                    })
                st.json(init_state_data)

            for chunk in agent_executor.stream({"messages": messages}):

                # ==============================
                # AGENT CHUNK → THINK phase
                # ==============================
                if "agent" in chunk:
                    # Track node transition & timing
                    phase_elapsed = time.time() - phase_start_time
                    node_transitions.append("agent")
                    phase_start_time = time.time()

                    # Accumulate messages into state
                    for m in chunk["agent"]["messages"]:
                        accumulated_messages.append(m)

                    agent_msg = chunk["agent"]["messages"][-1]

                    if agent_msg.tool_calls:
                        # A new iteration starts when agent decides to call tool(s)
                        iteration += 1
                        st.markdown(
                            f"---\n"
                            f"### 🔄 Iteration {iteration}"
                        )

                        # --- Node Transition ---
                        st.caption(
                            f"📍 **Node:** `agent` | "
                            f"**Transition #{len(node_transitions)}** | "
                            f"**Graph Flow:** "
                            f"`{' → '.join(node_transitions)}`"
                        )

                        # --- THINK ---
                        st.markdown("#### 🧠 THINK")
                        st.caption(
                            "The agent is reasoning about the query "
                            "and deciding what to do next."
                        )

                        # Token usage
                        token_info = ""
                        if hasattr(agent_msg, "usage_metadata") and agent_msg.usage_metadata:
                            u = agent_msg.usage_metadata
                            token_info = (
                                f"📊 **Tokens** — "
                                f"Input: `{u.get('input_tokens', 0)}` | "
                                f"Output: `{u.get('output_tokens', 0)}` | "
                                f"Total: `{u.get('total_tokens', 0)}`"
                            )
                        elif agent_msg.response_metadata.get("token_usage"):
                            u = agent_msg.response_metadata["token_usage"]
                            token_info = (
                                f"📊 **Tokens** — "
                                f"Input: `{u.get('prompt_tokens', 0)}` | "
                                f"Output: `{u.get('completion_tokens', 0)}` | "
                                f"Total: `{u.get('total_tokens', 0)}`"
                            )

                        model_name = agent_msg.response_metadata.get(
                            "model_name", "Azure OpenAI"
                        )
                        st.caption(
                            f"🤖 **Model:** `{model_name}` | {token_info}"
                        )

                        # Agent's thought content (some models emit this)
                        if agent_msg.content:
                            st.info(
                                f"💭 **Agent Reasoning:**\n\n"
                                f"{agent_msg.content}"
                            )
                        else:
                            st.info(
                                "💭 **Agent Reasoning:** "
                                "*(Agent is making a decision based on "
                                "the conversation context and rules.)*"
                            )

                        # --- ACT ---
                        st.markdown("#### ⚡ ACT")
                        st.caption(
                            f"The agent is calling "
                            f"{len(agent_msg.tool_calls)} tool(s) to "
                            f"gather information."
                        )

                        for tc in agent_msg.tool_calls:
                            tool_name = tc["name"]
                            tool_args = tc["args"]
                            tools_used.add(tool_name)

                            tool_emoji = (
                                "📚" if tool_name == "search_knowledge_base"
                                else "🌤️" if tool_name == "get_weather"
                                else "🌐"
                            )
                            tool_label = (
                                "Knowledge Base Search"
                                if tool_name == "search_knowledge_base"
                                else "Weather API (wttr.in)"
                                if tool_name == "get_weather"
                                else "Web Search (Tavily)"
                            )
                            query_str = tool_args.get(
                                "query",
                                tool_args.get(
                                    "location", str(tool_args)
                                )
                            )

                            st.markdown(
                                f"{tool_emoji} **Tool:** `{tool_name}` ({tool_label})"
                            )
                            st.markdown(
                                f"📥 **Input Query:** `{query_str}`"
                            )
                            st.markdown(
                                f"🔑 **Tool Call ID:** `{tc['id']}`"
                            )

                        # Raw full message payload
                        with st.expander(
                            f"⚙️ Raw Agent Message Payload (Iter {iteration})",
                            expanded=False,
                        ):
                            st.json([
                                {
                                    "role": m.type,
                                    "content": m.content,
                                    "tool_calls": getattr(m, "tool_calls", None),
                                }
                                for m in chunk["agent"]["messages"]
                            ])

                        # --- Internal State Snapshot ---
                        state_snapshot = {
                            "node": "agent",
                            "iteration": iteration,
                            "total_messages_in_state": len(accumulated_messages),
                            "transition_path": list(node_transitions),
                        }
                        state_snapshots.append(state_snapshot)

                        with st.expander(
                            f"🗂️ Internal Graph State (After Agent Node — Iter {iteration})",
                            expanded=False,
                        ):
                            st.markdown(
                                f"**Current Node:** `agent`\n\n"
                                f"**Messages Accumulated:** "
                                f"`{len(accumulated_messages)}`\n\n"
                                f"**Node Transitions So Far:** "
                                f"`{' → '.join(node_transitions)}`\n\n"
                                f"**Decision:** Call "
                                f"`{len(agent_msg.tool_calls)}` tool(s) → "
                                f"transition to `tools` node"
                            )
                            # Show message types in state
                            state_msgs = []
                            for idx_m, m in enumerate(accumulated_messages):
                                state_msgs.append({
                                    "index": idx_m,
                                    "type": m.type,
                                    "has_tool_calls": bool(getattr(m, "tool_calls", None)),
                                    "content_preview": (
                                        m.content[:100] + "..."
                                        if len(str(m.content)) > 100
                                        else m.content
                                    ),
                                })
                            st.json(state_msgs)

                    else:
                        # No tool calls → this is the final answer step
                        phase_timings.append(
                            ("agent (final)", phase_elapsed)
                        )
                        st.markdown("---")
                        st.markdown("### ✅ Final Answer Generation")
                        st.caption(
                            f"📍 **Node:** `agent` (terminal) | "
                            f"**Transition #{len(node_transitions)}** | "
                            f"**Graph Flow:** "
                            f"`{' → '.join(node_transitions)}`"
                        )
                        st.caption(
                            "The agent has gathered all observations and "
                            "is now synthesizing the final response."
                        )

                        # Token usage for final step
                        token_info = ""
                        if hasattr(agent_msg, "usage_metadata") and agent_msg.usage_metadata:
                            u = agent_msg.usage_metadata
                            token_info = (
                                f"Input: `{u.get('input_tokens', 0)}` | "
                                f"Output: `{u.get('output_tokens', 0)}` | "
                                f"Total: `{u.get('total_tokens', 0)}`"
                            )
                        elif agent_msg.response_metadata.get("token_usage"):
                            u = agent_msg.response_metadata["token_usage"]
                            token_info = (
                                f"Input: `{u.get('prompt_tokens', 0)}` | "
                                f"Output: `{u.get('completion_tokens', 0)}` | "
                                f"Total: `{u.get('total_tokens', 0)}`"
                            )

                        model_name = agent_msg.response_metadata.get(
                            "model_name", "Azure OpenAI"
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
                                    "tool_calls": getattr(m, "tool_calls", None),
                                }
                                for m in chunk["agent"]["messages"]
                            ])

                        # --- Final Internal State ---
                        with st.expander(
                            "🗂️ Final Internal Graph State",
                            expanded=False,
                        ):
                            total_time = time.time() - loop_start_time
                            st.markdown(
                                f"**Final Node:** `agent` (terminal — no tool calls)\n\n"
                                f"**Total Messages in State:** "
                                f"`{len(accumulated_messages)}`\n\n"
                                f"**Complete Node Transition Path:**\n\n"
                                f"`{' → '.join(node_transitions)}` → **END**\n\n"
                                f"**Total Iterations:** `{iteration}`\n\n"
                                f"**Total Execution Time:** "
                                f"`{total_time:.2f}s`"
                            )
                            # Final state message summary
                            final_state = []
                            for idx_m, m in enumerate(accumulated_messages):
                                final_state.append({
                                    "index": idx_m,
                                    "type": m.type,
                                    "name": getattr(m, "name", None),
                                    "has_tool_calls": bool(
                                        getattr(m, "tool_calls", None)
                                    ),
                                    "content_length": len(str(m.content)),
                                })
                            st.json(final_state)

                # ==============================
                # TOOLS CHUNK → OBSERVE phase
                # ==============================
                elif "tools" in chunk:
                    # Track node transition & timing
                    phase_elapsed = time.time() - phase_start_time
                    phase_timings.append(
                        (f"tools (iter {iteration})", phase_elapsed)
                    )
                    node_transitions.append("tools")
                    phase_start_time = time.time()

                    # Accumulate messages into state
                    for m in chunk["tools"]["messages"]:
                        accumulated_messages.append(m)

                    st.markdown("#### 👁️ OBSERVE")
                    st.caption(
                        f"📍 **Node:** `tools` | "
                        f"**Transition #{len(node_transitions)}** | "
                        f"⏱️ Tool execution took `{phase_elapsed:.2f}s`"
                    )
                    st.caption(
                        "Tool execution complete. The agent is now "
                        "observing the results before deciding next step."
                    )

                    for tool_msg in chunk["tools"]["messages"]:
                        tool_name = tool_msg.name
                        tool_content = tool_msg.content

                        tool_emoji = (
                            "📚" if tool_name == "search_knowledge_base"
                            else "🌤️" if tool_name == "get_weather"
                            else "🌐"
                        )

                        st.markdown(
                            f"{tool_emoji} **Observation from** `{tool_name}`:"
                        )

                        if tool_name == "search_knowledge_base":
                            with st.expander(
                                "📚 KB Retrieved Chunks",
                                expanded=False,
                            ):
                                # Show each chunk cleanly
                                chunks_raw = str(tool_content)
                                sections = chunks_raw.split("\n\n---\n\n")
                                for idx, section in enumerate(sections):
                                    st.markdown(
                                        f"**Chunk {idx + 1}:**"
                                    )
                                    st.text(section.strip())
                                    if idx < len(sections) - 1:
                                        st.divider()

                        elif tool_name == "get_weather":
                            with st.expander(
                                "🌤️ Weather Data",
                                expanded=True,
                            ):
                                if "[ERROR]" in str(tool_content):
                                    st.error(tool_content)
                                else:
                                    # Parse the formatted weather string
                                    lines = str(tool_content).split("\n")
                                    for line in lines:
                                        line = line.strip()
                                        if not line:
                                            continue
                                        if line.startswith("==="):
                                            st.markdown(
                                                f"**{line.strip('= ')}**"
                                            )
                                        else:
                                            st.markdown(f"  {line}")

                        elif tool_name == "tavily_search_results_json":
                            with st.expander(
                                "🌐 Web Search Results",
                                expanded=False,
                            ):
                                try:
                                    res_list = json.loads(tool_content)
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
                                        st.text(tool_content)
                                except Exception:
                                    st.text(tool_content)

                        else:
                            # Generic tool output
                            with st.expander(
                                f"🔧 {tool_name} Output",
                                expanded=False,
                            ):
                                st.text(tool_content)

                        # Tool call ID for traceability
                        st.caption(
                            f"🔑 Responding to Tool Call ID: "
                            f"`{tool_msg.tool_call_id}`"
                        )

                    # --- Internal State After Tools ---
                    state_snapshot = {
                        "node": "tools",
                        "iteration": iteration,
                        "total_messages_in_state": len(accumulated_messages),
                        "transition_path": list(node_transitions),
                    }
                    state_snapshots.append(state_snapshot)

                    with st.expander(
                        f"🗂️ Internal Graph State (After Tools Node — Iter {iteration})",
                        expanded=False,
                    ):
                        st.markdown(
                            f"**Current Node:** `tools`\n\n"
                            f"**Messages Accumulated:** "
                            f"`{len(accumulated_messages)}`\n\n"
                            f"**Node Transitions So Far:** "
                            f"`{' → '.join(node_transitions)}`\n\n"
                            f"**Next Step:** Transition back to "
                            f"`agent` node for reasoning"
                        )
                        state_msgs = []
                        for idx_m, m in enumerate(accumulated_messages):
                            state_msgs.append({
                                "index": idx_m,
                                "type": m.type,
                                "name": getattr(m, "name", None),
                                "has_tool_calls": bool(
                                    getattr(m, "tool_calls", None)
                                ),
                                "content_preview": (
                                    str(m.content)[:100] + "..."
                                    if len(str(m.content)) > 100
                                    else m.content
                                ),
                            })
                        st.json(state_msgs)

            # Build source label
            has_kb = "search_knowledge_base" in tools_used
            has_web = "tavily_search_results_json" in tools_used
            has_weather = "get_weather" in tools_used

            sources = []
            if has_kb:
                sources.append("📚 Knowledge Base")
            if has_weather:
                sources.append("🌤️ Weather API")
            if has_web:
                sources.append("🌐 Web Search")

            if sources:
                label = (
                    "Answered from "
                    + " + ".join(sources)
                )
            else:
                label = "💬 Direct Answer"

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

        # ----- Final answer -----
        st.markdown(answer)