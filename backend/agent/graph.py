"""The two-tool financial agent, built as a LangGraph state graph.

  START -> agent -> (tool needed?) -> tools -> agent -> ... -> END

The model reads the question and either calls a tool or writes the answer.
Tool results go back to the model, which decides whether it needs another step.

Run from the project root:
    python -m backend.agent.graph "Calculate the current ratio: current assets 500, current liabilities 250"
    python -m backend.agent.graph "Is transaction 273745 suspicious?"
"""
from __future__ import annotations

import sys

from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from backend.agent.tools import TOOLS
from backend.config import settings
SYSTEM_PROMPT = """You are a financial analysis assistant.
- For ratio questions, call financial_calculator with the figures the user gave. Do not invent figures.
- For a specific transaction, call fraud_risk_check with its row number.
- For questions about what the annual report says, call annual_report_search with the question.
- If no tool fits the question, answer briefly and say that the answer does not come from the tools.
- When fraud_risk_check returns a result, repeat its risk score, level, and message exactly as returned. Do not add your own conclusion about whether the transaction is suspicious, and never say it is fraud.
- When annual_report_search returns a result, copy its answer, citations, and any figure check block exactly as returned. Do not add headers, extra figures, or your own summary.
- Report tool results as returned. Do not recalculate them yourself."""

# Counts graph steps, not questions. A single tool call uses about three steps
# (agent, tools, agent), so this allows a few tool calls before stopping.
MAX_STEPS = 10


def build_graph():
    model = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.llm_api_key,
        temperature=0,
        max_retries=1,  # limits repeat requests when a quota error occurs
    ).bind_tools(TOOLS)

    def call_model(state: MessagesState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [model.invoke(messages)]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


def _text(message: AIMessage) -> str:
    """Gemini may return the reply as plain text or as a list of parts."""
    if isinstance(message.content, str):
        return message.content.strip()
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in message.content
    ).strip()


def run_agent(question: str) -> dict:
    graph = build_graph()
    state = graph.invoke(
        {"messages": [("user", question)]},
        {"recursion_limit": MAX_STEPS},
    )
    tools_used = [
        call["name"]
        for message in state["messages"] if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    return {"answer": _text(state["messages"][-1]), "tools_used": tools_used}


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m backend.agent.graph "your question"')
        return
    result = run_agent(" ".join(sys.argv[1:]))
    print(f"Tools used: {result['tools_used'] or 'none'}\n")
    print(result["answer"])


if __name__ == "__main__":
    main()