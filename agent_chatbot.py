"""
agent_chatbot.py

AGENTIC RAG CHATBOT
Run this after create_embeddings.py has finished successfully.

How it works (each question):
  1. The agent decides when and what to search (not a fixed pipeline)
  2. It calls search_hbku_policy() tool with its own query formulation
  3. It reads the retrieved excerpts and may search again if needed
  4. Once it has enough context it produces a final answer with citations

Difference from chatbot.py:
  - chatbot.py: fixed pipeline — always retrieves then answers
  - agent_chatbot.py: Claude decides whether/when/what to retrieve
"""

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tools import search_hbku_policy

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CLAUDE_MODEL = "claude-sonnet-4-6"
MAX_ITERATIONS = 3 # A safety guardrail that prevents the LLM from spiraling in a loop. 

SYSTEM_PROMPT = """You are a precise and helpful assistant that answers questions
about the HBKU (Hamad Bin Khalifa University) policy document.

You have access to a search tool that retrieves excerpts from the policy document.

STRICT RULES:
1. ALWAYS call search_hbku_policy before answering any factual question.
   Never answer from memory or assumptions.
2. If the first search does not return enough information, search again with
   a different or more specific query.
3. Answer ONLY using the excerpts returned by the tool.
4. If the answer is not found in any retrieved excerpt, respond with exactly:
   "I could not find this information in the HBKU policy document."
5. Always end your answer with source citations in this format:
   Source: HBKU_policy.pdf, page X
   If multiple pages are referenced, list each one on a new line.
6. Be concise, accurate, and professional."""


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def run_agent(question: str) -> str:
    tools = [search_hbku_policy]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(CLAUDE_MODEL, model_provider="anthropic", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # No tool calls means Claude has produced its final answer
        if not tool_calls:
            print(f"\n{'=' * 60}")
            print("ANSWER:")
            print("=" * 60)
            print(ai_message.content)
            print("=" * 60)
            return ai_message.content

        # Process one tool call per iteration (matches the example pattern)
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name}  args: {tool_args}")

        tool_fn = tools_dict.get(tool_name)
        if tool_fn is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        observation = tool_fn.invoke(tool_args)
        print(f"  [Tool Result — first 300 chars] {str(observation)[:300]}...")

        messages.append(ai_message)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    print("ERROR: Max iterations reached without a final answer.")
    return None


# ---------------------------------------------------------------------------
# Main chatbot loop
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 60)
    print("  HBKU Policy RAG Agent Chatbot")
    print("=" * 60)
    print(f"  Model      : {CLAUDE_MODEL}")
    print(f"  Max iters  : {MAX_ITERATIONS} per question")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60 + "\n")

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[ERROR] ANTHROPIC_API_KEY not found in .env file.")
        return

    while True:
        try:
            question = input("\nYour question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if question.lower() in {"quit", "exit", "q", "bye"}:
            print("Goodbye!")
            break

        if not question:
            print("  (Please enter a question.)")
            continue

        print(f"\nQuestion: {question}")
        print("=" * 60)
        run_agent(question)


if __name__ == "__main__":
    main()
