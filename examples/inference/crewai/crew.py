# /// script
# requires-python = ">=3.11"
# dependencies = ["crewai>=1.15.0"]
# ///
"""A CrewAI crew that thinks on Moss Inference and answers from a Moss index.

Moss Inference is OpenAI-compatible, so CrewAI needs no adapter: point it at
Moss with `custom_openai=True` and name the index to search in a request header.
The crew answers a question from Acme's FAQ using Moss retrieval, then uses an
ordinary function tool for the part that needs your own system.
"""

import os
import sys

from crewai import Agent, Crew, LLM, Task
from crewai.tools import tool

# MOSS_INDEX, if you seeded your own index. The demo index comes from
# examples/inference/grounded-answer/seed.py.
INDEX = os.environ.get("MOSS_INDEX") or "moss-inference-demo-faq"


def moss_llm() -> LLM:
    """Moss Inference as a CrewAI LLM: a custom base URL and an index header."""
    project_id = os.environ.get("MOSS_PROJECT_ID")
    project_key = os.environ.get("MOSS_PROJECT_KEY")
    if not project_id or not project_key:
        sys.exit("Set MOSS_PROJECT_ID and MOSS_PROJECT_KEY")

    return LLM(
        model="openai/moss/fastlane-1",
        custom_openai=True,
        base_url="https://inference.moss.dev/v1",
        api_key=f"{project_id}:{project_key}",
        # The search Moss runs before the model answers.
        extra_headers={"X-Moss-Indexes": INDEX, "X-Moss-Cache": "off"},
        temperature=0,
    )


@tool("order_status")
def order_status(order_id: str) -> str:
    """Look up the shipping status of one order by its id, such as A-1042."""
    # A real crew would call your order service here.
    return f"Order {order_id}: packed, leaving the warehouse today."


support_agent = Agent(
    role="Customer support agent",
    goal="Answer questions about Acme's shipping, returns and orders, accurately.",
    backstory=(
        "You answer from Acme's own FAQ, which Moss searches for every message. "
        "You never guess a policy, and you use the order tool for a specific order."
    ),
    llm=moss_llm(),
    tools=[order_status],
    verbose=False,
    allow_delegation=False,
)

# The FAQ question runs first, in a clean turn: Moss searches the index on the
# user's message. See the README for what happens when a tool call comes first.
answer_from_faq = Task(
    description="A customer asks: 'How long does delivery to Canada take?' Answer in one sentence.",
    expected_output="One sentence with the delivery time from Acme's FAQ.",
    agent=support_agent,
)

look_up_order = Task(
    description="The same customer asks where order A-1042 is. Use the order_status tool and answer in one line.",
    expected_output="One line with the order status.",
    agent=support_agent,
)

if __name__ == "__main__":
    crew = Crew(agents=[support_agent], tasks=[answer_from_faq, look_up_order], verbose=False)
    result = crew.kickoff()
    for i, task_output in enumerate(result.tasks_output, start=1):
        print(f"{i}. {task_output.raw.strip()}")
