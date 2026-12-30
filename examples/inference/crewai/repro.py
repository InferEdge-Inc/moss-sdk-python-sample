# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""What Moss does with a tool loop, printed turn by turn.

Three requests on one conversation, against the demo index from
../grounded-answer/seed.py:

  1. the user asks a question that needs a function call;
  2. the client sends the function result back, with no new user message;
  3. the client sends the same, plus one new user question.

Each turn prints the x-moss-* response headers, so the search can be checked
against the request log in the Moss portal.

    export MOSS_PROJECT_ID=... MOSS_PROJECT_KEY=...
    uv run repro.py
"""
import json
import os
import sys
import urllib.request

URL = "https://inference.moss.dev/v1/chat/completions"
INDEX = os.environ.get("MOSS_INDEX") or "moss-inference-demo-faq"

TOOL = [{"type": "function", "function": {
    "name": "order_status",
    "description": "Look up the shipping status of one order by its id.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                   "required": ["order_id"]}}}]


def post(messages, label):
    key = f'{os.environ["MOSS_PROJECT_ID"]}:{os.environ["MOSS_PROJECT_KEY"]}'
    body = json.dumps({"model": "moss/fastlane-1", "messages": messages,
                       "temperature": 0, "tools": TOOL}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "X-Moss-Indexes": INDEX, "X-Moss-Cache": "off"})
    with urllib.request.urlopen(req, timeout=60) as r:
        reply, headers = json.load(r), {k.lower(): v for k, v in r.headers.items()}
    msg = reply["choices"][0]["message"]
    print(f"--- {label}")
    print("    headers:", {k: v for k, v in headers.items() if k.startswith("x-moss")})
    print("    content:", repr((msg.get("content") or "")[:180]))
    return msg


if __name__ == "__main__":
    if not os.environ.get("MOSS_PROJECT_ID") or not os.environ.get("MOSS_PROJECT_KEY"):
        sys.exit("Set MOSS_PROJECT_ID and MOSS_PROJECT_KEY")

    question = "Where is my order A-1042, and how long does delivery to Canada take?"
    first = post([{"role": "user", "content": question}], "turn 1: the user's question")
    calls = first.get("tool_calls") or []
    if not calls:
        sys.exit("no tool call, nothing to reproduce")

    conversation = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": first.get("content") or "", "tool_calls": calls},
    ]
    # One result per call, so the request stays valid if the model asks for
    # several. This question only ever asks about A-1042.
    conversation += [{"role": "tool", "tool_call_id": call["id"],
                      "content": "Order A-1042: packed, leaving the warehouse today."}
                     for call in calls]
    post(conversation, "turn 2: the function result, no new user message")
    post(conversation + [{"role": "user", "content": "How long does delivery to Canada take?"}],
         "turn 3: the same, plus one new user question")
