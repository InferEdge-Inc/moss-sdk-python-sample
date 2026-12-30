# CrewAI

A `Crew` whose agent answers from a Moss index, then uses a function tool.

```bash
export MOSS_PROJECT_ID=your_project_id
export MOSS_PROJECT_KEY=your_project_key
uv run crew.py
```

The demo index comes from [grounded-answer](../grounded-answer/): run `uv run seed.py` there once.
Set `MOSS_INDEX` to use your own index instead.

Expected output:

```
1. Standard delivery to Canada takes 5–7 business days.
2. Order A-1042 is packed and leaving the warehouse today.
```

## How it works

Moss Inference is OpenAI-compatible, so there is nothing to install or patch. `crew.py` builds one
`LLM` and every agent in the crew uses it:

```python
LLM(
    model="openai/moss/fastlane-1",
    custom_openai=True,                      # a custom OpenAI-compatible endpoint
    base_url="https://inference.moss.dev/v1",
    api_key=f"{project_id}:{project_key}",
    extra_headers={"X-Moss-Indexes": "moss-inference-demo-faq", "X-Moss-Cache": "off"},
)
```

`custom_openai=True` is what makes CrewAI send the request to `base_url` instead of OpenAI.
`X-Moss-Indexes` is the search Moss runs before the model answers; leave it out and Moss searches the
project's default indexes instead, when the project has them and retrieval is on in Configure ->
Context. Name the index in the header and the request does not depend on portal settings. `X-Moss-Cache: off` keeps a repeated question a real model call,
which is what you want while testing. The tool is an ordinary CrewAI `@tool`: the crew loop, the tool
call and the follow-up turn are all CrewAI's.

## Two things to know when you build on this

Both are measured on this recipe, not inferred. `repro.py` prints the `x-moss-retrieve-ms` and
`x-moss-request-id` of each turn, so you can check them in the Moss portal's request log.

**Ask one question per turn.** Moss searches with the user's message and returns the closest
documents, so a compound question grounds on one of its parts. "How long does delivery to Canada
take, and what is the return window?" answered the Canada half and said it did not know the return
window; asking "What is the return window?" on its own answered from the FAQ in 8 ms of search.

**Put a grounded question before a tool call in the same conversation.** After the model calls a
function and you send the tool result back, Moss does not search again on that turn: the response
reports `x-moss-retrieve-ms: 0.0`, and the documents from the first turn are not in the follow-up
context, so the model says it does not have the fact it had a moment earlier. `crew.py` orders its
tasks so the FAQ answer happens in a clean turn. `repro.py` in this folder shows the round trip.

## Files

- `crew.py` - the crew: one agent, two tasks, one tool.
- `repro.py` - the tool round trip above, printed with request ids.
