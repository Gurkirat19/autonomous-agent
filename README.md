# Autonomous agent

You give it a goal in plain English and it works on it by itself: it makes a plan, picks a tool, looks at what came back, and keeps going until it thinks the job is done. No fixed steps and no canned answers; the model decides every move.

I wrote the loop, tools and UI myself without an agent framework (no LangChain, CrewAI, etc.). The only third-party UI code is five small components from [React Bits](https://github.com/DavidHDev/react-bits) (`Aurora`, `BlurText`, `StarBorder`, `SpotlightCard`, `ShinyText`), kept in `ui/src/components/reactbits/` with their license. The colored dots in the top right switch the background theme (ember, forest, indigo, rose); the choice is remembered in the browser.

## How it works

1. **Plan.** The model turns the goal into a short plan and success criteria.
2. **Loop.** Each turn the model replies with one JSON action (`thought`, `action`, `args`). I run the tool and feed the result back.
3. **Reflect.** Every few steps, or after repeated failures, a separate model call looks at progress and suggests a change of approach.
4. **Review.** When the model says it is finished, another call checks the answer against the goal and the files in the workspace. It can send the agent back to work (twice at most).
5. **Memory.** When the history gets long the model summarizes the old steps. A `remember` tool saves notes that survive between runs.

Safety limits: a step budget, detection of repeated actions, and an abort after five bad replies in a row.

Tools: `web_search`, `fetch_url`, `list_files`, `read_file`, `write_file`, `run_python`, `remember`.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Open `.env` and add at least one key: `GROQ_API_KEY` or `GEMINI_API_KEY` (both have free tiers). `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` work too; for Anthropic also run `pip install anthropic`.

Leave `LLM_PROVIDER` and `LLM_MODEL` blank unless you want to force one. Without them the agent asks the provider which models your key can use and picks one. `python main.py --list-models --provider groq` shows the list.

## Run

Web UI:

```bash
python server.py
```

then open http://localhost:8000. Pick a provider, type a goal, press Run. Click any step to see its full input and output.

Command line:

```bash
python main.py "Write a function that checks palindromes, add tests, run them"
python main.py --provider gemini --max-steps 40 "Compare three open-source vector databases and save report.md"
```

Everything the agent creates goes into `workspace/`. Each run also writes a full JSONL trace to `workspace/.agent/runs/`.

Some goals to try: write code and make its tests pass; research a topic and save a cited report; run it twice, asking it to remember something the first time and use it the second.

## Deploy

The repo has a `Dockerfile`, so any host that runs Docker works. On Render: New > Web Service > connect the repo > Runtime: Docker, then add the environment variables `GROQ_API_KEY` (or `GEMINI_API_KEY`) and `APP_PASSWORD`.

Set `APP_PASSWORD`. The agent can run Python and spend your API credits, so a public copy without a password is a bad idea. With it set, the site asks for the password (username can be anything).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a scripted fake model to check the loop, the tools, the server and the provider setup without any network. I have not automated tests against the real providers; I checked those by running goals by hand.

## Known limits

- `run_python` runs in a subprocess with a timeout and without your API keys in its environment, but it is not a real sandbox: code it runs can still read files on your machine, including `.env`. Run untrusted goals inside Docker (the image does not contain `.env`) or a VM.
- Free API tiers have rate limits. The agent waits and retries when a provider says how long (up to about 90 seconds); beyond that it stops and tells you.
- Web search scrapes DuckDuckGo, which sometimes blocks automated requests. When that happens the agent is told, and can fall back to `fetch_url`.
- Results depend on the model. Small models need more steps and sometimes need a nudge.
- One run at a time.

## Layout

```
main.py          command line
server.py        web server (FastAPI) with a live event stream
agent/core.py    the loop, planner, reflection, review, context compaction
agent/tools.py   the tools and the workspace sandbox
agent/memory.py  conversation memory and saved notes
agent/llm.py     provider wrapper (Groq, Gemini, OpenAI, Anthropic)
ui/              React frontend (built files are in ui/dist)
tests/
```

To change the UI you need Node 18+: `cd ui && npm install && npm run dev`, then `npm run build` when done.
