# Budget-Aware Room Planner

This is a CSC478/578 (AI Tools and Frameworks) proof-of-concept by Milkias Alemu, Fall 2026.
Repository: <https://github.com/MilkiasmAlemu/budget-aware-room-planner>

The planner designs one rectangular room. A locally hosted pretrained transformer reads a room
questionnaire and plain-English requests. The model is Qwen2.5-7B-Instruct, a 4-bit GGUF model
served by llama.cpp. It replies with furniture operations as schema-constrained JSON, plus a
written design explanation.

Deterministic Python turns those proposals into exact, validated positions. A Three.js editor
renders the result in 3D and lets the user edit it by hand. The project has two generative
modalities: **written** (design explanations and answers) and **visual** (a model-guided,
interactive 3D layout). There is no separate image-generation model.

## Requirements

| Component | Tested version / note |
|---|---|
| Python | 3.12, with the packages in [`requirements.txt`](requirements.txt) (FastAPI, Pydantic, Uvicorn, Starlette, httpx) |
| Model server | llama.cpp `llama-server` (tested: LM Studio CUDA 12 runtime 2.86.0), OpenAI-compatible API |
| Model | Qwen2.5-7B-Instruct, Q4_K_M GGUF, 8192-token context. Not included; obtain it separately under its own license |
| GPU | Tested on an NVIDIA Tesla T4 (15 GB); the 7B model uses about 4.9 GB VRAM |
| Browser | Firefox (tested); any browser with WebGL and ES modules should work |

Model weights, virtual environments and databases are not part of this repository.

## Install

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

There are two ways to start the model server.

**1a. Tested Slurm configuration.** This uses the LM Studio runtime and model file in `~/.lmstudio`:

```bash
bash scripts/start-model-7b.sh          # exits at once if a server already answers on port 1234
```

**1b. Any other llama.cpp installation.** The app only needs this endpoint:

```bash
llama-server -m Qwen2.5-7B-Instruct-Q4_K_M.gguf --alias qwen2.5-7b-instruct \
             --host 127.0.0.1 --port 1234 -c 8192 -ngl 99 -np 1
```

**2. Start the web app** with a new, isolated SQLite database, then open the printed address:

```bash
PLANNER_PYTHON=.venv/bin/python bash scripts/start-app.sh 8000
```

`scripts/status.sh` lists your planner and model processes, model health and GPU memory. It never
stops anything. Stop a server with Ctrl+C, or with `kill <PID>` using a PID it printed.

Manual editing works without the model server. AI requests return a specific error until it is
running, and the saved design is left unchanged.

**Optional 32B model.** `run-model.sh` with no settings starts Qwen2.5-32B-Instruct on port 1235.
On the 15 GB T4 it was too slow to use: one request was still unfinished after 586 s. It was
therefore not used for the demonstration or the evaluation.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PLANNER_MODEL` | `qwen2.5-7b-instruct` | Model name sent to the server |
| `PLANNER_MODEL_URL` | `http://127.0.0.1:1234/v1` | OpenAI-compatible endpoint |
| `PLANNER_MODEL_TEMPERATURE` / `PLANNER_MODEL_SEED` | `0` / `478` | Reproducible decoding |
| `PLANNER_MODEL_MAX_TOKENS` / `PLANNER_MODEL_TIMEOUT` | `1400` / `900` s | Reply length and time limit |
| `PLANNER_DB` | `planner.sqlite3` next to `app.py` | SQLite file of saved design versions |
| `PLANNER_CUSTOM_CATALOG` | `static/custom_catalog.json` | Optional user-created furniture (not shipped) |
| `PLANNER_PYTHON` | the tested environment's interpreter | Python used by `scripts/start-app.sh` |
| `PLANNER_MODEL_FILE`, `PLANNER_MODEL_PORT`, `PLANNER_MODEL_CONTEXT`, `PLANNER_MODEL_GPU_LAYERS` | see scripts | Model-server launch settings |

## What it does

- **Questionnaire.** You set the room size, purpose, occupants, style and budget, with an optional
  strict budget. Each furniture category is marked *required* (with a count), *preferred*,
  *excluded* or unrestricted.
- **Generation.** The model chooses the furniture variants and the relationships between them:
  chair at desk, nightstand beside bed, sofa facing TV, coffee table in front of sofa, pieces
  against walls. Python then:
  - adds any required piece the model omitted, and drops excluded ones;
  - applies the strict budget;
  - separates collisions;
  - rejects impossible rooms before calling the model, giving the measured reason.
- **Manual editing never blocks.** You can add, drag, rotate, resize, duplicate and delete freely.
  Overlaps and budget overruns are shown as warnings and saved as a draft.
- **Plain-English requests**, for example:
  - "Could you put my chair in front of the desk?"
  - "Push the bed against the left wall."
  - "Swap the desk for something more compact."
  - "Add two more armchairs."
  - "Keep the bed but rearrange everything else."
  - "This feels cluttered, can you clean it up?"

  A targeted request changes only the pieces it names. A chair, nightstand or coffee table moves
  together with its desk, bed or sofa.
- **Questions and advice** never change the room. Examples: "Is this room too crowded?" and "Why is
  the desk there?" The answer comes with a Python-measured facts line.
- **Honest reporting.** Python-measured facts (counts, cost, positions, conflicts, relationships)
  are shown separately from the model's prose. Model sentences that the measurements contradict
  are removed. Every failure has a specific message.
- **Persistence.** Every accepted state is a versioned SQLite snapshot. Undo, redo and reload work,
  stale tabs are detected, and the layout can be exported as JSON.

## Architecture

| File | Role |
|---|---|
| `inference.py` | Prompt (direction, format, examples), JSON context of the room, schema-constrained call to llama.cpp, question detection, explicit-addition parsing, collision-only layout correction |
| `app.py` | FastAPI endpoints and the AI pipeline (`design`): requirement plan and feasibility check, request scope, operation normalization, relationship solving, conflict resolution, strict budget, validation, claim pruning, error messages |
| `relations.py` | Orientation conventions and deterministic geometry: relationship placement, wall snapping, open-centre arrangement, measured relationship checks |
| `planner.py` | Catalog loading, data models, footprints, layout issues, placement search, conflict resolution, SQLite versioning |
| `static/` | `index.html`, `editor.js` (Three.js editor), `style.css`, `catalog.json` (36 furniture variants), `vendor/` (Three.js 0.174) |
| `scripts/`, `run-model.sh` | Model-server and app start-up and a read-only status check |
| `test_planner.py` | 72 unit and integration tests; model replies are mocked |

A request moves through the pipeline in seven steps:

1. **Scope.** `request_scope` decides what the request may change: a question changes nothing, a
   targeted request changes named pieces only, and a whole-room request may change everything
   except pieces the user asked to keep.
2. **Model proposal.** The model returns `add / move / remove / replace` operations with
   relationships, plus a short explanation.
3. **Normalization.** Python reconciles requested quantities, swap semantics, the named wall and
   explicit turns, and drops operations outside the scope.
4. **Geometry.** Python computes exact coordinates from rotated footprints, moves dependent pieces
   with their anchor, and separates conflicts.
5. **Validation.** Questionnaire requirements and the strict budget are checked; the save is
   revision-checked.
6. **Reporting.** The model's explanation is shown with a Python-measured summary. Unsupported
   claims are removed, and anything not achieved is stated.

The design follows the course's five prompting principles. *Direction*, *format* and *examples*
are in the prompt. *Evaluate quality* is done by Python measurement. *Divide labour*: the model
chooses furniture and intent, Python computes coordinates and enforces constraints.

## Tests

```bash
PLANNER_DB=$(mktemp -d)/test.sqlite3 .venv/bin/python -m unittest test_planner      # 72 tests, no model needed
.venv/bin/python -m py_compile app.py planner.py inference.py relations.py test_planner.py
```

Evaluation scripts and recorded results (controlled evaluation, natural-language maintenance
evaluation, final exploratory audit, Firefox demonstration) are in the `Evaluation/` folder of the
submission package.

## Limitations

- One rectangular room; rotation in 90° steps; box-shaped furniture with approximate catalog prices.
- The 7B model can still misstate positions in its prose. The verified-facts panel is authoritative.
- Evaluations ran each case once (N = 1) on one model at temperature 0.
- Doors, windows other than the north window wall, and outlets are not modelled.

## Third-party software and attribution

- **Three.js** 0.174.0 (`static/vendor/`): MIT License, © 2010–2025 three.js authors. The licence
  text is in `static/vendor/THREE-LICENSE.txt` and must stay with the files.
- **Qwen2.5-7B-Instruct** (Alibaba Cloud Qwen team) and **llama.cpp** (ggml-org) are used at
  runtime but are not included. Obtain them from their publishers under their own licences.
- **Python packages** listed in `requirements.txt` are installed from PyPI under their own licences.
- AI coding assistants were used during development. The project report describes how they were
  used. All reported results come from the recorded tests and evaluation runs.

No open-source licence has been chosen for the original project code.
