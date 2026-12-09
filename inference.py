"""Prompt and OpenAI-compatible chat call for the local pretrained model."""
import json
from collections import Counter
import os
import re
import time
from urllib.request import Request, urlopen

from typing import Literal

from pydantic import Field

from relations import relationship_lines, wall_gaps
from planner import (
    CATALOG,
    Data,
    Item,
    Position,
    facts,
    item_spec,
    resolve_catalog_entry,
    footprint_gap,
    layout_issues,
    placement_candidates,
    violations,
)

TRACE = None  # evaluation hook: a list that collects prompts, raw replies and timings
TEMPERATURE = float(os.environ.get("PLANNER_MODEL_TEMPERATURE", "0"))
SEED = int(os.environ.get("PLANNER_MODEL_SEED", "478"))
Relation = Literal["none", "seat_at", "beside_bed", "next_to", "against_wall", "sofa_faces", "in_front_of"]
WallName = Literal["none", "north", "south", "west", "east"]
RELATION_FIELDS = {"relation", "target_id", "wall"}
ADVICE_ONLY = re.compile(r"^\s*(?:(?:any|give me)\b.*\b(?:suggestions?|advice|ideas?)\b|"
                         r"(?:could|would) you\b.*\b(?:recommend|suggest)\b)", re.I)
QUESTION_START = re.compile(r"^\s*(?:what|which|why|how|where|who|is|are|was|were|does|do|did|has|have|"
                            r"should|shall|am i|tell me)\b", re.I)
POLITE_START = re.compile(r"^\s*(?:(?:can|could|would|will) (?:you|i|we)|please|why (?:don't|not)|"
                          r"how about|what about|is it possible to|would it be possible to)\b", re.I)
ACTION_VERB = re.compile(r"\b(?:move|put|place|add|remove|delete|replace|swap|rotate|turn|make|push|shove|pull|"
                         r"bring|shift|slide|resize|organi[sz]e|arrange|rearrange|change|get|give|set|switch|flip|"
                         r"enlarge|shrink|upgrade|clean|declutter|fix|take|drop|include|align|group|reposition|"
                         r"relocate)\b", re.I)


def advice_only_request(instruction):
    """True for questions and requests for advice, which must never change the room.  A question
    ("Is this room too crowded?", "Why is the desk there?") is answered from the measured context;
    a polite command ("Could you move the desk...?", "Why don't you add a lamp?") is still a change.
    This is a permission rule, so it is deterministic rather than left to the model."""
    text = instruction.strip()
    if ADVICE_ONLY.search(text):
        return True
    if POLITE_START.search(text):
        return not ACTION_VERB.search(text)
    return bool(QUESTION_START.search(text))


class Addition(Position):
    kind: str
    relation: Relation = "none"
    target_id: int = 0
    wall: WallName = "none"


class Move(Position):
    id: int
    relation: Relation = "none"
    target_id: int = 0
    wall: WallName = "none"


class Replacement(Data):
    id: int
    kind: str


class Proposal(Data):
    """What the model may return: additions, moves, removals, in-place replacements (each with an
    optional relationship) and a short recommendation.  Python decides the final coordinates."""
    add: list[Addition] = Field(max_length=16)
    move: list[Move] = Field(max_length=16)
    remove: list[int] = Field(max_length=16)
    replace: list[Replacement] = Field(default_factory=list, max_length=8)
    recommendation: str = Field(min_length=1, max_length=1200)


# Prompt design follows the course's five principles: (1) Direction: goal, context and reasons;
# (2) Format: JSON schema + length of the explanation; (3) Examples: four short, varied ones;
# (4) Evaluate quality: Python measures the result and reports it; (5) Divide labour: the model
# chooses furniture/relationships, Python computes exact coordinates (relations.py).
DIRECTION = """You are the planning brain of an interior-design tool for one rectangular room.
A good room is FUNCTIONAL: related pieces are grouped (chair at its desk, nightstand beside the
bed, coffee table in front of the sofa facing the TV), large pieces sit against walls, and the
centre stays open for walking. Avoiding overlaps alone is not enough. You choose furniture and
relationships; Python computes exact coordinates, so approximate x/z are fine when you give a relation.

CONVENTIONS. x runs east 0..room.width, z runs south 0..room.depth; the window wall is north (z=0).
yaw 0 = the piece FACES north; 90 faces west, 180 faces south, 270 faces east. A piece's BACK goes to
its wall: back to north = yaw 180, south = 0, west = 270, east = 90. A bed's HEAD goes to the wall:
north 0, south 180, west 90, east 270. At yaw 90/270 width and depth swap. Prefer catalog ids.
The user sees the room from above with the window wall at the top: "left wall" = west, "right wall" =
east, "top"/"window" wall = north, "bottom" wall = south.

OPERATIONS. Do exactly what the user asked and nothing else:
- add: a new piece. New pieces get ids next_new_id, next_new_id+1, ... in add order.
- remove: only when the user asks to remove/delete something.
- replace: swap an existing id for another catalog variant ("bigger desk" = replace the desk id with
  desk-large). Never add a second desk for a "bigger desk" request.
- move: reposition or rotate an existing id.
- organize/arrange/tidy: move pieces so they work together and sit against walls; keep every piece
  (add and remove stay empty unless asked).
- preserve: pieces the user says to keep, locked pieces, and pieces not mentioned, must not appear in
  move/remove/replace. A locked item is immutable.

RELATIONSHIPS (fields relation, target_id, wall on an add or move; Python then computes exact x, z, yaw):
- seat_at: chair at a desk or dining-table target (in front of it, facing it).
- beside_bed: nightstand at a bed target.   - next_to: lamp or small piece right beside the target.
- sofa_faces: sofa facing a tv stand target.   - in_front_of: coffee table in front of a sofa target.
- against_wall with wall north/south/east/west: back (bed: head) on that wall.   - none: use your x, z, yaw.

FORMAT. Return JSON only. recommendation = 3 to 5 sentences explaining your design reasoning (why these
variants, which groups you formed, trade-offs). Do not quote coordinates and do not claim any change
that is not in add/move/remove/replace.

RULES. context.requirements lists required_counts (MUST all be present: existing_counts + your adds),
preferred_counts (include when they fit) and excluded categories (never add). Required pieces come first.
The budget is flexible unless strict_budget is true. Choose variants that fit the room (smaller in small
rooms) and the purpose, occupants and style. Keep about 0.7 m of walking space and an open centre."""

EXAMPLES = """EXAMPLES (ids illustrative)
Request "Move the chair directly in front of the desk and make it face the desk." (desk id 1, chair id 2):
{"add":[],"move":[{"id":2,"x":2.5,"z":1.0,"yaw":0,"relation":"seat_at","target_id":1,"wall":"none"}],"remove":[],"replace":[],"recommendation":"The chair now serves the desk as a usable workspace. Nothing else was touched so the rest of the room stays as you arranged it."}
Request "Make the desk bigger." (desk id 4):
{"add":[],"move":[],"remove":[],"replace":[{"id":4,"kind":"desk-large"}],"recommendation":"A larger desk swaps in for the current one, giving more work surface. The chair and other pieces stay as they were."}
Request "Move only the bed to the east wall." (bed id 3):
{"add":[],"move":[{"id":3,"x":5.0,"z":2.0,"yaw":270,"relation":"against_wall","target_id":0,"wall":"east"}],"remove":[],"replace":[],"recommendation":"The bed's head goes against the east wall. Only the bed moves."}
Fresh room (next_new_id 1): bedroom with bed, nightstand, desk, chair:
{"add":[{"kind":"bed-full","x":2.5,"z":1.1,"yaw":0,"relation":"against_wall","target_id":0,"wall":"north"},{"kind":"nightstand","x":1.2,"z":0.3,"yaw":0,"relation":"beside_bed","target_id":1,"wall":"none"},{"kind":"desk-standard","x":4.2,"z":3.7,"yaw":180,"relation":"against_wall","target_id":0,"wall":"south"},{"kind":"chair-office","x":4.2,"z":3.0,"yaw":0,"relation":"seat_at","target_id":3,"wall":"none"}],"move":[],"remove":[],"replace":[],"recommendation":"A full bed fits comfortably and the nightstand sits beside it. The desk and chair form one work zone against a wall, leaving the middle of the room open."}"""


def ask_model(state, instruction, feedback="", include_example=True, attempts=None):
    """One chat-completions call to the local llama.cpp server with the Proposal JSON schema as the
    response format (constrained decoding).  The user message is a JSON context: request, room,
    current pieces (ids, positions, nearest wall, user_edited), relationships, conflicts, totals,
    questionnaire requirements and the compact catalog.  Returns (Proposal, model name)."""
    model = os.environ.get("PLANNER_MODEL", "qwen2.5-7b-instruct")
    base_url = os.environ.get("PLANNER_MODEL_URL", "http://127.0.0.1:1234/v1")
    compact_catalog = [
        [cid, e["category"], e["name"], e["width"], e["depth"], e["height"], e["price"]]
        for cid, e in CATALOG.items()
    ]
    summary = facts(state.room, state.items)
    pieces = summary.pop("pieces")
    current_items = []
    for item, piece in zip(state.items, pieces):
        gaps = wall_gaps(state.room, item)
        wall = min(gaps, key=gaps.get)
        current_items.append({
            "id": item.id, "catalog_id": item.catalog_id or item.kind, "kind": item.kind,
            "name": item.name or item_spec(item).get("name") or item.kind,
            "x": item.x, "z": item.z, "yaw": item.yaw,
            "footprint_w_d": [round(piece["width"], 2), round(piece["depth"], 2)],
            "nearest_wall": wall, "wall_gap": round(max(gaps[wall], 0), 2),
            "locked": item.locked, "user_edited": item.manually_edited,
        })
    context = {
        "request": instruction,
        "next_new_id": max((i.id for i in state.items), default=0) + 1,
        "room": state.room.model_dump(),
        "current_items": current_items,
        "current_relationships": relationship_lines(state.room, state.items)[:8],
        "requirements": {
            "required_counts": {p.kind: p.count for p in state.room.preferences if p.strict and p.count},
            "preferred_counts": {p.kind: p.count for p in state.room.preferences if not p.strict and p.count},
            "excluded": [p.kind for p in state.room.preferences if p.strict and not p.count],
            "existing_counts": dict(Counter(item.kind for item in state.items)),
        },
        "current_conflicts": layout_issues(state.room, state.items),
        "totals": {"total_cost": summary["total"], "remaining_budget": summary["remaining_budget"]},
        "catalog_columns": ["catalog_id", "category", "name", "width", "depth", "height", "price"],
        "catalog": compact_catalog,
    }
    if feedback:
        context["previous_validation_errors"] = feedback
        context["retry_direction"] = (
            "Recalculate the proposed edits from the saved room. For an overlap, leave a "
            "gap between footprints. For excess cost, omit flexible additions first."
        )
    initial = not state.items
    system = DIRECTION
    if initial:
        system += ("\nFRESH ROOM: put every planned piece in add; move/remove/replace stay empty. Give each add a "
                   "relation: anchor large pieces with against_wall (pick a sensible wall), then attach chairs "
                   "(seat_at), nightstands (beside_bed), the coffee table (in_front_of) and the sofa (sofa_faces) "
                   "using next_new_id-based target ids. Satisfy required counts; add preferred pieces when they fit.")
    if advice_only_request(instruction):
        system += ("\nQUESTION OR ADVICE: answer the question, or give suggestions, in recommendation using the "
                   "measured context (current_items, current_relationships, current_conflicts, totals). Keep add, "
                   "move, remove and replace empty, and do not describe suggestions as already done.")
    if include_example:
        system += "\n\n" + EXAMPLES
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(context)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "room_edits", "strict": True,
                            "schema": Proposal.model_json_schema()},
        },
        "temperature": TEMPERATURE,
        "seed": SEED,
        "max_tokens": int(os.environ.get("PLANNER_MODEL_MAX_TOKENS", "1400")),
    }
    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urlopen(request, timeout=int(os.environ.get("PLANNER_MODEL_TIMEOUT", "900"))) as response:
        result = json.load(response)
    choice = result["choices"][0]
    raw = choice["message"]["content"]
    if attempts is not None:
        attempts.append(dict(raw=raw, seconds=round(time.perf_counter() - start, 3),
                             finish_reason=choice.get("finish_reason"), feedback=feedback))
    if TRACE is not None:
        TRACE.append(dict(request=instruction, system=system, context=context, raw=raw,
                          seconds=round(time.perf_counter() - start, 3),
                          finish_reason=choice.get("finish_reason"), feedback=feedback,
                          usage=result.get("usage")))
    proposal = Proposal.model_validate_json(raw)
    return proposal, result.get("model", model)


ADD_VERB = re.compile(r"\b(?:add|include|place|put|get|give me|bring in|buy|want|need)\b")
CLAUSE_END = re.compile(r"[.;?!,]|\b(?:and|then|but)\s+(?=(?:move|relocate|reposition|replace|swap|resize|"
                        r"rotate|turn|organi[sz]e|arrange|keep|leave|make|push|put|remove|delete|bring)\b)|"
                        r"\b(?:remove|delete|move|relocate|reposition|replace|swap|resize|rotate|organi[sz]e|"
                        r"arrange|keep|preserve|change)\b")
PLACE_WORDS = re.compile(r"\b(?:near|by|beside|next to|to the|in front of|in|on|against|for|at|so|that|facing|"
                         r"between|under|close to|closer|along|opposite|across)\b")
DEFINITE = re.compile(r"\b(?:the|my|this|that|these|those|our|your|existing|current|both|all|each|his|her|their)\b")
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "another": 1, "two": 2, "couple": 2, "pair": 2, "three": 3,
                "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
VARIANT_WORDS = {"armchair": "chair-arm", "office chair": "chair-office", "desk chair": "chair-office",
                 "dining chair": "chair-dining", "coffee table": "table-coffee", "dining table": "table-dining-small"}


def requested_additions(state, instruction):
    """{category: (count, preferred catalog id or None)} for pieces the request explicitly asks to ADD.
    "Put the chair at the desk" or "my nightstand" refer to existing pieces (definite determiner) and
    "a bigger desk" is a replacement, so neither counts as an addition."""
    from relations import CATEGORY_WORDS
    lower = instruction.lower()
    existing = {item.kind for item in state.items}
    found = {}
    for verb in ADD_VERB.finditer(lower):
        clause = CLAUSE_END.split(lower[verb.end():], maxsplit=1)[0]
        clause = PLACE_WORDS.split(clause, maxsplit=1)[0]
        if re.search(r"\b(?:bigger|larger|smaller|compact|different|replacement)\b", clause):
            continue
        for category, words in sorted(CATEGORY_WORDS.items(), key=lambda kv: -len(kv[0])):
            match = re.search(rf"\b(?:{words})\b", clause)
            if not match or category in found:
                continue
            prefix = clause[:match.start()].split()[-4:]
            if DEFINITE.search(" ".join(prefix)) and category in existing:
                continue                      # "put the chair ..." = an existing piece, not a new one
            tokens = [t for t in prefix if t.isdigit() or t in NUMBER_WORDS]
            count = min(int(tokens[-1]), 8) if tokens and tokens[-1].isdigit() else NUMBER_WORDS.get(tokens[-1], 1) if tokens else 1
            phrase = clause[max(0, match.start() - 8):match.end()]
            preferred = next((cid for word, cid in VARIANT_WORDS.items() if word in phrase), None)
            found[category] = (count, preferred)
            clause = clause[:match.start()] + " " * (match.end() - match.start()) + clause[match.end():]
    return found


def addition_variants(state, category, preferred=None):
    """Catalog ids to try, best first: the variant the user named, the variant of a piece of this
    category already in the room ("another chair" = the same chair), purpose-matching ones, the rest."""
    purpose = state.room.purpose.lower()
    same = [item.catalog_id for item in state.items if item.kind == category and item.catalog_id in CATALOG]
    variants = sorted((cid for cid, e in CATALOG.items() if e["category"] == category),
                      key=lambda cid: (not any(t in purpose for t in CATALOG[cid]["purposes"]), CATALOG[cid]["price"]))
    ordered = [preferred] * bool(preferred in CATALOG) + same[:1] + variants
    return list(dict.fromkeys(ordered))


def fulfill_explicit_additions(state, instruction, proposal):
    """Make the number of new pieces match an explicit request ("add two chairs"): keep the model's
    additions of the requested categories (with their relationships) up to the requested count and
    let Python supply any it omitted; placement stays in Python.  Returns (proposal, unplaced categories)."""
    requested = requested_additions(state, instruction)
    if not requested:
        return proposal, []
    kept_additions = []
    kept_counts = Counter()
    for addition in proposal.add:
        spec = resolve_catalog_entry(addition.kind)
        category = spec.get("category") if spec else None
        if category in requested and kept_counts[category] < requested[category][0]:
            preferred = requested[category][1]
            if preferred and addition.kind != preferred:      # "armchair" means the armchair variant
                addition = addition.model_copy(update={"kind": preferred})
            kept_additions.append(addition)
            kept_counts[category] += 1
    unresolved, supplied = [], []
    base = max((item.id for item in state.items), default=0)
    occupied = list(state.items)
    for index, addition in enumerate(kept_additions):
        spec = resolve_catalog_entry(addition.kind)
        occupied.append(Item(id=base + index + 1, kind=spec.get("category", addition.kind),
                             catalog_id=addition.kind if addition.kind in CATALOG else None,
                             x=addition.x, z=addition.z, yaw=addition.yaw))
    for category, (count, preferred) in requested.items():
        for _ in range(count - kept_counts[category]):
            for entry_id in addition_variants(state, category, preferred):
                candidates = placement_candidates(state.room, occupied, entry_id, limit=1, min_clearance=.5)
                if candidates:
                    kept_additions.append(Addition(kind=entry_id, **candidates[0]))
                    kept_counts[category] += 1
                    supplied.append(category)
                    occupied.append(Item(id=base + len(kept_additions), kind=category, catalog_id=entry_id,
                                         **candidates[0]))
                    break
            else:
                unresolved.append(category)
    note = f" (Python added the requested {', '.join(dict.fromkeys(supplied))} that the model left out.)" if supplied else ""
    corrected = proposal.model_copy(update={"add": kept_additions, "recommendation": proposal.recommendation + note})
    return corrected, unresolved


def apply_proposal(state, proposal):
    items = {item.id: item for item in state.items}
    targets = [move.id for move in proposal.move] + proposal.remove
    if len(set(targets)) != len(targets):
        raise ValueError("The proposal edits the same item twice.")
    for item_id in targets:
        if item_id not in items:
            raise ValueError(f"Item {item_id} does not exist.")
    next_id = max(items, default=0) + 1
    for move in proposal.move:
        items[move.id] = items[move.id].model_copy(update=move.model_dump(exclude={"id"} | RELATION_FIELDS))
    for item_id in proposal.remove:
        del items[item_id]
    for index, addition in enumerate(proposal.add, start=next_id):
        spec = resolve_catalog_entry(addition.kind)
        if not spec:
            raise ValueError(f"Unknown catalog item {addition.kind}.")
        catalog_id = addition.kind if addition.kind in CATALOG else None
        kind = spec.get("category", addition.kind)
        items[index] = Item(id=index, kind=kind, catalog_id=catalog_id,
                            **addition.model_dump(exclude={"kind"} | RELATION_FIELDS))
    return list(items.values())


def correct_layout(state, proposal):
    """Apply the proposal literally, then move only the changed pieces that collide (or new pieces that
    crowd others) to the nearest free spot; untouched pieces never move here."""
    proposed = apply_proposal(state, proposal)
    moved_ids = [move.id for move in proposal.move]
    next_id = max((item.id for item in state.items), default=0) + 1
    added_ids = list(range(next_id, next_id + len(proposal.add)))
    changed_ids = moved_ids + added_ids
    by_id = {item.id: item for item in proposed}
    changed = set(changed_ids)
    placed = [item for item in proposed if item.id not in changed]

    for item_id in changed_ids:
        item = by_id[item_id]
        # A moved piece keeps the position the model gave it unless it collides or leaves the room
        # (a chair turned around at its desk must stay at the desk); a NEW piece also needs 0.5 m.
        if (not violations(state.room, [*placed, item], require_items=False)
                and (item_id in moved_ids
                     or all(footprint_gap(item, other) + 1e-8 >= .5 for other in placed))):
            placed.append(item)
            continue
        candidates = placement_candidates(
            state.room, placed, item.catalog_id or item.kind, origin=(item.x, item.z), limit=1,
            preferred_yaw=item.yaw, min_clearance=.5,
        )
        if candidates:
            item = item.model_copy(update=candidates[0])
            by_id[item_id] = item
        placed.append(item)

    return [by_id[item.id] for item in proposed]
