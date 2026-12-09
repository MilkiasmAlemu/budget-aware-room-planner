"""FastAPI routes shared by the Three.js editor and the model."""
import http.client
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError

from inference import (Addition, Replacement, advice_only_request, ask_model, correct_layout,
                       fulfill_explicit_additions, requested_additions)
from relations import (WALLS, apply_relation, arrange, attached_followers, conflicts, infer_relation,
                       mentioned_ids, parse_keep_ids, place_on_wall, relation_holds, relationship_lines,
                       requested_wall, wall_gaps, WALL_REQUEST, ORGANIZE_REQUEST, SWAP_REQUEST)
from planner import (
    CATALOG,
    Data,
    Item,
    MAX_ITEMS,
    Position,
    Room,
    State,
    StaleRevision,
    cost,
    facts,
    fallback_position,
    footprint,
    layout_issues,
    load,
    resolve_conflicts,
    item_spec,
    resolve_catalog_entry,
    custom_catalog_path,
    placement_candidates,
    save,
    summarize_changes,
    structural_violations,
    violations,
)

app = FastAPI()
static = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=static), name="static")


class Version(Data):
    revision: int


class Setup(Version):
    room: Room


class ManualEdit(Version):
    position: Position
    locked: bool = False
    catalog_id: str | None = None
    width: float | None = Field(default=None, gt=0, le=20)
    depth: float | None = Field(default=None, gt=0, le=20)
    height: float | None = Field(default=None, gt=0, le=6)
    price: float | None = Field(default=None, ge=0, le=100000)
    name: str | None = None


class Revision(Version):
    instruction: str = Field(min_length=1, max_length=750)


class AddItem(Version):
    kind: str
    position: Position | None = None


class DuplicateItem(Version):
    pass


class HistoryState(Version):
    state: State


class CustomFurniture(Version):
    name: str = Field(min_length=1, max_length=100)
    category: str = Field(min_length=1, max_length=50)
    width: float = Field(gt=0, le=20)
    depth: float = Field(gt=0, le=20)
    height: float = Field(gt=0, le=6)
    price: float = Field(ge=0, le=100000)
    description: str = Field(default="", max_length=300)
    place: bool = False


@app.get("/")
def index():
    return FileResponse(static / "index.html")


@app.get("/api/room")
def read_room():
    return view(load())


@app.get("/api/layout.json")
def export_layout():
    return load()


def view(state):
    return {
        "state": state,
        "catalog": CATALOG,
        "total": cost(state.items),
        "facts": facts(state.room, state.items),
    }


def current(revision):
    state = load()
    if state.revision != revision:
        raise HTTPException(409, "The saved layout changed. Reload the page and try again.")
    return state


def store(state, previous, extra_lines=()):
    lines = [*summarize_changes(previous, state), *extra_lines]
    state = state.model_copy(update={"verified_changes": lines[:64]})
    try:
        return warn(view(save(state)))
    except StaleRevision:
        raise HTTPException(409, "The saved layout changed. Reload the page and try again.")


def check_manual(state):
    """Manual editing is permissive: overlaps, boundary and height conflicts, budget and
    preferences are warnings only. Only an absolute item-count cap is enforced."""
    if len(state.items) > MAX_ITEMS:
        raise HTTPException(422, f"Use at most {MAX_ITEMS} furniture pieces.")


def warn(payload, prefix=""):
    issues = payload["facts"]["issues"]
    if issues["count"] and not payload.get("notice"):
        parts = []
        if issues["overlaps"]:
            parts.append(f"{len(issues['overlaps'])} overlap(s)")
        if issues["outside"]:
            parts.append(f"{len(issues['outside'])} piece(s) outside the room")
        if issues["too_tall"]:
            parts.append(f"{len(issues['too_tall'])} piece(s) taller than the room")
        payload["notice"] = (prefix + "Saved with warning: " + ", ".join(parts)
                             + ". Drag pieces apart, or ask the AI to resolve conflicts.")
    return payload


def requirement_plan(room):
    """Split the questionnaire into required counts, preferred counts and excluded categories.
    Required = strict with count > 0, preferred = non-strict count > 0, excluded = strict count 0;
    categories without a preference are unrestricted."""
    required = {p.kind: p.count for p in room.preferences if p.strict and p.count}
    preferred = {p.kind: p.count for p in room.preferences if not p.strict and p.count}
    excluded = sorted(p.kind for p in room.preferences if p.strict and not p.count)
    return required, preferred, excluded


def fitting_variants(room, kind):
    """Catalog variants of a category whose footprint (either orientation) and height fit the room."""
    return [cid for cid, e in CATALOG.items() if e["category"] == kind
            and e["height"] <= room.height
            and ((e["width"] <= room.width and e["depth"] <= room.depth)
                 or (e["depth"] <= room.width and e["width"] <= room.depth))]


def choose_variant(room, kind):
    """Variant used when Python must supply a required piece the model omitted: the cheapest
    fitting variant whose listed purposes match the room, else the cheapest fitting one."""
    options = fitting_variants(room, kind)
    if not options:
        return None
    purpose = room.purpose.lower()
    matching = [cid for cid in options if any(t in purpose for t in CATALOG[cid]["purposes"])]
    return min(matching or options, key=lambda cid: CATALOG[cid]["price"])


def ensure_requirements(state, proposal, instruction, enforce_required):
    """Make the proposal honour the questionnaire: drop additions of excluded categories (unless
    the request names that category) and, for generation/settings, add any required piece the
    model omitted.  Returns (proposal, list of recovered-category strings)."""
    required, _, excluded = requirement_plan(state.room)
    lower = instruction.lower()
    adds = [a for a in proposal.add
            if category_of(a.kind) not in excluded or re.search(rf"\b{re.escape(category_of(a.kind) or '')}", lower)]
    recovered = []
    if enforce_required:
        # Generation/settings: when the model picks a variant meant for another purpose (an office
        # chair in a living room) and a same-category variant suits this room, use the closest-priced one.
        purpose = state.room.purpose.lower()
        suits = lambda cid: any(t in purpose for t in CATALOG[cid]["purposes"])
        desk_present = any(i.kind == "desk" for i in state.items) or any(category_of(a.kind) == "desk" for a in adds)
        for n, a in enumerate(adds):
            if category_of(a.kind) == "chair" and desk_present:
                continue                                    # a desk chair stays a desk chair
            if a.kind in CATALOG and not suits(a.kind):
                better = [c for c in fitting_variants(state.room, category_of(a.kind)) if suits(c)]
                if better:
                    price = CATALOG[a.kind]["price"]
                    adds[n] = a.model_copy(update={"kind": min(better, key=lambda c: abs(CATALOG[c]["price"] - price))})
        removed = set(proposal.remove)
        for kind, count in required.items():
            have = sum(1 for i in state.items if i.kind == kind and i.id not in removed)
            have += sum(1 for a in adds if category_of(a.kind) == kind)
            variant = choose_variant(state.room, kind)
            for n in range(max(0, count - have)):
                if variant is None:
                    break
                adds.append(Addition(kind=variant, x=round(state.room.width / 2, 2),
                                     z=round(state.room.depth / 2, 2), yaw=0))
                recovered.append(kind)
    return proposal.model_copy(update={"add": adds}), recovered


def fit_strict_budget(state, items):
    """Strict budget only: swap AI-added/replaced pieces to cheaper variants of the same category,
    then drop optional (non-required) AI additions, until the total fits.  Existing pieces are kept."""
    room = state.room
    if not room.strict_budget or cost(items) <= room.budget:
        return items, []
    notes = []
    before = {i.id: i for i in state.items}
    changeable = [i for i in items if i.id not in before or i.catalog_id != before[i.id].catalog_id]
    for item in sorted(changeable, key=lambda i: -item_spec(i)["price"]):
        if cost(items) <= room.budget:
            break
        cheaper = min(fitting_variants(room, item.kind), key=lambda c: CATALOG[c]["price"], default=None)
        if cheaper and CATALOG[cheaper]["price"] < item_spec(item)["price"]:
            swapped = item.model_copy(update={"catalog_id": cheaper, "width": None, "depth": None,
                                              "height": None, "price": None, "name": None, "render": None})
            items = [swapped if i.id == item.id else i for i in items]
            notes.append(f"Strict budget: used the cheaper {CATALOG[cheaper]['name']} for {item.kind} #{item.id}.")
    required, _, _ = requirement_plan(room)
    for item in sorted((i for i in items if i.id not in before), key=lambda i: -item_spec(i)["price"]):
        if cost(items) <= room.budget:
            break
        same = sum(1 for i in items if i.kind == item.kind)
        if same > required.get(item.kind, 0):
            items = [i for i in items if i.id != item.id]
            notes.append(f"Strict budget: left out the optional {item.kind} the AI proposed.")
    return items, notes


def smallest_variant(room, kind):
    return min(fitting_variants(room, kind), key=lambda c: CATALOG[c]["width"] * CATALOG[c]["depth"], default=None)


def pack_required(state, required):
    """Greedy packing test: place the smallest variant of every missing required piece (largest
    first) with the same collision search the planner uses, packing from a corner and then from
    the centre.  Returns the categories that could not be placed by either attempt ([] = feasible)."""
    pieces = []
    for kind, count in required.items():
        missing = count - sum(1 for i in state.items if i.kind == kind)
        variant = smallest_variant(state.room, kind)
        pieces += [variant] * max(0, missing) if variant else []
    pieces.sort(key=lambda c: -CATALOG[c]["width"] * CATALOG[c]["depth"])
    best = None
    for origin in ((0, 0), None):
        placed, unplaced = list(state.items), []
        for cid in pieces:
            spot = placement_candidates(state.room, placed, cid, origin=origin, limit=1)
            if spot:
                placed.append(Item(id=max((i.id for i in placed), default=0) + 1,
                                   kind=CATALOG[cid]["category"], catalog_id=cid, **spot[0]))
            else:
                unplaced.append(CATALOG[cid]["category"])
        if best is None or len(unplaced) < len(best):
            best = unplaced
    return best or []


def downsize_conflicted(state, items):
    """Last step for generation when conflicts remain: swap new pieces that are in conflict to the
    smallest variant of their category and re-run conflict resolution.  Kept only if it helps."""
    issues = layout_issues(state.room, items)
    ids = set(issues["outside"]) | {i for pair in issues["overlaps"] for i in pair}
    before = {i.id for i in state.items}
    swapped = []
    for item in items:
        small = smallest_variant(state.room, item.kind) if item.id in ids and item.id not in before else None
        if small and small != item.catalog_id and item.catalog_id in CATALOG:
            item = item.model_copy(update={"catalog_id": small, "width": None, "depth": None,
                                           "height": None, "price": None, "name": None, "render": None})
        swapped.append(item)
    trial, left = resolve_conflicts(state.room, swapped, protected=before)
    room = state.room
    for origin in ((0, 0), (room.width, 0), (0, room.depth), (room.width, room.depth)):
        if not left:
            break
        # corner-first repack of the new pieces (largest first), like pack_required
        placed = [i for i in swapped if i.id in before]
        for item in sorted((i for i in swapped if i.id not in before), key=lambda i: -(item_spec(i)["width"] * item_spec(i)["depth"])):
            spec = item_spec(item)
            spot = placement_candidates(room, placed, item.catalog_id or item.kind, origin=origin, limit=1,
                                        extra={"width": spec["width"], "depth": spec["depth"], "height": spec["height"]})
            placed.append(item.model_copy(update=spot[0]) if spot else item)
        order = {i.id: n for n, i in enumerate(swapped)}
        placed.sort(key=lambda i: order[i.id])
        packed = layout_issues(room, placed)["count"]
        if packed < left:
            trial, left = placed, packed
    if left < issues["count"]:
        return trial, left, ["Some pieces were switched to smaller catalog variants so everything fits."]
    return items, issues["count"], []


def check_feasibility(state):
    """Reject configurations that cannot work before asking the model, with a specific reason.
    Uses the cheapest/smallest catalog variant that fits, so a requirement is only called impossible
    when no variant can satisfy it."""
    room = state.room
    required, _, excluded = requirement_plan(room)
    problems = []
    minimum_cost, minimum_area = 0.0, 0.0
    for kind, count in required.items():
        have = sum(1 for i in state.items if i.kind == kind)
        variants = fitting_variants(room, kind)
        if not variants:
            sizes = sorted((e["width"] * e["depth"], f"{e['width']:g}x{e['depth']:g}x{e['height']:g} m")
                           for e in CATALOG.values() if e["category"] == kind)
            problems.append(f"no {kind} variant can fit in a {room.width:g} x {room.depth:g} x {room.height:g} m room "
                            f"(smallest {kind}: {sizes[0][1] if sizes else 'none'})")
            continue
        missing = max(0, count - have)
        minimum_cost += missing * min(CATALOG[c]["price"] for c in variants)
        minimum_area += missing * min(CATALOG[c]["width"] * CATALOG[c]["depth"] for c in variants)
    free_area = room.width * room.depth - sum(item_spec(i)["width"] * item_spec(i)["depth"] for i in state.items)
    if minimum_area > free_area * .85:
        problems.append(f"the smallest required pieces cover {minimum_area:.1f} m2, more than 85% of the "
                        f"{max(free_area, 0):.1f} m2 of free floor (space must stay to walk and open drawers)")
    if room.strict_budget and cost(state.items) + minimum_cost > room.budget:
        problems.append(f"with strict budget on, the cheapest required furniture costs ${cost(state.items) + minimum_cost:g}, "
                        f"above the ${room.budget} budget (turn strict budget off or raise the budget)")
    if not problems:
        unplaced = pack_required(state, required)
        if unplaced:
            problems.append(f"even the smallest variants do not fit together without overlap: no free space "
                            f"was found for {', '.join(unplaced)} in a {room.width:g} x {room.depth:g} m room")
    clash = [k for k in required if k in excluded]
    if clash:
        problems.append(f"{', '.join(clash)} is both required and excluded")
    if problems:
        raise HTTPException(422, "Cannot generate this design: " + "; ".join(problems)
                            + ". Your saved design is unchanged.")


def optional_kinds(state):
    counts = Counter(item.kind for item in state.items)
    preferences = {entry.kind: entry for entry in state.room.preferences}
    available = []
    categories = sorted({entry["category"] for entry in CATALOG.values()})
    for kind in categories:
        preference = preferences.get(kind)
        if preference and (
            preference.strict or counts[kind] >= preference.count
        ):
            continue
        spec = resolve_catalog_entry(kind)
        if not spec:
            continue
        purposes = {term for entry in CATALOG.values() if entry["category"] == kind for term in entry["purposes"]}
        room_purpose = state.room.purpose.lower()
        if purposes and not any(term in room_purpose or room_purpose in term for term in purposes):
            continue      # e.g. no bed offered as an optional extra in a living room
        if cost(state.items) + spec["price"] > state.room.budget and not state.room.strict_budget:
            continue
        if state.room.strict_budget and cost(state.items) + spec["price"] > state.room.budget:
            continue
        if placement_candidates(state.room, state.items, kind, limit=1, min_clearance=.5):
            available.append(kind)
    return available


@app.put("/api/room")
def change_room(request: Setup):
    state = current(request.revision)
    if request.room == state.room:
        return view(state)
    candidate = state.model_copy(update={"room": request.room})
    geometry_changed = (
        state.room.width != request.room.width
        or state.room.depth != request.room.depth
        or state.room.height != request.room.height
    )
    policy_or_text_changed = (
        state.room.purpose != request.room.purpose
        or state.room.occupants != request.room.occupants
        or state.room.style != request.room.style
        or state.room.preferences != request.room.preferences
    )
    budget_only = (
        (state.room.budget != request.room.budget
         or state.room.strict_budget != request.room.strict_budget)
        and not geometry_changed
        and not policy_or_text_changed
    )
    if geometry_changed or budget_only:
        check_manual(candidate)
        return store(candidate, state)
    check_feasibility(candidate)
    remaining = request.room.budget - cost(state.items)
    counts = Counter(item.kind for item in state.items)
    wanted = [p for p in request.room.preferences if p.count > counts[p.kind]]
    if (not violations(candidate.room, candidate.items)
            and wanted and all(resolve_catalog_entry(p.kind)["price"] > remaining for p in wanted)
            and not any(not p.count and counts[p.kind] for p in candidate.room.preferences)):
        # The current arrangement meets all hard constraints. Save the settings
        # without asking the model to spend money that is not available.
        return store(candidate.model_copy(update={"recommendation": ""}), state)
    return design(candidate, "Apply the new questionnaire and dimensions to the existing room. "
                  "Add missing required items and remove strictly excluded items. "
                  f"Keeping all current pieces leaves ${remaining} of the new budget. "
                  "Add flexible items only if they fit and there is enough budget. "
                  "Move or remove only items the AI is explicitly allowed to change. "
                  "Keep all manually edited items and legacy locked items unchanged. "
                  "If the current layout already works and no requested improvement fits, "
                  "return empty edit lists and explain the trade-off.", rearrange=False)


@app.post("/api/room/new")
def new_room(request: Version):
    state = current(request.revision)
    return store(State(revision=state.revision), state)


@app.post("/api/room/manual-history")
def restore_history(request: HistoryState):
    state = current(request.revision)
    restored = request.state.model_copy(update={"revision": state.revision})
    check_manual(restored)
    return store(restored, state)


@app.put("/api/items/{item_id}")
def edit_item(item_id: int, request: ManualEdit):
    state = current(request.revision)
    item = next((item for item in state.items if item.id == item_id), None)
    if item is None:
        raise HTTPException(404, "Furniture item not found.")
    position = request.position.model_dump()
    property_changes = {
        "catalog_id": request.catalog_id,
        "width": request.width,
        "depth": request.depth,
        "height": request.height,
        "price": request.price,
        "name": request.name,
    }
    property_changes = {key: value for key, value in property_changes.items() if value is not None}
    moved = any(getattr(item, key) != value for key, value in position.items())
    dimensions_changed = any(property_changes)
    updated = item.model_copy(update={
        **position,
        **property_changes,
        "locked": item.locked,
        "manually_edited": moved or dimensions_changed or bool(property_changes),
    })
    if request.catalog_id and request.catalog_id in CATALOG:
        updated = updated.model_copy(update={"kind": CATALOG[request.catalog_id]["category"]})
    items = [updated if other.id == item_id else other for other in state.items]
    recommendation = "" if moved else state.recommendation
    candidate = state.model_copy(update={"items": items, "recommendation": recommendation})
    check_manual(candidate)
    return store(candidate, state)


@app.post("/api/items")
def add_item(request: AddItem):
    state = current(request.revision)
    spec = resolve_catalog_entry(request.kind)
    if not spec:
        raise HTTPException(422, "Unknown furniture type.")
    catalog_id = request.kind if request.kind in CATALOG else None
    kind = spec.get("category", request.kind)
    if len(state.items) >= MAX_ITEMS:
        raise HTTPException(422, f"Use at most {MAX_ITEMS} furniture pieces.")
    next_id = max((item.id for item in state.items), default=0) + 1
    position = request.position.model_dump() if request.position else None
    if position is None:
        candidates = placement_candidates(
            state.room, state.items, request.kind, limit=1, min_clearance=.5,
        )
        position = candidates[0] if candidates else None
    overlap_notice = False
    item_fields = {}
    if catalog_id and catalog_id.startswith("custom-"):
        item_fields = {
            "width": spec["width"], "depth": spec["depth"], "height": spec["height"],
            "price": spec["price"], "name": spec["name"], "render": spec["render"],
        }
    if position is None:
        probe = Item(id=next_id, kind=kind, catalog_id=catalog_id, x=0, z=0, yaw=0, **item_fields)
        position = fallback_position(state.room, state.items, probe)
        overlap_notice = True
    item = Item(id=next_id, kind=kind, catalog_id=catalog_id, manually_edited=True,
                **item_fields, **position)
    candidate = state.model_copy(update={
        "items": [*state.items, item],
        "recommendation": "",
    })
    check_manual(candidate)
    payload = store(candidate, state)
    payload["focus"] = next_id
    if overlap_notice and not payload.get("notice"):
        payload["notice"] = ("No free space was left, so the piece was added overlapping other "
                             "furniture. Drag it where you want it or ask the AI to organize the room.")
    return payload


@app.post("/api/catalog/custom")
def create_custom_furniture(request: CustomFurniture):
    import json
    state = current(request.revision)
    custom_path = custom_catalog_path()
    custom_entries = []
    if custom_path.exists():
        custom_entries = json.loads(custom_path.read_text())
    suffix = max([int(entry["id"].split("-")[-1]) for entry in custom_entries
                  if entry["id"].startswith("custom-") and entry["id"].split("-")[-1].isdigit()] or [0])
    catalog_id = f"custom-{suffix + 1}"
    entry = {
        "id": catalog_id,
        "category": request.category,
        "name": request.name,
        "width": request.width,
        "depth": request.depth,
        "height": request.height,
        "price": request.price,
        "purposes": [],
        "styles": [],
        "render": "generic" if request.category not in {"bed","desk","chair","dresser","sofa","table"} else request.category,
        "color": "#9aa39c",
        "description": request.description,
        "custom": True,
    }
    custom_entries.append(entry)
    custom_path.write_text(json.dumps(custom_entries, indent=2))
    CATALOG[catalog_id] = entry
    return add_item(AddItem(revision=request.revision, kind=catalog_id))


@app.delete("/api/items/{item_id}")
def delete_item(item_id: int, revision: int):
    state = current(revision)
    item = next((item for item in state.items if item.id == item_id), None)
    if item is None:
        raise HTTPException(404, "Furniture item not found.")
    candidate = state.model_copy(update={
        "items": [other for other in state.items if other.id != item_id],
        "recommendation": "",
    })
    check_manual(candidate)
    return store(candidate, state)


@app.post("/api/items/{item_id}/duplicate")
def duplicate_item(item_id: int, request: DuplicateItem):
    state = current(request.revision)
    item = next((item for item in state.items if item.id == item_id), None)
    if item is None:
        raise HTTPException(404, "Furniture item not found.")
    if len(state.items) >= MAX_ITEMS:
        raise HTTPException(422, f"Use at most {MAX_ITEMS} furniture pieces.")
    position = placement_candidates(
        state.room, state.items, item.catalog_id or item.kind, origin=(item.x, item.z), limit=1,
        min_clearance=.5, extra={"width": item.width, "depth": item.depth, "height": item.height},
    )
    overlapped = not position
    if overlapped:
        spot = fallback_position(state.room, state.items, item)
        spot = {"x": min(spot["x"] + .3, 20), "z": min(spot["z"] + .3, 20), "yaw": item.yaw}
        position = [spot]
    copied = Item(
        id=max((other.id for other in state.items), default=0) + 1,
        kind=item.kind,
        catalog_id=item.catalog_id,
        width=item.width,
        depth=item.depth,
        height=item.height,
        price=item.price,
        name=item.name,
        render=item.render,
        manually_edited=True,
        **position[0],
    )
    candidate = state.model_copy(update={
        "items": [*state.items, copied],
        "recommendation": "",
    })
    check_manual(candidate)
    payload = store(candidate, state)
    payload["focus"] = copied.id
    if overlapped and not payload.get("notice"):
        payload["notice"] = "No free space was left, so the copy overlaps other furniture."
    return payload


TARGET_KINDS = {"seat_at": {"desk", "table"}, "beside_bed": {"bed"}, "sofa_faces": {"tv stand"}, "in_front_of": {"sofa"}}
# A revision may add furniture only when it asks for something new ("add", "include", "another",
# "I need a ...", "give me two more chairs"); "I want more open space" or "move the desk" never adds.
ADD_INTENT = re.compile(r"\b(?:add(?:ing)?|include|bring in|buy|complete|another|extra)\b|"
                        r"\b(?:need|want|get|give me|put in)\s+(?:a|an|some|one|two|three|four|"
                        r"more\s+(?!space|room|light|open|floor|walking))\b", re.I)
REMOVE_WORDS = re.compile(r"\b(remove|delete|get rid|declutter|take out|take away|redesign|start over|start fresh)\b", re.I)
def category_of(kind):
    """Category of a catalog id ("desk-large" -> "desk") or of a bare category name ("desk")."""
    if kind in CATALOG:
        return CATALOG[kind]["category"]
    if any(e["category"] == kind for e in CATALOG.values()):
        return kind
    spec = resolve_catalog_entry(kind)
    return spec.get("category", kind) if spec else None


def area_of(kind):
    spec = resolve_catalog_entry(kind)
    return spec["width"] * spec["depth"] if spec else 0


def broad_rearrangement_requested(instruction):
    lower = instruction.lower()
    wants_walls = bool(WALL_REQUEST.search(lower))
    general = bool(re.search(r"\bfurniture\b|\beverything\b|\ball\b|\broom\b|\bpieces\b|\bremaining\b|\brest\b", lower))
    targeted = bool(re.search(r"\b(only|just)\b", lower)) and not ORGANIZE_REQUEST.search(lower)
    return not targeted and (bool(ORGANIZE_REQUEST.search(lower)) or (wants_walls and general))


GENERAL_WORDS = re.compile(r"\b(?:everything|furniture|the rest|all (?:the |of the )?(?:other )?(?:pieces|items)|"
                           r"whole room|entire room|layout)\b", re.I)


@dataclass(frozen=True)
class RequestScope:
    """What one request allows the AI to change, decided once and used by every later step.

    * question: questions/advice never change the room.
    * keep: pieces the user said to keep ("keep my bed where it is").
    * changeable: ids the model may move, remove or replace.  A targeted request ("put my chair at
      the desk") may change only the pieces it names; a whole-room request ("organize the room",
      "make it less crowded", "rearrange everything else", or a request that names no existing piece
      and adds nothing) may change everything except kept pieces and legacy-locked pieces it does not
      name.  Whether a piece was dragged by hand does not matter: naming it is enough to change it.
    * arrange: also run Python's wall/open-centre arrangement (organize-type wording only).
    """
    question: bool
    keep: frozenset
    changeable: frozenset
    arrange: bool


def request_scope(state, instruction, initial=False, rearrange=True):
    ids = {i.id for i in state.items}
    if initial:
        return RequestScope(False, frozenset(), frozenset(ids), True)
    if advice_only_request(instruction):
        return RequestScope(True, frozenset(), frozenset(), False)
    keep = parse_keep_ids(instruction, state.items)
    named = mentioned_ids(instruction, state.items) - keep
    whole = (not rearrange or broad_rearrangement_requested(instruction) or bool(GENERAL_WORDS.search(instruction))
             or (not named and not requested_additions(state, instruction)))
    locked_unnamed = {i.id for i in state.items if i.locked and i.id not in named}
    changeable = (ids - keep - locked_unnamed) if whole else named
    return RequestScope(False, frozenset(keep), frozenset(changeable),
                        rearrange and broad_rearrangement_requested(instruction))


# "turn the chair around", "I want the chair facing the other way", "rotate the desk": the schema
# carries an absolute yaw, so an explicit relative turn is resolved by Python for the named piece.
TURN_REQUEST = re.compile(r"\b(?:turn|rotate|spin|flip)\w*\b.*?\b(?:around|round|the other way|180)\b|"
                          r"\bfac\w* the other way\b|\b(?:rotate|turn)\w* .*?\b(?:90|quarter)\b", re.I)


def turned_moves(state, instruction, scope):
    """Moves that rotate each named piece in place (+180 for around/the other way, +90 for a quarter
    turn), or None when the request is not a plain turn of one or two named pieces."""
    lower = instruction.lower()
    if not TURN_REQUEST.search(lower) or ORGANIZE_REQUEST.search(lower) or re.search(r"\bfac\w* (?:the|toward|towards) (?!other)", lower):
        return None
    named = [i for i in state.items if i.id in mentioned_ids(instruction, state.items) and i.id in scope.changeable]
    if not 1 <= len(named) <= 2:
        return None
    step = 90 if re.search(r"\b(?:90|quarter)\b", lower) else 180
    from inference import Move
    return [Move(id=i.id, x=i.x, z=i.z, yaw=(i.yaw + step) % 360) for i in named]


AGAINST_WORDS = re.compile(r"\b(?:against|along|to|on|onto|by|next to|near|toward|towards|over by)\b(?! .*away)", re.I)


def normalize_operations(state, proposal, instruction, initial, scope=None):
    """Turn model output into unambiguous operations (add / remove / replace / move) that match the
    wording of the request: only pieces in the request scope change, a swap is never a second piece,
    a wall the user named is the wall used, and unrequested additions/removals are dropped."""
    lower = instruction.lower()
    original = {i.id: i for i in state.items}
    scope = scope or request_scope(state, instruction, initial)
    if scope.question:
        return proposal.model_copy(update={"add": [], "move": [], "remove": [], "replace": []})
    protected_ids = set(original) - scope.changeable
    adds, removes, replaces = list(proposal.add), list(proposal.remove), list(proposal.replace)
    moves = []
    used = set()
    subject_kind = {"seat_at": "chair", "beside_bed": "nightstand", "sofa_faces": "sofa", "in_front_of": "table"}
    for m in proposal.move:
        if m.id not in original:
            # The model referred to an id that does not exist: recover the intended piece when unambiguous.
            kind = subject_kind.get(m.relation)
            if kind is None:
                named = [k for k in {i.kind for i in state.items} if re.search(rf"\b{re.escape(k)}s?\b", lower)]
                kind = named[0] if len(named) == 1 else None
            pool = [i for i in state.items if i.kind == kind and i.id not in used and i.id not in protected_ids]
            if kind and pool:
                m = m.model_copy(update={"id": pool[0].id})
            else:
                continue
        used.add(m.id)
        moves.append(m)
    removes = [r for r in removes if r in original and r not in protected_ids]
    moves = [m for m in moves if m.id not in protected_ids]
    turned = None if initial else turned_moves(state, instruction, scope)
    if turned:
        moves = turned + [m for m in moves if m.id not in {t.id for t in turned}]
    wall = None if initial else requested_wall(instruction)
    if wall:
        # "push the bed against the left wall": the wall the user named wins over the model's guess
        moves = [m.model_copy(update={"relation": "against_wall", "wall": wall})
                 if m.relation == "against_wall" or (m.relation == "none" and AGAINST_WORDS.search(lower)) else m
                 for m in moves]
    swap = (not initial) and bool(SWAP_REQUEST.search(lower))
    named = {k for k in {i.kind for i in state.items} if re.search(rf"\b{re.escape(k)}s?\b", lower)}
    if swap and not ORGANIZE_REQUEST.search(lower) and not WALL_REQUEST.search(lower):
        # a replace/resize request is about the named piece(s): ignore moves of other categories
        # (e.g. a move that carried the desk's coordinates under the bed's id)
        moves = [m for m in moves if original[m.id].kind in named]
    if swap:
        for rid in list(removes):
            cat = original[rid].kind if rid in original else None
            match = next((a for a in adds if category_of(a.kind) == cat), None)
            if match:
                replaces.append(Replacement(id=rid, kind=match.kind))
                adds.remove(match)
                removes.remove(rid)
        for add in list(adds):
            cat = category_of(add.kind)
            target = next((i for i in state.items if i.kind == cat
                           and i.id not in {r.id for r in replaces} and i.id not in removes), None)
            if target and cat:
                replaces.append(Replacement(id=target.id, kind=add.kind))
                adds.remove(add)
    if swap and not replaces and len(named) == 1:
        # the model ignored the swap: replace the single named piece in place (variant chosen below,
        # or a catalog variant named in the request)
        kind = next(iter(named))
        pieces = [i for i in state.items if i.kind == kind and i.id not in removes]
        if len(pieces) == 1:
            # "a twin", "the queen", "an L-shaped one": the variant word of a catalog id also names it
            # (size words are left to the bigger/smaller rule below)
            variant_word = lambda cid: cid.split("-", 1)[-1].replace("-", "[- ]?")
            by_name = [cid for cid, e in CATALOG.items() if e["category"] == kind and cid != pieces[0].catalog_id
                       and (e["name"].lower() in lower
                            or (cid.split("-", 1)[-1] not in ("two", "three", "small", "large")
                                and "-" in cid and re.search(rf"\b{variant_word(cid)}\b", lower)))]
            replaces.append(Replacement(id=pieces[0].id, kind=by_name[0] if by_name else (pieces[0].catalog_id or kind)))
    # "bigger/larger/smaller" must really change the size in that direction
    fixed = []
    for r in replaces:
        old = original.get(r.id)
        smaller = bool(re.search(r"smaller|compact|less space|tinier", lower))
        if old is not None and (re.search(r"bigger|larger|large|big", lower) or smaller):
            cat = old.kind
            old_area = (item_spec(old)["width"] * item_spec(old)["depth"])
            bigger = not smaller
            ok = area_of(r.kind) > old_area + 1e-9 if bigger else area_of(r.kind) < old_area - 1e-9
            if not ok:
                options = sorted((e["width"] * e["depth"], cid) for cid, e in CATALOG.items() if e["category"] == cat
                                 and ((e["width"] * e["depth"] > old_area + 1e-9) if bigger else (e["width"] * e["depth"] < old_area - 1e-9)))
                if options:
                    r = Replacement(id=r.id, kind=(options[0][1] if bigger else options[-1][1]))
        fixed.append(r)
    replaces = [r for r in fixed if r.id in original and r.id not in protected_ids
                and r.kind != original[r.id].catalog_id]
    if not initial and not ADD_INTENT.search(lower):
        adds = []
    if not initial and not REMOVE_WORDS.search(lower):
        removes = []
    return proposal.model_copy(update={"add": adds, "move": moves, "remove": removes, "replace": replaces})


def build_items(state, proposal, instruction, initial, rearrange=True):
    """Deterministic half of the pipeline: realize the model's operations and relationships with exact
    geometry, bring attached pieces along with a moved anchor, optionally arrange for walls/open space,
    and separate remaining conflicts without touching pieces outside the request scope.
    Returns (items, unresolved_conflict_count, notes, normalized proposal)."""
    room = state.room
    lower = instruction.lower()
    notes = []
    scope = request_scope(state, instruction, initial, rearrange)
    original = {i.id: i for i in state.items}
    attempted = {*proposal.remove, *(m.id for m in proposal.move), *(r.id for r in proposal.replace)}
    proposal = normalize_operations(state, proposal, instruction, initial, scope)
    if scope.question:
        notes.append("Advice only; the room's furniture was not changed.")
        return list(state.items), layout_issues(room, state.items)["count"], notes, proposal
    locked_kept = sorted(i for i in attempted & set(original) if original[i].locked and i not in scope.changeable)
    if locked_kept:
        notes.append("Locked furniture (a setting from an older saved design) was left unchanged by the AI: "
                     + ", ".join(f"#{i}" for i in locked_kept)
                     + ". Name it in a request to change it, or edit or remove it manually.")
    kept = sorted(i for i in attempted & scope.keep)
    if kept:
        notes.append("Kept in place as you asked: " + ", ".join(f"{original[i].kind} #{i}" for i in kept) + ".")
    items = correct_layout(state, proposal)
    # replacements keep position, clear size overrides, and re-attach to the wall they stood against
    for r in proposal.replace:
        item = next((i for i in items if i.id == r.id), None)
        spec = resolve_catalog_entry(r.kind)
        if item is None or spec is None:
            continue
        before_gap = wall_gaps(room, item)
        wall = min(before_gap, key=before_gap.get)
        new = item.model_copy(update={
            "catalog_id": r.kind if r.kind in CATALOG else None, "kind": spec.get("category", item.kind),
            "width": None, "depth": None, "height": None, "price": None, "name": None, "render": None})
        others = [i for i in items if i.id != r.id]
        if before_gap[wall] <= .1:
            new = place_on_wall(room, others, new, [wall]) or new
        items = [new if i.id == r.id else i for i in items]
    next_id = max(original, default=0) + 1
    ops = [(next_id + n, a) for n, a in enumerate(proposal.add)] + [(m.id, m) for m in proposal.move]
    explicit = set()
    for sid, op in sorted(ops, key=lambda pair: pair[1].relation != "against_wall"):
        if op.relation == "none" and op.wall == "none":
            continue
        relation = op.relation if op.relation != "none" else "against_wall"
        target_id = op.target_id
        wanted = TARGET_KINDS.get(relation)
        if wanted:
            target = next((i for i in items if i.id == target_id), None)
            coffee = target is not None and (target.catalog_id or "").startswith("table-coffee")
            if target is None or target.kind not in wanted or (relation == "seat_at" and coffee):
                # model named a missing/wrong target (or "sit at" a coffee table): use the natural grouping
                subject = next((i for i in items if i.id == sid), None)
                inferred = infer_relation(items, subject) if subject else None
                if inferred and (inferred[0] == relation or (relation == "seat_at" and inferred[0] == "next_to")):
                    relation, target_id = inferred
        new = apply_relation(room, items, sid, relation, target_id, op.wall)
        explicit.add(sid)
        if new is None:
            target = next((i for i in items if i.id == target_id), None)
            words = {"seat_at": "at", "beside_bed": "beside", "next_to": "next to", "in_front_of": "in front of",
                     "sofa_faces": "facing"}.get(relation, relation.replace("_", " "))
            what = (f"against the {op.wall} wall" if op.wall in WALLS else "against a wall") \
                if relation == "against_wall" else f"{words} the {target.kind if target else 'target'} #{target_id}"
            kind = next((i.kind for i in items if i.id == sid), "piece")
            notes.append(f"Could not place the {kind} #{sid} {what}: there is not enough free space there.")
            continue
        items = [new if i.id == sid else i for i in items]
    # default functional grouping for pieces the model added/moved without naming a relationship
    intent_grouping = (bool(re.search(r"desk|table|fac|front|beside|next to|near|group", lower))
                       and not TURN_REQUEST.search(lower))
    for sid, op in ops:
        subject = next((i for i in items if i.id == sid), None)
        if subject is None or sid in explicit:
            continue
        if sid not in original or intent_grouping:
            rel = infer_relation(items, subject)
            new = apply_relation(room, items, sid, *rel) if rel else None
            if new is not None:
                items = [new if i.id == sid else i for i in items]
    # Followers: a chair at a desk, nightstand at a bed or coffee table at a sofa goes with its anchor
    # when the anchor was moved/rotated/replaced (the user asked to move the desk, not to orphan its chair).
    followed = set()
    if not scope.arrange:
        model_moved = {m.id for m in proposal.move}
        for fid, rel, aid in attached_followers(state.items):
            now = {i.id: i for i in items}
            anchor, follower = now.get(aid), now.get(fid)
            if (anchor is None or follower is None or fid in model_moved or fid in scope.keep
                    or (original[fid].locked and fid not in scope.changeable)
                    or (anchor.x, anchor.z, anchor.yaw, anchor.catalog_id)
                    == (original[aid].x, original[aid].z, original[aid].yaw, original[aid].catalog_id)
                    or relation_holds(follower, anchor, rel)):
                continue
            new = apply_relation(room, items, fid, rel, aid)
            if new is not None:
                items = [new if i.id == fid else i for i in items]
                followed.add(fid)
                notes.append(f"The {follower.kind} #{fid} moved with the {anchor.kind} #{aid} so they still work together.")
    referenced = {m.id for m in proposal.move} | {r.id for r in proposal.replace} | set(proposal.remove) | followed
    fixed_ids = set(original) - scope.changeable - followed       # outside the request scope
    if scope.arrange and (items or initial):
        only = {i.id for i in items if i.id not in original} if initial else None
        prefs = {sid: op.wall for sid, op in ops if op.wall in WALLS}
        arranged, _ = resolve_conflicts(room, arrange(room, items, fixed_ids, prefs, only), fixed_ids)
        plain, _ = resolve_conflicts(room, items, fixed_ids)
        if conflicts(room, arranged) <= conflicts(room, plain):
            items = arranged
        else:
            notes.append("Wall alignment would have added conflicts, so the previous positions were kept.")
        protected = fixed_ids
    else:
        protected = {i for i in original if i not in referenced} | fixed_ids
    items, unresolved = resolve_conflicts(room, items, protected)
    if fixed_ids:
        # safety net: pieces outside the request scope end exactly where they started
        items = [original[i.id] if i.id in fixed_ids and i.id in original else i for i in items]
        unresolved = layout_issues(room, items)["count"]
    before_n = layout_issues(room, state.items)["count"]
    after_n = layout_issues(room, items)["count"]
    if state.items and not proposal.add and after_n > before_n:
        alt, _ = resolve_conflicts(room, list(state.items), fixed_ids)
        alt_n = layout_issues(room, alt)["count"]
        items, unresolved = (alt, alt_n) if alt_n < before_n else (list(state.items), before_n)
        notes.append(f"The proposed arrangement would have increased conflicts from {before_n} to {after_n}; "
                     "the original (or a better-separated) arrangement was kept instead.")
    return items, unresolved, notes, proposal


CLAIM_KINDS = ("bed", "desk", "chair", "dresser", "sofa", "nightstand", "bookshelf", "wardrobe",
               "tv stand", "floor lamp")      # unambiguous furniture words only


def in_centre(room, item):
    """True if the footprint reaches into the middle third of the room in both directions."""
    left, top, right, bottom = footprint(item)
    return (right > room.width / 3 and left < 2 * room.width / 3
            and bottom > room.depth / 3 and top < 2 * room.depth / 3)


def measured_room_facts(room, items):
    """Python-measured facts shown with an answer to a question (the model's prose is not trusted for
    positions): floor use, how much of the centre third is covered, free-standing pieces, conflicts, cost."""
    area = room.width * room.depth
    used = sum(item_spec(i)["width"] * item_spec(i)["depth"] for i in items)
    x0, x1, z0, z1 = room.width / 3, 2 * room.width / 3, room.depth / 3, 2 * room.depth / 3
    covered = sum(max(0, min(r, x1) - max(l, x0)) * max(0, min(b, z1) - max(t, z0))
                  for l, t, r, b in map(footprint, items))
    free = [f"{i.kind} #{i.id}" for i in items if min(wall_gaps(room, i).values()) > .12]
    return (f" [Python-measured facts: {len(items)} pieces cover {used:.1f} of {area:.1f} m2 ({used / area:.0%}); "
            f"the centre third of the floor is {min(covered / ((x1 - x0) * (z1 - z0)), 1):.0%} covered; "
            f"not against a wall: {', '.join(free) or 'none'}; {layout_issues(room, items)['count']} conflict(s); "
            f"cost ${cost(items):g} of the ${room.budget} budget.]")


def prune_claims(text, added, removed, moved, replaced, present_kinds=None, room=None, items=None):
    """Drop model sentences that claim an operation the measured result does not contain, mention
    furniture that is not in the room (and was not named in the request), or make a placement claim
    ("against the north wall", "against the walls", "in the centre") the accepted footprints contradict.
    Suggestions ("consider ...") are kept.  This is a lexical check, not full semantic verification."""
    kept, dropped = [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        low = sentence.lower()
        contradicted = (
            (not added and re.search(r"\b(added|adds|adding|new)\b", low))
            or (not removed and re.search(r"\b(removed|removes|deleted)\b", low))
            or (not moved and re.search(r"\b(moved|moves|rearranged|repositioned|relocated|shifted|slid)\b", low))
            or (not replaced and re.search(r"\b(replaced|swapped|upgraded)\b", low)))
        if present_kinds is not None and not contradicted:
            contradicted = any(re.search(rf"\b{re.escape(k)}s?\b", low) and k not in present_kinds
                               for k in CLAIM_KINDS)
        if room is not None and items is not None and not contradicted:
            walls = set(re.findall(r"\b(north|south|east|west)\s+walls?\b", low))
            any_wall = re.search(r"\b(?:against|along|on|up against) (?:the |a )?walls?\b", low)
            centre = re.search(r"\b(?:in|at|into|through|across) the (?:center|centre|middle)\b", low)
            kinds = {kind for kind in CLAIM_KINDS if re.search(rf"\b{re.escape(kind)}s?\b", low)}
            advice = re.search(r"\b(consider|recommend|suggest|could|should|might|may|try|would)\b", low)
            negated = re.search(r"\b(not|never|isn't|aren't|wasn't|weren't|no)\b", low)
            if kinds and not advice and not negated:
                for kind in kinds:
                    matching = [item for item in items if item.kind == kind]
                    if not matching:
                        continue
                    # every piece of the kind must be within 0.12 m of the claimed (or any) wall
                    if walls and not all(any(wall_gaps(room, i)[w] <= .12 for w in walls) for i in matching):
                        contradicted = True
                    elif not walls and any_wall and not all(min(wall_gaps(room, i).values()) <= .12 for i in matching):
                        contradicted = True
                    elif centre and not any(in_centre(room, i) for i in matching):
                        contradicted = True
                    if contradicted:
                        break
        if contradicted:
            dropped += 1
        elif sentence:
            kept.append(sentence)
    return " ".join(kept), dropped


def measured_summary(state, items, notes, dropped):
    """Python-measured line appended to the model's explanation (added/removed/moved/rotated/
    replaced counts, conflicts and cost before → after)."""
    before = {i.id: i for i in state.items}
    added = [i for i in items if i.id not in before]
    removed = [i for i in before.values() if i.id not in {j.id for j in items}]
    moved = [i for i in items if i.id in before and (i.x, i.z) != (before[i.id].x, before[i.id].z)]
    rotated = [i for i in items if i.id in before and i.yaw != before[i.id].yaw]
    changed_spec = [i for i in items if i.id in before and (i.catalog_id != before[i.id].catalog_id)]
    c0, c1 = layout_issues(state.room, state.items)["count"], layout_issues(state.room, items)["count"]
    text = (f" [Python-measured: {len(added)} added, {len(removed)} removed, {len(moved)} moved, "
            f"{len(rotated)} rotated, {len(changed_spec)} replaced/resized; conflicts {c0} -> {c1}; "
            f"cost ${cost(state.items):g} -> ${cost(items):g}.")
    if dropped:
        text += f" {dropped} model sentence(s) unsupported by the accepted changes or layout were omitted."
    return text + "]", added, removed, moved, changed_spec


def design(state, instruction, initial=False, rearrange=True):
    """The AI pipeline for generation (initial=True), questionnaire changes (rearrange=False) and
    natural-language revisions: model proposal → requirement recovery/exclusion → operation
    normalization, relationship and wall solving, conflict resolution (build_items) → smaller
    variants if a new design still collides → strict budget → validation.  One retry with feedback;
    every failure returns a specific HTTP error and leaves the saved design unchanged."""
    feedback = ""
    for _ in range(2):
        try:
            proposal, model = ask_model(state, instruction, feedback)
            proposal, unresolved_categories = fulfill_explicit_additions(state, instruction, proposal)
            enforce = initial or not rearrange          # generation and questionnaire changes
            proposal, recovered = ensure_requirements(state, proposal, instruction, enforce)
            for category in unresolved_categories:
                cheapest = min((i for i, e in CATALOG.items() if e["category"] == category),
                               key=lambda i: CATALOG[i]["price"])
                proposal = proposal.model_copy(update={"add": [
                    *proposal.add, Addition(kind=cheapest, x=state.room.width / 2,
                                            z=state.room.depth / 2, yaw=0)]})
            items, unresolved_conflicts, notes, proposal = build_items(state, proposal, instruction, initial, rearrange)
            if enforce and unresolved_conflicts:
                items, unresolved_conflicts, size_notes = downsize_conflicted(state, items)
                notes = size_notes + notes
            items, budget_notes = fit_strict_budget(state, items)
            notes = [f"The model omitted required {', '.join(recovered)}; Python added the cheapest suitable variant."] * bool(recovered) + budget_notes + notes
            structural = set(structural_violations(state.room, items))
            errors = [e for e in violations(state.room, items) if e not in structural]
            if not enforce:
                # Revisions: questionnaire counts are advisory (the user may have edited manually);
                # only a strict budget that the AI itself would exceed is enforced.
                errors = [e for e in errors if e.startswith("Estimated cost") and cost(items) > cost(state.items)]
            if initial and not items:
                errors.append("Generate at least one furniture item.")
            if errors:
                raise ValueError(" ".join(errors))
        except ValidationError:
            feedback = "SCHEMA: the model's reply did not match the required JSON structure."
        except ValueError as error:
            feedback = str(error)
        except HTTPError as error:
            body = ""
            try:
                body = error.read().decode(errors="replace")[:300]
            except Exception:
                pass
            if error.code == 400 and ("context" in body.lower() or "exceed" in body.lower()):
                raise HTTPException(502, "The request exceeded the model's context window. Try a shorter request "
                                         "or fewer pieces; your saved design is unchanged.")
            if error.code == 503:
                raise HTTPException(503, "The model server is still loading. Wait a moment and try again; "
                                         "your saved design is unchanged.")
            raise HTTPException(502, f"The model server returned HTTP {error.code}. Your saved design is unchanged.")
        except TimeoutError:
            raise HTTPException(504, "The model took too long to answer. Your saved design is unchanged.")
        except URLError as error:
            if isinstance(getattr(error, "reason", None), TimeoutError):
                raise HTTPException(504, "The model took too long to answer. Your saved design is unchanged.")
            raise HTTPException(502, "The local model did not respond. Start it with the README command "
                                     "(port 1234); your saved design is unchanged.")
        except (ConnectionError, http.client.HTTPException):
            raise HTTPException(502, "The model server closed the connection without answering (it may have "
                                     "stopped or run out of memory). Check it with scripts/status.sh and restart "
                                     "it with scripts/start-model-7b.sh; your saved design is unchanged.")
        except (KeyError, IndexError):
            raise HTTPException(502, "The model server sent an unexpected reply. Your saved design is unchanged.")
        else:
            candidate = state.model_copy(update={"items": items, "model": model})
            if initial:
                options = optional_kinds(candidate)
                if options:
                    completion_request = (
                        "Complete the required room design by adding one or two practical "
                        "optional pieces. Choose only from these currently affordable, "
                        f"placeable, preference-compatible types: {', '.join(options)}. "
                        "Base the choice on the room purpose, occupants and style. Keep all "
                        "current furniture unchanged, and put every chosen piece in add."
                    )
                    try:
                        completion, _ = ask_model(candidate, completion_request)
                        if completion.move or completion.remove:
                            raise ValueError("The completion proposal moved or removed existing furniture.")
                        # only the offered optional categories, at most two (never required/excluded ones)
                        completion = completion.model_copy(update={"add": [
                            a for a in completion.add if category_of(a.kind) in options][:2]})
                        completed, left, more_notes, completion = build_items(
                            candidate, completion, completion_request, False)
                        if not completion.add or len(completed) <= len(candidate.items) or left > unresolved_conflicts:
                            raise ValueError("The optional furniture proposal did not produce a valid addition.")
                        candidate = candidate.model_copy(update={"items": completed})
                        proposal = proposal.model_copy(update={
                            "recommendation": proposal.recommendation + " " + completion.recommendation})
                        notes += more_notes
                        items = completed
                        unresolved_conflicts = left
                    except (ValidationError, ValueError, HTTPError, URLError, TimeoutError, KeyError, IndexError,
                            ConnectionError, http.client.HTTPException):
                        pass      # the optional extras are a bonus; the required design is already valid
            summary, added, removed, moved, replaced = measured_summary(state, items, notes, 0)
            present = {i.kind for i in items} | {k for k in CLAIM_KINDS if re.search(rf"\b{re.escape(k)}", instruction.lower())}
            # a first design is all "added"; movement claims are about placement, not edits
            prose, dropped = prune_claims(proposal.recommendation, added, removed,
                                          True if initial else moved, replaced, present, state.room, items)
            summary, *_ = measured_summary(state, items, notes, dropped)
            if not initial and advice_only_request(instruction):
                summary = measured_room_facts(state.room, items) + (
                    f" [{dropped} model sentence(s) contradicted by the measured layout were omitted.]" if dropped else "")
            changed_ids = {i.id for i in added} | {i.id for i in moved} | {i.id for i in replaced}
            extra = relationship_lines(state.room, items, changed_ids)[:8] + notes
            candidate = candidate.model_copy(update={
                "recommendation": ((prose or "The model's explanation described changes that did not happen and was omitted.")
                                   + summary)[:1500]})
            payload = store(candidate, state, extra)
            pre, post = layout_issues(state.room, state.items), layout_issues(state.room, items)
            old_only = (not initial and unresolved_conflicts and all(pair in pre["overlaps"] for pair in post["overlaps"])
                        and set(post["outside"]) <= set(pre["outside"]) and set(post["too_tall"]) <= set(pre["too_tall"]))
            if old_only:
                # the request was carried out; the remaining conflicts were already there between
                # pieces outside its scope, so do not call this request a partial failure
                pieces = sorted({i for pair in post["overlaps"] for i in pair} | set(post["outside"]) | set(post["too_tall"]))
                payload["notice"] = (" ".join(notes[:1]) + " " if notes else "") + (
                    f"{unresolved_conflicts} conflict(s) that were already there remain between pieces this request "
                    f"did not mention (#{', #'.join(map(str, pieces))}); ask the AI to organize the room to fix them.")
                payload["outcome"] = "ok"
            elif unresolved_conflicts:
                payload["notice"] = (f"Partial result: saved, but {unresolved_conflicts} physical conflict(s) "
                                     "could not be separated in this space (red outlines). No furniture was "
                                     "removed. Try a larger room, smaller variants or remove a piece.")
                payload["outcome"] = "partial"
            elif notes:
                payload["notice"] = " ".join(notes[:2])
                payload["outcome"] = "partial" if any("could not" in n.lower() for n in notes) else "ok"
            elif not initial and rearrange and not (added or removed or moved or replaced) and \
                    all(i in state.items for i in items):
                # an edit request that changed nothing must say so instead of looking like a success
                payload["notice"] = ("No furniture was changed for this request: the model did not propose a change "
                                     "Python could apply. Its reply is shown below. Try naming the piece and the "
                                     "change, e.g. \"move the desk against the north wall\".")
                payload["outcome"] = "unchanged"
            return payload
    if feedback.startswith("SCHEMA"):
        raise HTTPException(422, "The model could not produce a valid layout: it returned invalid structured "
                                 "output twice. Your saved design is unchanged; try again or simplify the request.")
    raise HTTPException(422, f"The model could not produce a valid layout: {feedback} Your saved design is unchanged.")


@app.post("/api/generate")
def generate(request: Setup):
    state = current(request.revision)
    if state.items:
        raise HTTPException(409, "This room already has furniture. Use Revise layout.")
    state = state.model_copy(update={"room": request.room})
    check_feasibility(state)
    return design(state, "Generate an initial layout from the questionnaire.", initial=True)


@app.post("/api/revise")
def revise(request: Revision):
    state = current(request.revision)
    if not state.items:
        raise HTTPException(422, "Generate a layout first.")
    if not request.instruction.strip():
        raise HTTPException(422, "Enter a change to request.")
    return design(state, request.instruction.strip())
