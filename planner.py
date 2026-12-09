"""Room data, validation, and versioned SQLite storage."""
from collections import Counter
from contextlib import closing
from itertools import combinations
from math import ceil, floor, hypot
from pathlib import Path
import os
import sqlite3
from typing import Annotated, Literal
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator

def custom_catalog_path():
    """Owned/custom furniture file: PLANNER_CUSTOM_CATALOG if set (scripts/start-app.sh and the tests
    point it into their temporary folder so they never read or pollute the user's file), otherwise
    static/custom_catalog.json."""
    override = os.environ.get("PLANNER_CUSTOM_CATALOG")
    if override:
        return Path(override)
    return Path(__file__).with_name("static") / "custom_catalog.json"


def load_catalog():
    catalog_path = Path(__file__).with_name("static") / "catalog.json"
    entries = json.loads(catalog_path.read_text())
    custom_path = custom_catalog_path()
    if custom_path.exists():
        entries.extend(json.loads(custom_path.read_text()))
    return {entry["id"]: entry for entry in entries}


CATALOG = load_catalog()
LEGACY_CATALOG = {
    "bed": {"width": 1, "depth": 2, "height": .55, "price": 270, "color": "#647fac", "render": "bed"},
    "desk": {"width": 1.2, "depth": .6, "height": .75, "price": 140, "color": "#bd8658", "render": "desk"},
    "chair": {"width": .5, "depth": .5, "height": .85, "price": 65, "color": "#758e73", "render": "chair"},
    "dresser": {"width": .9, "depth": .45, "height": 1, "price": 175, "color": "#b19b83", "render": "dresser"},
    "sofa": {"width": 1.8, "depth": .85, "height": .8, "price": 320, "color": "#a4828f", "render": "sofa"},
    "table": {"width": .8, "depth": .6, "height": .45, "price": 80, "color": "#cfaa67", "render": "table"},
}
Kind = str
GENERIC_SPEC = {"width": .8, "depth": .6, "height": .75, "price": 0, "color": "#9aa39c", "render": "generic"}
MAX_ITEMS = 40
Yaw = Literal[0, 90, 180, 270]
ShortText = Annotated[str, Field(max_length=250)]


class Data(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Preference(Data):
    kind: Kind
    count: int = Field(ge=0, le=8, strict=True)
    strict: bool


class Room(Data):
    width: float = Field(default=5, ge=1, le=20)
    depth: float = Field(default=4, ge=1, le=20)
    height: float = Field(default=2.7, ge=2.0, le=6.0)
    purpose: ShortText = "Bedroom"
    occupants: ShortText = "One person"
    style: ShortText = "Simple and cozy"
    budget: int = Field(default=600, ge=0, le=100000, strict=True)
    strict_budget: bool = False
    preferences: list[Preference] = Field(
        default_factory=lambda: [Preference(kind="bed", count=1, strict=True)],
        max_length=24,     # one entry per catalog category at most
    )


class Position(Data):
    x: float = Field(ge=0, le=20)
    z: float = Field(ge=0, le=20)
    yaw: Yaw


class Item(Position):
    """A placed piece: x/z are its centre in metres, yaw ∈ {0, 90, 180, 270}; the front is local −z
    (yaw 0 faces the window wall).  Optional width/depth/height/price/name override the catalog."""
    id: int
    kind: Kind = ""
    catalog_id: str | None = None
    width: float | None = Field(default=None, gt=0, le=20)
    depth: float | None = Field(default=None, gt=0, le=20)
    height: float | None = Field(default=None, gt=0, le=6)
    price: float | None = Field(default=None, ge=0, le=100000)
    name: str | None = None
    render: str | None = None
    locked: bool = False
    manually_edited: bool = False

    @model_validator(mode="after")
    def migrate_legacy(self):
        if self.catalog_id:
            spec = CATALOG.get(self.catalog_id)
            if spec is None:
                # Custom catalog entry no longer available: keep the piece using its own
                # stored properties instead of making the saved design unloadable.
                self.kind = self.kind or "generic"
            elif not self.kind:
                self.kind = spec["category"]
        elif self.kind:
            spec = LEGACY_CATALOG.get(self.kind)
            categories = {entry["category"] for entry in CATALOG.values()}
            if spec is None and self.kind not in categories:
                pass  # unknown kind is tolerated; item_spec falls back to a generic box
        return self


class State(Data):
    revision: int = 0
    room: Room = Field(default_factory=Room)
    items: list[Item] = Field(default_factory=list)
    recommendation: str = ""
    model: str = ""
    verified_changes: list[str] = Field(default_factory=list, max_length=64)


def item_spec(item):
    if item.catalog_id and item.catalog_id in CATALOG:
        spec = CATALOG[item.catalog_id].copy()
    else:
        spec = LEGACY_CATALOG.get(item.kind)
        if spec is None:
            spec = resolve_catalog_entry(item.kind)
        spec = (spec or GENERIC_SPEC).copy()
    if item.width is not None:
        spec["width"] = item.width
    if item.depth is not None:
        spec["depth"] = item.depth
    if item.height is not None:
        spec["height"] = item.height
    if item.price is not None:
        spec["price"] = item.price
    if item.render:
        spec["render"] = item.render
    if item.name:
        spec["name"] = item.name
    return spec


def cost(items):
    return round(sum(item_spec(item)["price"] for item in items), 2)


def facts(room, items):
    counts = Counter(item.kind for item in items)
    total = cost(items)
    window_x = room.width / 2
    window_half_width = min(1.5, room.width * .55) / 2
    pieces = [
        {
            "id": item.id,
            "kind": item.kind,
            "x": item.x,
            "z": item.z,
            "yaw": item.yaw,
            "locked": item.locked,
            "manually_edited": item.manually_edited,
            "catalog_id": item.catalog_id,
            "name": item.name or item_spec(item).get("name") or item.kind,
            "width": item_spec(item)["depth"] if item.yaw in (90, 270) else item_spec(item)["width"],
            "depth": item_spec(item)["width"] if item.yaw in (90, 270) else item_spec(item)["depth"],
            "height": item_spec(item)["height"],
            "price": item_spec(item)["price"],
            "window_distance": round(hypot(max(abs(item.x - window_x) - window_half_width, 0), item.z), 2),
        }
        for item in items
    ]
    return {
        "counts": dict(counts),
        "cost_breakdown": {
            kind: {
                "count": count,
                "unit_price": round(sum(
                    item_spec(item)["price"] for item in items if item.kind == kind
                ) / count, 2),
                "subtotal": round(sum(
                    item_spec(item)["price"] for item in items if item.kind == kind
                ), 2),
            }
            for kind, count in sorted(counts.items())
        },
        "total": total,
        "remaining_budget": room.budget - total,
        "locked_count": sum(item.locked for item in items),
        "room_area": round(room.width * room.depth, 2),
        "room_height": room.height,
        "issues": layout_issues(room, items),
        "occupied_footprint_area": round(sum(
            item_spec(item)["width"] * item_spec(item)["depth"] for item in items
        ), 2),
        "pieces": pieces,
    }


def footprint(item):
    """Floor rectangle (x0, z0, x1, z1) in metres. Coordinates are measured from the room corner
    (0, 0): x along the width, z along the depth (the window wall is z = 0). Items rotate in 90°
    steps, so a 90/270 yaw simply swaps width and depth."""
    spec = item_spec(item)
    width, depth = spec["width"], spec["depth"]
    if item.yaw in (90, 270):
        width, depth = depth, width
    return (item.x - width / 2, item.z - depth / 2,
            item.x + width / 2, item.z + depth / 2)


def structural_violations(room, items):
    errors = []
    tolerance = 1e-8
    bounds = [(item.id, footprint(item)) for item in items]
    if len(items) > MAX_ITEMS:
        errors.append(f"Use at most {MAX_ITEMS} furniture pieces.")
    for item_id, (left, back, right, front) in bounds:
        if (min(left, back) < -tolerance or right > room.width + tolerance
                or front > room.depth + tolerance):
            errors.append(f"Item {item_id} extends outside the room.")
        item = next(entry for entry in items if entry.id == item_id)
        if item_spec(item)["height"] > room.height + tolerance:
            errors.append(f"Item {item_id} is taller than the room.")
    for (a_id, a), (b_id, b) in combinations(bounds, 2):
        x_overlap = min(a[2], b[2]) - max(a[0], b[0])
        z_overlap = min(a[3], b[3]) - max(a[1], b[1])
        if min(x_overlap, z_overlap) > tolerance:
            errors.append(f"Items {a_id} and {b_id} overlap.")
    return errors


def layout_issues(room, items):
    """Physical warnings for the editor: overlaps, boundary and height conflicts.
    These never block manual editing; they are shown to the user as warnings."""
    tolerance = 1e-8
    bounds = {item.id: footprint(item) for item in items}
    by_id = {item.id: item for item in items}
    outside, tall, overlaps = [], [], []
    for item_id, (left, back, right, front) in bounds.items():
        if min(left, back) < -tolerance or right > room.width + tolerance or front > room.depth + tolerance:
            outside.append(item_id)
        if item_spec(by_id[item_id])["height"] > room.height + tolerance:
            tall.append(item_id)
    for (a_id, a), (b_id, b) in combinations(bounds.items(), 2):
        if min(min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])) > tolerance:
            overlaps.append([a_id, b_id])
    return {"overlaps": overlaps, "outside": outside, "too_tall": tall,
            "count": len(overlaps) + len(outside) + len(tall)}


def violations(room, items, require_items=True):
    errors = structural_violations(room, items)
    tolerance = 1e-8
    total = cost(items)
    if room.strict_budget and total > room.budget:
        errors.append(f"Estimated cost ${total} exceeds the ${room.budget} budget.")
    counts = Counter(item.kind for item in items)
    seen = set()
    for preference in room.preferences:
        kind = preference.kind
        if kind in seen:
            errors.append(f"Set only one preference for {kind}.")
        seen.add(kind)
        if preference.strict:
            if not preference.count and counts[kind]:
                errors.append(f"Remove unwanted {kind} furniture.")
            elif require_items and counts[kind] < preference.count:
                errors.append(f"Include at least {preference.count} {kind} item(s).")
    return errors


def _axis_centers(room_size, furniture_size):
    low = furniture_size / 2
    high = room_size - low
    if low > high:
        return []
    centers = {round(low, 2), round(high, 2), round(min(high, max(low, room_size / 2)), 2)}
    first = ceil(low * 4 - 1e-8)
    last = floor(high * 4 + 1e-8)
    centers.update(index / 4 for index in range(first, last + 1))
    return centers


def footprint_gap(first, second):
    a = footprint(first)
    b = footprint(second)
    x_gap = max(a[0] - b[2], b[0] - a[2], 0)
    z_gap = max(a[1] - b[3], b[1] - a[3], 0)
    return hypot(x_gap, z_gap)


def item_fits(room, others, item, clearance=0.0):
    """True if only this item is inside the room and clear of the others."""
    left, back, right, front = footprint(item)
    tol = 1e-8
    if left < -tol or back < -tol or right > room.width + tol or front > room.depth + tol:
        return False
    if item_spec(item)["height"] > room.height + tol:
        return False
    return all(footprint_gap(item, other) + 1e-8 >= clearance and not _overlaps(item, other)
               for other in others)


def _overlaps(first, second):
    """True when two footprints share positive area; touching edges (gap 0) is allowed."""
    a, b = footprint(first), footprint(second)
    return min(min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])) > 1e-8


def resolve_catalog_entry(kind_or_id):
    if kind_or_id in CATALOG:
        return CATALOG[kind_or_id]
    if kind_or_id in LEGACY_CATALOG:
        return LEGACY_CATALOG[kind_or_id]
    matches = [entry for entry in CATALOG.values() if entry["category"] == kind_or_id]
    return matches[0] if matches else LEGACY_CATALOG.get(kind_or_id)


def placement_candidates(room, items, kind, origin=None, limit=8, preferred_yaw=None,
                         min_clearance=0, extra=None):
    """Placement search: every grid centre where the piece fits inside the room (both quarter
    orientations, or all four starting at preferred_yaw), ordered by distance to ``origin``; returns
    up to ``limit`` positions that keep ``min_clearance`` metres from other pieces.  Falls back to
    zero clearance when nothing fits with clearance."""
    if limit < 1:
        return []
    spec = resolve_catalog_entry(kind)
    if not spec:
        return []
    spec = {**spec, **{k: v for k, v in (extra or {}).items() if k in ("width", "depth", "height") and v}}
    catalog_id = kind if kind in CATALOG else None
    item_kind = spec.get("category", kind)
    target_x, target_z = origin or (room.width / 2, room.depth / 2)
    candidates = []
    yaws = (0, 90) if preferred_yaw is None else tuple(
        (preferred_yaw + offset) % 360 for offset in (0, 90, 180, 270)
    )
    for yaw_rank, yaw in enumerate(yaws):
        width = spec["depth"] if yaw in (90, 270) else spec["width"]
        depth = spec["width"] if yaw in (90, 270) else spec["depth"]
        for z in _axis_centers(room.depth, depth):
            for x in _axis_centers(room.width, width):
                candidates.append((hypot(x - target_x, z - target_z), yaw_rank, yaw, x, z))

    positions = []
    seen = set()
    for _, _, yaw, x, z in sorted(candidates):
        key = (round(x, 2), round(z, 2), yaw)
        if key in seen:
            continue
        seen.add(key)
        item = Item(id=max((other.id for other in items), default=0) + 1,
                    kind=item_kind, catalog_id=catalog_id,
                    x=key[0], z=key[1], yaw=yaw, **(extra or {}))
        if item_fits(room, items, item, min_clearance):
            positions.append({"x": item.x, "z": item.z, "yaw": item.yaw})
            if len(positions) >= limit:
                break
    if not positions and min_clearance > 0:
        return placement_candidates(room, items, kind, origin, limit, preferred_yaw, 0, extra)
    return positions


def fallback_position(room, items, kind_or_spec_item):
    """Position for an item when no collision-free spot exists: a staggered spot near
    the room center, clamped inside the room where it fits. Overlap is allowed."""
    spec = item_spec(kind_or_spec_item)
    width, depth = spec["width"], spec["depth"]
    n = len(items)
    cx = room.width / 2 + ((n % 5) - 2) * .25
    cz = room.depth / 2 + ((n // 5 % 5) - 2) * .25
    cx = min(max(cx, width / 2), max(width / 2, room.width - width / 2))
    cz = min(max(cz, depth / 2), max(depth / 2, room.depth - depth / 2))
    return {"x": round(min(cx, 20), 2), "z": round(min(cz, 20), 2), "yaw": 0}


def resolve_conflicts(room, items, protected=()):
    """Deterministically separate overlapping/out-of-bounds furniture without ever
    deleting a piece. Pieces in ``protected`` move only as a last resort. Returns
    (items, unresolved_issue_count)."""
    items = list(items)

    def conflicted_ids(current):
        issues = layout_issues(room, current)
        ids = set(issues["outside"])
        for a, b in issues["overlaps"]:
            ids.update((a, b))
        return ids, issues

    def try_place(current, item, clearance):
        others = [o for o in current if o.id != item.id]
        spec = item_spec(item)
        for yaw_pref in (item.yaw,):
            found = placement_candidates(
                room, others, item.catalog_id or item.kind, origin=(item.x, item.z), limit=1,
                preferred_yaw=yaw_pref, min_clearance=clearance,
                extra={"width": spec["width"], "depth": spec["depth"], "height": spec["height"]},
            )
            if found:
                return item.model_copy(update=found[0])
        return None

    for clearance in (.5, .25, 0):
        for _ in range(len(items) + 1):
            ids, _issues = conflicted_ids(items)
            if not ids:
                break
            movable = [i for i in items if i.id in ids and i.id not in protected] or \
                      [i for i in items if i.id in ids]
            # move the largest conflicted piece first: it is the hardest to place
            movable.sort(key=lambda i: -(item_spec(i)["width"] * item_spec(i)["depth"]))
            progressed = False
            for item in movable:
                moved = try_place(items, item, clearance)
                if moved is not None:
                    items = [moved if o.id == item.id else o for o in items]
                    progressed = True
                    break
            if not progressed:
                break
        if not conflicted_ids(items)[0]:
            break
    # last resort: greedy repack of every non-protected piece, largest first
    ids, issues = conflicted_ids(items)
    if ids:
        fixed = [i for i in items if i.id in protected and i.id not in ids]
        repack = sorted((i for i in items if i not in fixed),
                        key=lambda i: -(item_spec(i)["width"] * item_spec(i)["depth"]))
        placed = list(fixed)
        for item in repack:
            moved = None
            for clearance in (.4, .15, 0):
                spec = item_spec(item)
                found = placement_candidates(
                    room, placed, item.catalog_id or item.kind, origin=(item.x, item.z), limit=1,
                    preferred_yaw=item.yaw, min_clearance=clearance,
                    extra={"width": spec["width"], "depth": spec["depth"], "height": spec["height"]})
                if found:
                    moved = item.model_copy(update=found[0])
                    break
            placed.append(moved or item)
        order = {i.id: n for n, i in enumerate(items)}
        candidate = sorted(placed, key=lambda i: order[i.id])
        if layout_issues(room, candidate)["count"] <= layout_issues(room, items)["count"]:
            items = candidate
    return items, layout_issues(room, items)["count"]


def summarize_changes(previous, current):
    old_items = {item.id: item for item in previous.items}
    new_items = {item.id: item for item in current.items}
    lines = []
    for item_id in sorted(new_items.keys() - old_items.keys()):
        item = new_items[item_id]
        lines.append(f"Added {item.kind} #{item.id} at x={item.x:.2f} m, z={item.z:.2f} m.")
    for item_id in sorted(old_items.keys() - new_items.keys()):
        item = old_items[item_id]
        lines.append(f"Removed {item.kind} #{item.id}.")
    preserved = []
    for item_id in sorted(old_items.keys() & new_items.keys()):
        before, after = old_items[item_id], new_items[item_id]
        if (before.x, before.z) != (after.x, after.z):
            lines.append(
                f"Moved {after.kind} #{item_id} from ({before.x:.2f}, {before.z:.2f}) m "
                f"to ({after.x:.2f}, {after.z:.2f}) m."
            )
        if before.yaw != after.yaw:
            lines.append(f"Rotated {after.kind} #{item_id} from {before.yaw}° to {after.yaw}°.")
        if before.catalog_id != after.catalog_id or (
                item_spec(before)["width"], item_spec(before)["depth"]) != (item_spec(after)["width"], item_spec(after)["depth"]):
            lines.append(
                f"Replaced/resized {after.kind} #{item_id}: {item_spec(before).get('name', before.kind)} "
                f"({item_spec(before)['width']:g}x{item_spec(before)['depth']:g} m) -> "
                f"{item_spec(after).get('name', after.kind)} ({item_spec(after)['width']:g}x{item_spec(after)['depth']:g} m).")
        if before.locked != after.locked:
            lines.append(f"{'Locked' if after.locked else 'Unlocked'} {after.kind} #{item_id}.")
        if before.locked and after.locked and (before.x, before.z, before.yaw) == (
            after.x, after.z, after.yaw
        ):
            preserved.append(f"{after.kind} #{item_id}")
    if preserved:
        lines.append(f"Preserved locked furniture: {', '.join(preserved)}.")
    if previous.room != current.room and not lines:
        lines.append("Updated room settings; furniture positions did not change.")
    return lines or ["No furniture or room settings changed."]


class StaleRevision(Exception):
    """Raised when a save is based on an older snapshot than the latest one (another tab/request won)."""
    pass


def database():
    path = os.environ.get("PLANNER_DB", str(Path(__file__).with_name("planner.sqlite3")))
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE IF NOT EXISTS layouts (revision INTEGER PRIMARY KEY, state TEXT)")
    return connection


def latest(connection):
    row = connection.execute("SELECT state FROM layouts ORDER BY revision DESC LIMIT 1").fetchone()
    return State.model_validate_json(row[0]) if row else State()


def load():
    with closing(database()) as connection:
        return latest(connection)


def save(candidate):
    """Persistence: every accepted state is a new row (revision, JSON) in SQLite.  The write is
    accepted only if ``candidate.revision`` is still the latest revision, so stale edits cannot
    overwrite newer ones; undo/redo restore older snapshots as new rows."""
    with closing(database()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        if latest(connection).revision != candidate.revision:
            raise StaleRevision
        saved = candidate.model_copy(update={"revision": candidate.revision + 1})
        connection.execute("INSERT INTO layouts VALUES (?, ?)", (saved.revision, saved.model_dump_json()))
        return saved
