"""Furniture relationships, wall alignment and open-space arrangement (deterministic geometry).

Division of labour (course principle 5): the language model chooses WHICH furniture, WHICH
relationship (e.g. "chair at desk #1", "bed against the north wall") and explains its reasons;
this module computes the exact coordinates and yaw from real footprints, so the result is
physically valid instead of depending on the model's arithmetic.

Orientation conventions, read from static/editor.js (Three.js `group.rotation.y = yaw`):
  * Every piece's FRONT is its local -z axis. At yaw 0 the front faces the z=0 (north/window) wall;
    yaw 90 faces -x (west), yaw 180 faces +z (south), yaw 270 faces +x (east).
  * Chairs/sofas have their backrest at local +z and dressers/cabinets their drawers at local -z,
    so "back to the wall" means the back (local +z) touches the wall.  Beds have the headboard at
    local -z, so a bed's HEAD is on its front side.
  * world = R(yaw) * local with x' = x cos + z sin, z' = -x sin + z cos.
"""
import math
import re

from planner import footprint, item_fits, item_spec, layout_issues

WALLS = ("north", "south", "west", "east")
BACK_YAW = {"north": 180, "south": 0, "west": 270, "east": 90}   # back (local +z) toward wall
HEAD_YAW = {"north": 0, "south": 180, "west": 90, "east": 270}   # bed head (local -z) toward wall
WALL_KINDS = {"bed", "dresser", "wardrobe", "bookshelf", "tv stand", "storage", "sideboard",
              "console", "desk", "sofa", "mirror"}
CORNER_KINDS = {"floor lamp", "plant"}          # tucked against a wall, flexible position
SYMMETRIC_KINDS = {"floor lamp", "plant", "ottoman", "table"}
WALL_GAP = 0.02
RELATIONS = ("none", "seat_at", "beside_bed", "next_to", "against_wall", "sofa_faces", "in_front_of")


def front_vec(yaw):
    a = math.radians(yaw)
    return (-math.sin(a), -math.cos(a))


def to_world(yaw, lx, lz):
    a = math.radians(yaw)
    return (lx * math.cos(a) + lz * math.sin(a), -lx * math.sin(a) + lz * math.cos(a))


def dims(item, yaw=None):
    spec = item_spec(item)
    yaw = item.yaw if yaw is None else yaw
    return (spec["depth"], spec["width"]) if yaw in (90, 270) else (spec["width"], spec["depth"])


def area(item):
    spec = item_spec(item)
    return spec["width"] * spec["depth"]


def wall_gaps(room, item):
    l, t, r, b = footprint(item)
    return {"west": l, "north": t, "east": room.width - r, "south": room.depth - b}


def nearest_wall(room, item):
    gaps = wall_gaps(room, item)
    return min(gaps, key=gaps.get)


# ------------------------------------------------------------------ wall alignment
def snap_to_wall(room, item, wall, along=None):
    """Place the piece so its footprint edge touches `wall`; orient it back (or bed head) to the wall."""
    if item.kind in SYMMETRIC_KINDS:
        yaw = item.yaw
    else:
        yaw = (HEAD_YAW if item.kind == "bed" else BACK_YAW)[wall]
    w, d = dims(item, yaw)
    x, z = item.x, item.z
    if wall in ("north", "south"):
        z = d / 2 + WALL_GAP if wall == "north" else room.depth - d / 2 - WALL_GAP
        x = item.x if along is None else along
        x = min(max(x, w / 2), max(w / 2, room.width - w / 2))
    else:
        x = w / 2 + WALL_GAP if wall == "west" else room.width - w / 2 - WALL_GAP
        z = item.z if along is None else along
        z = min(max(z, d / 2), max(d / 2, room.depth - d / 2))
    return item.model_copy(update={"x": round(x, 2), "z": round(z, 2), "yaw": yaw})


def place_on_wall(room, others, item, walls=None, clearance=0.0):
    """First wall (preferred order) and along-wall position, nearest to the current one, that is free."""
    order = list(walls or sorted(wall_gaps(room, item), key=lambda w: wall_gaps(room, item)[w]))
    order += [w for w in WALLS if w not in order]
    for wall in order:
        horizontal = wall in ("north", "south")
        size = room.width if horizontal else room.depth
        current = item.x if horizontal else item.z
        half = (dims(item, snap_to_wall(room, item, wall).yaw)[0 if horizontal else 1]) / 2
        samples = {round(current, 2)} | {round(half + .25 * n, 2) for n in range(int((size - 2 * half) / .25) + 1)}
        samples.add(round(size - half, 2))
        for along in sorted(samples, key=lambda v: abs(v - current)):
            cand = snap_to_wall(room, item, wall, along)
            if item_fits(room, others, cand, clearance):
                return cand
    return None


# ------------------------------------------------------------------ pair relationships
def _try(room, others, base, candidates):
    for update in candidates:
        cand = base.model_copy(update=update)
        if item_fits(room, others, cand, 0.0):
            return cand
    return None


def seat_at(room, others, target, seat):
    """Chair directly in front of (or, if blocked, behind) a desk/table and facing it."""
    tw, td = item_spec(target)["width"], item_spec(target)["depth"]
    sd = item_spec(seat)["depth"]
    seat_width = item_spec(seat)["width"]
    max_lateral = tw / 2 + seat_width / 2
    offsets = sorted({.25, .5, .75, 1.0, 1.25, seat_width + .03})
    lateral = [0.0] + [s * offset for offset in offsets
                       for s in (1, -1) if offset <= max_lateral + 1e-8]
    candidates = []
    for sign in (-1, 1):                     # -1 = desk front side (preferred), +1 = back side
        for lx in lateral:
            for gap in (.05, .12):
                dx, dz = to_world(target.yaw, lx, sign * (td / 2 + sd / 2 + gap))
                yaw = (target.yaw + 180) % 360 if sign < 0 else target.yaw
                candidates.append({"x": round(target.x + dx, 2), "z": round(target.z + dz, 2), "yaw": yaw})
    return _try(room, others, seat, candidates)


def beside_bed(room, others, bed, obj):
    """Nightstand at the head end beside the bed, same orientation."""
    bw, bd = item_spec(bed)["width"], item_spec(bed)["depth"]
    ow, od = item_spec(obj)["width"], item_spec(obj)["depth"]
    candidates = []
    for shift in (0, .3, .6):
        for side in (1, -1):
            dx, dz = to_world(bed.yaw, side * (bw / 2 + ow / 2 + .03), -bd / 2 + od / 2 + shift)
            candidates.append({"x": round(bed.x + dx, 2), "z": round(bed.z + dz, 2), "yaw": bed.yaw})
    return _try(room, others, obj, candidates)


def next_to(room, others, target, obj):
    """Small item (e.g. floor lamp) immediately beside the target, back-aligned."""
    tw, td = item_spec(target)["width"], item_spec(target)["depth"]
    ow, od = item_spec(obj)["width"], item_spec(obj)["depth"]
    candidates = []
    for shift in (0, .2, -.2):
        for side in (1, -1):
            dx, dz = to_world(target.yaw, side * (tw / 2 + ow / 2 + .05), td / 2 - od / 2 + shift)
            candidates.append({"x": round(target.x + dx, 2), "z": round(target.z + dz, 2), "yaw": target.yaw})
    return _try(room, others, obj, candidates)


def sofa_faces(room, others, tv, sofa):
    """Sofa in front of the TV stand, facing it, at a comfortable viewing distance."""
    td, sd = item_spec(tv)["depth"], item_spec(sofa)["depth"]
    fx, fz = front_vec(tv.yaw)
    yaw = (tv.yaw + 180) % 360
    candidates = []
    for dist in (1.8, 1.5, 1.2, 2.2, 1.0, 2.6):
        r = td / 2 + dist + sd / 2
        candidates.append({"x": round(tv.x + fx * r, 2), "z": round(tv.z + fz * r, 2), "yaw": yaw})
    return _try(room, others, sofa, candidates)


def in_front_of(room, others, seating, table):
    """Coffee table in front of the sofa/seating, parallel to it."""
    sd, td = item_spec(seating)["depth"], item_spec(table)["depth"]
    fx, fz = front_vec(seating.yaw)
    candidates = []
    for gap in (.4, .3, .2, .5, .6):
        r = sd / 2 + gap + td / 2
        candidates.append({"x": round(seating.x + fx * r, 2), "z": round(seating.z + fz * r, 2), "yaw": seating.yaw})
    return _try(room, others, table, candidates)


def apply_relation(room, items, subject_id, relation, target_id=0, wall="none"):
    """Return the repositioned subject piece, or None if the relationship cannot be achieved."""
    by_id = {i.id: i for i in items}
    subject = by_id.get(subject_id)
    if subject is None:
        return None
    others = [i for i in items if i.id != subject_id]
    target = by_id.get(target_id)
    if relation == "against_wall":
        if wall in WALLS:
            return place_on_wall(room, others, subject, [wall])
        return place_on_wall(room, others, subject)
    if target is None or target.id == subject.id:
        return None
    func = {"seat_at": seat_at, "beside_bed": beside_bed, "next_to": next_to,
            "sofa_faces": lambda r, o, t, s: sofa_faces(r, o, t, s), "in_front_of": in_front_of}.get(relation)
    return func(room, others, target, subject) if func else None


def infer_relation(items, subject):
    """Natural default relationship for a piece, or None (deterministic grouping rule)."""
    def nearest(kinds, ids_prefix=None):
        pool = [i for i in items if i.id != subject.id and i.kind in kinds
                and (ids_prefix is None or (i.catalog_id or "").startswith(ids_prefix))]
        return min(pool, key=lambda i: math.hypot(i.x - subject.x, i.z - subject.z), default=None)
    if subject.kind == "chair":
        target = nearest({"desk"}) or nearest({"table"}, "table-dining")
        if target:
            return ("seat_at", target.id)
        sofa = nearest({"sofa"})          # lounge chair: beside the sofa, not between sofa and TV
        if sofa:
            return ("next_to", sofa.id)
        target = nearest({"table"})
        return ("seat_at", target.id) if target else None
    if subject.kind == "nightstand":
        target = nearest({"bed"})
        return ("beside_bed", target.id) if target else None
    if subject.kind == "table" and (subject.catalog_id or "") == "table-coffee":
        target = nearest({"sofa"})
        return ("in_front_of", target.id) if target else None
    if subject.kind == "sofa":
        target = nearest({"tv stand"})
        return ("sofa_faces", target.id) if target else None
    return None


# ------------------------------------------------------------------ wall + open-space arrangement
def arrange(room, items, protected=(), wall_prefs=None, only_ids=None):
    """Anchor wall-type furniture to walls, then place functional followers (nightstand at bed,
    chair at desk, sofa facing TV, coffee table in front of sofa).  Pieces in `protected` stay fixed.
    Movement is minimized: each piece takes the nearest free wall position to where it already is."""
    wall_prefs = wall_prefs or {}
    items = list(items)
    index = {i.id: n for n, i in enumerate(items)}
    scope = (lambda i: only_ids is None or i.id in only_ids)
    tv_present = any(i.kind == "tv stand" for i in items)
    fixed = [i for i in items if i.id in protected or not scope(i)]
    movable = [i for i in items if i not in fixed]
    placed = list(fixed)
    result = {}

    def commit(piece):
        result[piece.id] = piece
        placed.append(piece)

    def anchor(i):
        if i.kind in CORNER_KINDS:
            return True
        if i.kind == "sofa" and tv_present:
            return False
        return i.kind in WALL_KINDS
    anchors = sorted((i for i in movable if anchor(i)), key=lambda i: -area(i))
    for item in anchors:
        pref = wall_prefs.get(item.id)
        cand = place_on_wall(room, placed, item, [pref] if pref in WALLS else None)
        commit(cand or item)
    followers = [i for i in movable if i.id not in result]
    order = {"tv stand": 0, "sofa": 1, "table": 2, "desk": 3, "bed": 3, "chair": 4, "nightstand": 5}
    for item in sorted(followers, key=lambda i: order.get(i.kind, 9)):
        rel = infer_relation(placed + [i for i in followers if i.id not in result and i is not item], item)
        moved = None
        if rel:
            moved = apply_relation(room, placed + [item], item.id, rel[0], rel[1])
        commit(moved or item)
    return [result.get(i.id, i) for i in items]


def conflicts(room, items):
    return layout_issues(room, items)["count"]


# ------------------------------------------------------------------ verified relationship report
def relationship_lines(room, items, ids=None):
    """Human-readable, Python-measured relationship facts for chairs, nightstands, sofas."""
    lines = []
    by_id = {i.id: i for i in items}
    for item in items:
        if ids is not None and item.id not in ids:
            continue
        rel = infer_relation(items, item)
        if not rel:
            continue
        target = by_id[rel[1]]
        name = lambda i: f"{i.kind} #{i.id}"
        gap = _gap(item, target)
        if rel[0] == "seat_at":
            f = front_vec(item.yaw)
            d = math.hypot(target.x - item.x, target.z - item.z) or 1
            facing = (f[0] * (target.x - item.x) + f[1] * (target.z - item.z)) / d
            ok = facing >= .7 and gap <= .35
            lines.append(f"{name(item)} {'is at' if ok else 'is NOT properly at'} {name(target)} "
                         f"(gap {gap:.2f} m, facing alignment {facing:.2f}).")
        elif rel[0] == "beside_bed":
            lines.append(f"{name(item)} is {gap:.2f} m from {name(target)}{' (beside it)' if gap <= .25 else ' (not beside it)'}.")
        elif rel[0] == "sofa_faces":
            f = front_vec(item.yaw)
            d = math.hypot(target.x - item.x, target.z - item.z) or 1
            facing = (f[0] * (target.x - item.x) + f[1] * (target.z - item.z)) / d
            lines.append(f"{name(item)} {'faces' if facing >= .7 else 'does NOT face'} {name(target)} "
                         f"({d:.1f} m apart).")
        elif rel[0] == "in_front_of":
            f = front_vec(target.yaw)
            d = math.hypot(item.x - target.x, item.z - target.z) or 1
            ahead = (f[0] * (item.x - target.x) + f[1] * (item.z - target.z)) / d
            lines.append(f"{name(item)} is {'in front of' if ahead >= .5 else 'NOT in front of'} {name(target)} ({gap:.2f} m gap).")
    return lines


def _gap(a, b):
    l1, t1, r1, b1 = footprint(a)
    l2, t2, r2, b2 = footprint(b)
    return math.hypot(max(l1 - r2, l2 - r1, 0), max(t1 - b2, t2 - b1, 0))


def relation_holds(subject, target, relation):
    """Python-measured test that `subject` really is in `relation` with `target` (same thresholds as
    the relationship report): a chair at a desk must face it within 0.35 m, and so on."""
    gap = _gap(subject, target)
    if relation == "seat_at":
        f = front_vec(subject.yaw)
        d = math.hypot(target.x - subject.x, target.z - subject.z) or 1
        return gap <= .35 and (f[0] * (target.x - subject.x) + f[1] * (target.z - subject.z)) / d >= .7
    if relation == "beside_bed":
        return gap <= .25
    if relation == "in_front_of":
        f = front_vec(target.yaw)
        d = math.hypot(subject.x - target.x, subject.z - target.z) or 1
        return gap <= .8 and (f[0] * (subject.x - target.x) + f[1] * (subject.z - target.z)) / d >= .5
    return False


FOLLOWER_RELATIONS = ("seat_at", "beside_bed", "in_front_of")


def attached_followers(items):
    """(follower id, relation, anchor id) for every chair seated at a desk/table, nightstand beside a
    bed and coffee table in front of a sofa that currently works.  When the anchor is moved, rotated
    or replaced, these followers are re-attached to it so the group stays usable."""
    by_id = {i.id: i for i in items}
    links = []
    for item in items:
        rel = infer_relation(items, item)
        if rel and rel[0] in FOLLOWER_RELATIONS and relation_holds(item, by_id[rel[1]], rel[0]):
            links.append((item.id, rel[0], rel[1]))
    return links


# ------------------------------------------------------------------ request interpretation helpers
WALL_REQUEST = re.compile(r"against (?:the |a )?wall|along (?:the )?wall|to the (?:north|south|east|west) wall|"
                          r"another wall|open (?:floor )?space|middle|center|centre|walls?\b", re.I)
ORGANIZE_REQUEST = re.compile(r"organi[sz]e|arrange|tidy|resolve|conflict|practical|redesign|reorgani[sz]e|"
                              r"clean (?:\w+ )?up|optimi[sz]e|improve|clutter|crowded|cramped|messy|"
                              r"each (?:student|person|occupant)|suitable for", re.I)
SWAP_REQUEST = re.compile(r"replace|swap|bigger|larger|smaller|compact|upgrade|instead of|change .* to a", re.I)

# Everyday words for each catalog category, used only to find which existing pieces a request
# names (its scope).  Unknown/custom categories fall back to their own name (+ plural "s").
CATEGORY_WORDS = {
    "bed": r"beds?", "desk": r"desks?", "chair": r"(?:arm)?chairs?|seats?",
    "dresser": r"dressers?|chests? of drawers", "sofa": r"sofas?|couch(?:es)?|settees?",
    "table": r"(?:coffee |dining |side )?tables?", "nightstand": r"night ?stands?|bedside tables?",
    "bookshelf": r"bookshel(?:f|ves)|bookcases?|shelves", "wardrobe": r"wardrobes?|closets?|armoires?",
    "storage": r"storage(?: cabinets?)?|cabinets?", "tv stand": r"tv(?: stand| unit)?s?|televisions?",
    "floor lamp": r"(?:floor )?lamps?", "bench": r"bench(?:es)?", "mirror": r"mirrors?",
    "plant": r"plants?", "ottoman": r"ottomans?|footstools?|poufs?", "sideboard": r"sideboards?|buffets?",
    "console": r"consoles?(?: tables?)?",
}
# Wall words as the user sees the top view (north/window at the top, west on the left).
WALL_WORDS = {"north": r"north|top|back|window", "south": r"south|bottom|front|door",
              "west": r"west|left", "east": r"east|right"}


def category_pattern(kind):
    return CATEGORY_WORDS.get(kind, re.escape(kind) + "s?")


def mentioned_ids(instruction, items):
    """Ids of existing pieces the request names: by category word (plural/synonym), custom or catalog
    name, or '#id'."""
    lower = instruction.lower()
    ids = set()
    for item in items:
        names = [n.lower() for n in (item.name, item_spec(item).get("name")) if n]
        if (re.search(rf"\b(?:{category_pattern(item.kind)})\b", lower)
                or any(n in lower for n in names) or re.search(rf"#{item.id}\b", lower)):
            ids.add(item.id)
    return ids


def requested_wall(instruction):
    """The single wall a request names as '<word> wall' (or 'by/near the window'), else None."""
    lower = instruction.lower()
    found = {wall for wall, words in WALL_WORDS.items()
             if re.search(rf"\b(?:{words})(?:ern)?(?:-most)?\s+(?:side\s+)?wall\b", lower)}
    if re.search(r"\b(?:by|near|next to|under|beside|to|toward|towards) (?:the )?window\b", lower):
        found.add("north")
    return found.pop() if len(found) == 1 else None


def parse_keep_ids(instruction, items):
    """'Keep the bed where it is' -> ids of every bed.  Matches category names in the request."""
    keep = set()
    lower = instruction.lower()
    for kind in {i.kind for i in items}:
        if re.search(rf"\b(?:keep|leave|preserve|don't move|do not move|don't touch|do not touch)\s+"
                     rf"(?:all\s+|the\s+|my\s+|existing\s+|both\s+)*(?:{category_pattern(kind)})\b", lower):
            keep |= {i.id for i in items if i.kind == kind}
    return keep
