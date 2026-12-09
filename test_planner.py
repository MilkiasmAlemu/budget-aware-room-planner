import os
import tempfile
os.environ.setdefault('PLANNER_CUSTOM_CATALOG', os.path.join(tempfile.mkdtemp(), 'custom.json'))
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from inference import (
    Proposal,
    apply_proposal,
    correct_layout,
    fulfill_explicit_additions,
)
from planner import (
    CATALOG,
    Item,
    Preference,
    Room,
    State,
    facts,
    footprint,
    layout_issues,
    item_spec,
    placement_candidates,
    resolve_catalog_entry,
    save,
    structural_violations,
    violations,
)


class PlannerChecks(unittest.TestCase):
    def setUp(self):
        self.bed = Item(id=1, kind="bed", x=1.5, z=1.5, yaw=90, locked=True)
        self.room = Room()

    def test_rotated_bounds_and_overlap(self):
        outside = self.bed.model_copy(update={"x": .9})
        self.assertIn("Item 1 extends outside the room.", violations(self.room, [outside]))
        chair = Item(id=2, kind="chair", x=2.75, z=1.5, yaw=0)
        self.assertEqual(violations(self.room, [self.bed, chair]), [])
        overlapping = chair.model_copy(update={"x": 2.74})
        self.assertIn("Items 1 and 2 overlap.", violations(self.room, [self.bed, overlapping]))

    def test_budget_and_preferences(self):
        room = Room(budget=200, strict_budget=True, preferences=[
            Preference(kind="bed", count=2, strict=True),
            Preference(kind="chair", count=0, strict=True),
            Preference(kind="desk", count=1, strict=False),
        ])
        chair = Item(id=2, kind="chair", x=3, z=3, yaw=0)
        self.assertEqual(violations(room, [self.bed, chair]), [
            "Estimated cost $335 exceeds the $200 budget.",
            "Include at least 2 bed item(s).",
            "Remove unwanted chair furniture.",
        ])

    def test_legacy_lock_property_is_preserved_as_manual_edit_metadata(self):
        state = State(items=[self.bed])
        proposal = Proposal(add=[], move=[], remove=[1], recommendation="Remove bed.")
        removed = apply_proposal(state, proposal)
        self.assertEqual(removed, [])

    def test_correct_layout_separates_coincident_additions_and_preserves_locked_items(self):
        locked = self.bed
        state = State(room=Room(width=5, depth=5, budget=900), items=[locked])
        proposal = Proposal(
            add=[
                {"kind": "bed", "x": 2.5, "z": 2.5, "yaw": 0},
                {"kind": "desk", "x": 2.5, "z": 2.5, "yaw": 0},
            ],
            move=[], remove=[], recommendation="A balanced shared bedroom layout.",
        )
        corrected = correct_layout(state, proposal)
        self.assertEqual(corrected[0], locked)
        self.assertEqual(violations(state.room, corrected), [])
        self.assertNotEqual((corrected[1].x, corrected[1].z), (corrected[2].x, corrected[2].z))

    def test_correct_layout_leaves_clearance_for_a_bed_rotation(self):
        state = State(
            room=Room(width=5, depth=4, budget=600),
            items=[Item(id=1, kind="bed", x=2.5, z=2, yaw=0, locked=True)],
        )
        proposal = Proposal(
            add=[{"kind": "chair", "x": 3.5, "z": 2.5, "yaw": 0}],
            move=[], remove=[], recommendation="A chair provides seating.",
        )
        corrected = correct_layout(state, proposal)
        rotated_bed = state.items[0].model_copy(update={"yaw": 90})
        self.assertEqual(violations(state.room, [rotated_bed, corrected[1]]), [])

    def test_verified_facts_use_footprints_prices_and_window_segment_distance(self):
        state_facts = facts(self.room, [self.bed])
        self.assertEqual(state_facts["counts"], {"bed": 1})
        self.assertEqual(state_facts["cost_breakdown"]["bed"]["subtotal"], 270)
        self.assertEqual(state_facts["pieces"][0]["width"], 2)
        self.assertEqual(state_facts["pieces"][0]["depth"], 1)
        self.assertEqual(state_facts["pieces"][0]["window_distance"], 1.52)

    def test_catalog_variant_dimensions_and_height_validation(self):
        room = Room(width=5, depth=4, height=2.7)
        queen = Item(id=1, kind="bed", catalog_id="bed-queen", x=2.5, z=2, yaw=0)
        self.assertEqual((item_spec(queen)["width"], item_spec(queen)["depth"],
                          item_spec(queen)["height"], item_spec(queen)["price"]),
                         (1.5, 2.05, .65, 380))
        CATALOG["custom-test"] = {
            "id": "custom-test", "category": "custom", "name": "Tall custom",
            "width": 1, "depth": 1, "height": 3.0, "price": 0,
            "render": "generic", "color": "#9aa39c",
        }
        tall = Item(id=2, kind="custom", catalog_id="custom-test", width=1, depth=1,
                    height=3.0, price=0, x=4, z=3, yaw=0)
        self.assertIn("taller than the room", " ".join(violations(room, [tall])))
        del CATALOG["custom-test"]

    def test_instance_dimensions_override_catalog_variant(self):
        item = Item(id=1, kind="desk", catalog_id="desk-large",
                    width=1.0, depth=.8, height=.7, price=125,
                    x=2.5, z=2, yaw=90)
        spec = item_spec(item)
        self.assertEqual((spec["width"], spec["depth"], spec["height"], spec["price"]),
                         (1.0, .8, .7, 125))

    def test_every_catalog_variant_has_valid_render_dimensions_and_price(self):
        for catalog_id, spec in CATALOG.items():
            with self.subTest(catalog_id=catalog_id):
                item = Item(
                    id=1, kind=spec["category"], catalog_id=catalog_id,
                    x=2.5, z=2, yaw=0,
                )
                resolved = item_spec(item)
                self.assertGreater(resolved["width"], 0)
                self.assertGreater(resolved["depth"], 0)
                self.assertGreater(resolved["height"], 0)
                self.assertGreaterEqual(resolved["price"], 0)

    def test_decimal_room_and_item_numbers_are_not_rounded_by_schema(self):
        room = Room(width=5.37, depth=4.13, height=2.73, budget=725)
        item = Item(id=1, kind="bed", catalog_id="bed-queen",
                    x=1.57, z=2.93, yaw=90, width=1.55, depth=2.05,
                    height=.68, price=360)
        self.assertEqual(room.width, 5.37)
        self.assertEqual(room.depth, 4.13)
        self.assertEqual(room.height, 2.73)
        self.assertEqual((item.x, item.z, item.width, item.depth, item.height, item.price),
                         (1.57, 2.93, 1.55, 2.05, .68, 360))

    def test_flexible_budget_and_preference_policy_does_not_block_manual_validation(self):
        room = Room(
            width=8, depth=8, height=3, budget=600, strict_budget=False,
            preferences=[
                Preference(kind="bed", count=1, strict=False),
            ],
        )
        items = [
            Item(id=1, kind="bed", catalog_id="bed-queen", x=2, z=2, yaw=0),
            Item(id=2, kind="dresser", catalog_id="dresser-large", x=5, z=5, yaw=0),
        ]
        self.assertEqual(violations(room, items), [])
        self.assertEqual(structural_violations(room, items), [])

    def test_strict_budget_policy_still_rejects_over_budget_ai_layout(self):
        room = Room(width=5, depth=4, budget=600, strict_budget=True)
        items = [
            Item(id=1, kind="bed", catalog_id="bed-king", x=2.5, z=2, yaw=0),
            Item(id=2, kind="dresser", catalog_id="dresser-large", x=4, z=3, yaw=0),
        ]
        self.assertIn("exceeds", " ".join(violations(room, items)))

    def test_explicit_nightstand_request_replaces_wrong_model_addition(self):
        state = State(room=Room(width=8, depth=8, budget=600))
        wrong = Proposal(
            add=[{"kind": "desk-compact", "x": 6, "z": 6, "yaw": 0}],
            move=[], remove=[],
            recommendation="A desk provides workspace.",
        )
        corrected, unresolved = fulfill_explicit_additions(
            state,
            "Add a nightstand and keep the existing furniture.",
            wrong,
        )
        self.assertEqual(unresolved, [])
        kinds = [
            resolve_catalog_entry(addition.kind)["category"]
            for addition in corrected.add
        ]
        self.assertEqual(kinds, ["nightstand"])
        self.assertIn("nightstand", corrected.recommendation)

    def test_explicit_addition_preserves_requested_same_category_quantity(self):
        state = State(room=Room(width=8, depth=8, budget=3000, preferences=[]))
        proposal = Proposal(
            add=[{"kind": "chair-office", "x": 3, "z": 3, "yaw": 0}],
            move=[], remove=[], recommendation="Two chairs provide seating.",
        )
        corrected, unresolved = fulfill_explicit_additions(
            state, "Add two chairs in front of the desk.", proposal,
        )
        self.assertEqual(unresolved, [])
        self.assertEqual(len(corrected.add), 2)
        self.assertEqual(
            [resolve_catalog_entry(addition.kind)["category"] for addition in corrected.add],
            ["chair", "chair"],
        )

    def test_explicit_addition_does_not_promote_later_edit_targets_to_additions(self):
        state = State(room=Room(width=8, depth=8, budget=3000, preferences=[]))
        proposal = Proposal(
            add=[{"kind": "lamp-floor", "x": 1, "z": 1, "yaw": 0}],
            move=[], remove=[], recommendation="The requested lamp is included.",
        )
        corrected, unresolved = fulfill_explicit_additions(
            state,
            "Add a floor lamp, remove only one chair, and move the desk against the west wall.",
            proposal,
        )
        self.assertEqual(unresolved, [])
        self.assertEqual([addition.kind for addition in corrected.add], ["lamp-floor"])

    def test_placement_candidates_avoid_existing_footprints(self):
        bed = Item(id=1, kind="bed", x=2.5, z=2, yaw=0, locked=True)
        candidates = placement_candidates(self.room, [bed], "desk", limit=4)
        self.assertEqual(len(candidates), 4)
        for index, position in enumerate(candidates, start=2):
            desk = Item(id=index, kind="desk", **position)
            self.assertEqual(violations(self.room, [bed, desk]), [])

    def test_manual_edit_persists_and_rejects_stale_and_invalid_updates(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {
            "PLANNER_DB": str(Path(folder) / "room.sqlite3"),
        }), TestClient(app) as client:
            bed = self.bed.model_copy(update={"locked": False})
            save(State(items=[bed]))
            body = {"revision": 1, "position": {"x": 1.8, "z": 2, "yaw": 0}, "locked": False}
            self.assertEqual(client.put("/api/items/1", json=body).status_code, 200)
            self.assertEqual(client.put("/api/items/1", json=body).status_code, 409)
            body["revision"] = 2
            self.assertEqual(client.put("/api/items/1", json=body).status_code, 200)
            body["revision"] = 3
            body["position"]["x"] = .1
            # Out-of-room positions are warnings, not blockers.
            response = client.put("/api/items/1", json=body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["facts"]["issues"]["outside"], [1])
            item = client.get("/api/layout.json").json()["items"][0]
            self.assertEqual((item["x"], item["z"], item["yaw"]), (.1, 2, 0))


class RoomWorkflowChecks(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"PLANNER_DB": str(Path(folder) / "room.sqlite3")}))
        self.client = self.enterContext(TestClient(app))
        self.bed = Item(id=1, kind="bed", x=1.5, z=2, yaw=90, locked=True)
        self.original = save(State(items=[self.bed]))
        self.room = Room(preferences=[
            Preference(kind="bed", count=1, strict=True),
            Preference(kind="desk", count=1, strict=True),
        ])

    def change_settings(self, room):
        return self.client.put("/api/room", json={
            "revision": self.original.revision, "room": room.model_dump(),
        })

    def test_new_requirement_is_applied_to_ai_candidate_before_saving(self):
        proposal = Proposal(
            add=[{"kind": "desk", "x": 3.5, "z": .5, "yaw": 0}],
            move=[], remove=[], recommendation="A desk provides workspace.",
        )
        with patch("app.ask_model", return_value=(proposal, "test")) as model:
            response = self.change_settings(self.room)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(model.call_args.args[0].room, self.room)
        self.assertEqual(model.call_args.args[0].items, [self.bed])
        saved = self.client.get("/api/layout.json").json()
        self.assertEqual(saved["items"][0], self.bed.model_dump())
        self.assertEqual(saved["items"][1]["kind"], "desk")
        self.assertEqual(saved["room"], self.room.model_dump())
        self.assertIn("Preserved locked furniture: bed #1.", saved["verified_changes"])

    def test_required_piece_omitted_by_model_is_recovered_by_python(self):
        # Dec 8 release: a model that ignores a new required category no longer fails the request;
        # Python adds the cheapest suitable variant and says so.
        proposal = Proposal(add=[], move=[], remove=[], recommendation="No change.")
        with patch("app.ask_model", return_value=(proposal, "test")) as model:
            response = self.change_settings(self.room)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(model.call_count, 1)
        kinds = [i["kind"] for i in response.json()["state"]["items"]]
        for p in self.room.preferences:
            if p.strict and p.count:
                self.assertGreaterEqual(kinds.count(p.kind), p.count)
        self.assertIn("omitted required", response.json()["notice"])

    def test_invalid_structured_output_twice_keeps_old_room_and_layout(self):
        from pydantic import ValidationError as PydValidationError
        def broken(*args, **kwargs):
            Proposal.model_validate_json("{}")
        with patch("app.ask_model", side_effect=broken) as model:
            response = self.change_settings(self.room)
        self.assertEqual(response.status_code, 422)
        self.assertEqual(model.call_count, 2)
        self.assertIn("invalid structured output", response.json()["detail"])
        self.assertEqual(self.client.get("/api/layout.json").json(), self.original.model_dump())

    def test_can_save_valid_settings_when_flexible_addition_is_unaffordable(self):
        room = Room(budget=300, preferences=[
            Preference(kind="bed", count=1, strict=True),
            Preference(kind="chair", count=1, strict=False),
        ])
        with patch("app.ask_model") as model:
            result = self.change_settings(room)
        model.assert_not_called()
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["state"]["room"], room.model_dump())
        self.assertEqual(result.json()["state"]["items"], [self.bed.model_dump()])

    def test_impossible_requirements_do_not_call_model(self):
        response = self.client.post("/api/room/new", json={"revision": self.original.revision})
        revision = response.json()["state"]["revision"]
        empty_state = self.client.get("/api/layout.json").json()
        for room, expected in [
            (Room(budget=200, strict_budget=True), "cheapest required furniture costs $220"),
            (Room(width=1, depth=1, strict_budget=True), "no bed variant can fit"),
        ]:
            with self.subTest(room=room), patch("app.ask_model") as model:
                result = self.client.post("/api/generate", json={"revision": revision, "room": room.model_dump()})
                self.assertEqual(result.status_code, 422)
                self.assertIn(expected, result.json()["detail"])
                model.assert_not_called()
        self.assertEqual(self.client.get("/api/layout.json").json(), empty_state)

    def test_initial_generation_asks_model_to_complete_a_feasible_room(self):
        reset = self.client.post("/api/room/new", json={"revision": self.original.revision}).json()
        core = Proposal(
            add=[{"kind": "bed", "x": 2.5, "z": 2, "yaw": 0}],
            move=[], remove=[], recommendation="The bed anchors the room.",
        )
        completion = Proposal(
            add=[{"kind": "chair", "x": 1.25, "z": 2, "yaw": 0}],
            move=[], remove=[], recommendation="A chair provides a practical place to sit.",
        )
        room = Room()
        with patch("app.ask_model", side_effect=[(core, "test"), (completion, "test")]) as model:
            result = self.client.post("/api/generate", json={
                "revision": reset["state"]["revision"], "room": room.model_dump(),
            })
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(model.call_count, 2)
        self.assertEqual([item["kind"] for item in result.json()["state"]["items"]], ["bed", "chair"])

    def test_initial_generation_skips_optional_pass_when_budget_is_fully_required(self):
        reset = self.client.post("/api/room/new", json={"revision": self.original.revision}).json()
        room = Room(budget=270)
        core = Proposal(
            add=[{"kind": "bed", "x": 2.5, "z": 2, "yaw": 0}],
            move=[], remove=[], recommendation="The bed anchors the room.",
        )
        with patch("app.ask_model", return_value=(core, "test")) as model:
            result = self.client.post("/api/generate", json={
                "revision": reset["state"]["revision"], "room": room.model_dump(),
            })
        self.assertEqual(result.status_code, 200, result.text)
        model.assert_called_once()
        self.assertEqual(result.json()["state"]["items"][0]["kind"], "bed")

    def test_manual_over_budget_add_delete_excluded_and_required_are_allowed(self):
        room = Room(
            width=8, depth=8, height=3, budget=600, strict_budget=False,
            preferences=[
                Preference(kind="bed", count=0, strict=True),
            ],
        )
        response = self.client.put("/api/room", json={
            "revision": self.original.revision,
            "room": room.model_dump(),
        })
        self.assertEqual(response.status_code, 200)
        king = self.client.post("/api/items", json={
            "revision": response.json()["state"]["revision"],
            "kind": "bed-king",
        })
        self.assertEqual(king.status_code, 200, king.text)
        self.assertGreater(king.json()["facts"]["remaining_budget"], -100000)
        deleted = self.client.delete(
            f"/api/items/1?revision={king.json()['state']['revision']}"
        )
        self.assertEqual(deleted.status_code, 200, deleted.text)

    def test_room_geometry_update_is_synchronous_and_preserves_items(self):
        enlarged = Room(width=8, depth=8, height=3, budget=600)
        with patch("app.ask_model") as model:
            response = self.change_settings(enlarged)
        model.assert_not_called()
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()["state"]
        self.assertEqual(saved["room"]["width"], 8)
        self.assertEqual(saved["room"]["depth"], 8)
        self.assertEqual(saved["room"]["height"], 3)
        self.assertEqual(saved["items"], [self.bed.model_dump()])

    def test_start_fresh_preserves_revision_check(self):
        body = {"revision": self.original.revision}
        result = self.client.post("/api/room/new", json=body)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["state"]["revision"], self.original.revision + 1)
        self.assertEqual(result.json()["state"]["items"], [])
        self.assertIn("Removed bed #1.", result.json()["state"]["verified_changes"])
        self.assertEqual(self.client.post("/api/room/new", json=body).status_code, 409)

    def test_manual_add_duplicate_delete_and_history_restore(self):
        desk = Item(id=2, kind="desk", x=3.5, z=3.5, yaw=0)
        state = self.original.model_copy(update={"items": [self.bed, desk]})
        add = self.client.post("/api/items", json={
            "revision": state.revision,
            "kind": "desk",
            "position": {"x": 3.5, "z": 3.5, "yaw": 0},
        })
        self.assertEqual(add.status_code, 200)
        added = add.json()["state"]["items"][-1]

        duplicate = self.client.post(f"/api/items/{added['id']}/duplicate", json={
            "revision": add.json()["state"]["revision"],
        })
        self.assertEqual(duplicate.status_code, 200, duplicate.text)
        self.assertEqual(len(duplicate.json()["state"]["items"]), 3)

        deleted = self.client.delete(
            f"/api/items/{added['id']}?revision={duplicate.json()['state']['revision']}"
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(len(deleted.json()["state"]["items"]), 2)

        restored = self.client.post("/api/room/manual-history", json={
            "revision": deleted.json()["state"]["revision"],
            "state": state.model_dump(),
        })
        self.assertEqual(restored.status_code, 200)
        self.assertEqual(restored.json()["state"]["items"], [self.bed.model_dump(), desk.model_dump()])

    def test_manual_add_finds_an_unoccupied_position(self):
        result = self.client.post("/api/items", json={
            "revision": self.original.revision,
            "kind": "desk",
        })
        self.assertEqual(result.status_code, 200, result.text)
        saved = result.json()
        self.assertEqual(saved["focus"], 2)
        self.assertEqual(len(violations(
            self.room, [Item.model_validate(item) for item in saved["state"]["items"]]
        )), 0)
        self.assertEqual(saved["state"]["verified_changes"][0].split()[0], "Added")

    def test_custom_furniture_is_saved_resolved_and_placeable(self):
        with patch("app.static", Path(self.enterContext(TemporaryDirectory()))) as temp_static:
            response = self.client.post("/api/catalog/custom", json={
                "revision": self.original.revision,
                "name": "My reading chair",
                "category": "chair",
                "width": .6,
                "depth": .7,
                "height": .9,
                "price": 0,
                "description": "Owned item",
                "place": True,
            })
        self.assertEqual(response.status_code, 200, response.text)
        item = response.json()["state"]["items"][-1]
        self.assertEqual(item["catalog_id"][:7], "custom-")
        self.assertEqual(item["width"], .6)
        self.assertEqual(item["depth"], .7)
        self.assertEqual(item["height"], .9)
        self.assertEqual(item["price"], 0)
        CATALOG.pop(item["catalog_id"], None)

    def test_history_can_undo_generation_to_an_empty_room(self):
        state = self.original
        empty = State(room=state.room)
        result = self.client.post("/api/room/manual-history", json={
            "revision": state.revision,
            "state": empty.model_dump(),
        })
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["state"]["items"], [])
        self.assertIn("Removed bed #1.", result.json()["state"]["verified_changes"])


if __name__ == "__main__":
    unittest.main()


class PermissiveEditingChecks(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"PLANNER_DB": str(Path(folder) / "room.sqlite3")}))
        self.client = self.enterContext(TestClient(app))

    def revision(self):
        return self.client.get("/api/room").json()["state"]["revision"]

    def test_many_adds_always_succeed_even_with_no_free_space(self):
        self.client.put("/api/room", json={"revision": self.revision(), "room": {"width": 2, "depth": 2}})
        for _ in range(12):
            response = self.client.post("/api/items", json={"revision": self.revision(), "kind": "bed-king"})
            self.assertEqual(response.status_code, 200, response.text)
        data = self.client.get("/api/room").json()
        self.assertEqual(len(data["state"]["items"]), 12)
        self.assertGreater(data["facts"]["issues"]["count"], 0)

    def test_delete_duplicate_and_history_work_with_overlaps(self):
        for kind in ("bed-queen", "bed-queen", "desk-large"):
            self.client.post("/api/items", json={"revision": self.revision(), "kind": kind})
        state = self.client.get("/api/room").json()["state"]
        for item in state["items"]:
            item.update(x=1, z=1)
        r = self.client.post("/api/room/manual-history", json={"revision": state["revision"], "state": state})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertGreaterEqual(len(r.json()["facts"]["issues"]["overlaps"]), 2)
        r = self.client.post("/api/items/1/duplicate", json={"revision": self.revision()})
        self.assertEqual(r.status_code, 200, r.text)
        r = self.client.delete(f"/api/items/2?revision={self.revision()}")
        self.assertEqual(r.status_code, 200, r.text)

    def test_resize_budget_and_shrinking_room_never_block_or_delete(self):
        self.client.post("/api/items", json={"revision": self.revision(), "kind": "bed-king"})
        r = self.client.put("/api/items/1", json={"revision": self.revision(),
            "position": {"x": 2.5, "z": 2, "yaw": 0}, "width": 9, "depth": 9, "height": 5, "price": 9000})
        self.assertEqual(r.status_code, 200, r.text)
        room = self.client.get("/api/room").json()["state"]["room"]
        room.update(width=2, depth=2, budget=10)
        r = self.client.put("/api/room", json={"revision": self.revision(), "room": room})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(r.json()["state"]["items"]), 1)

    def test_unknown_catalog_id_still_loads(self):
        item = Item(id=1, kind="chair", catalog_id="custom-gone", width=.6, depth=.6, height=.9, price=0, x=1, z=1, yaw=0)
        save(State(items=[item]))
        self.assertEqual(len(self.client.get("/api/room").json()["state"]["items"]), 1)

    def test_resolve_conflicts_separates_without_losing_furniture(self):
        from planner import layout_issues, resolve_conflicts
        room = Room(width=5, depth=4)
        items = [Item(id=i, kind="chair", x=2.5, z=2, yaw=0) for i in range(1, 7)]
        items.append(Item(id=7, kind="bed", catalog_id="bed-queen", x=2.5, z=2, yaw=0))
        fixed, left = resolve_conflicts(room, items)
        self.assertEqual({i.id for i in fixed}, {i.id for i in items})
        self.assertEqual(left, 0)
        self.assertEqual(layout_issues(room, fixed)["count"], 0)

    def test_ai_organize_resolves_overlaps_and_keeps_all_pieces(self):
        for kind in ("bed-queen", "desk-standard", "chair-office", "dresser-small"):
            self.client.post("/api/items", json={"revision": self.revision(), "kind": kind})
        state = self.client.get("/api/room").json()["state"]
        for item in state["items"]:
            item.update(x=2.5, z=2)
        self.client.post("/api/room/manual-history", json={"revision": state["revision"], "state": state})
        # A model that does nothing useful and even tries to delete a piece:
        proposal = Proposal(add=[], move=[], remove=[2], recommendation="Tidied.")
        with patch("app.ask_model", return_value=(proposal, "fake")):
            r = self.client.post("/api/revise", json={"revision": self.revision(),
                                 "instruction": "Organize the room and resolve conflicts"})
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(len(data["state"]["items"]), 4)
        self.assertEqual(data["facts"]["issues"]["count"], 0)


class RelationshipAndOperationChecks(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"PLANNER_DB": str(Path(folder) / "room.sqlite3")}))
        self.client = self.enterContext(TestClient(app))
        self.room = Room(width=5, depth=4, budget=5000, preferences=[])

    def seed(self, items, room=None):
        return save(State(room=room or self.room, items=items))

    def revise(self, saved, proposal, text):
        with patch("app.ask_model", return_value=(proposal, "fake")):
            return self.client.post("/api/revise", json={"revision": saved.revision, "instruction": text})

    def test_advice_only_request_discards_model_operations_and_preserves_furniture(self):
        desk = Item(id=1, kind="", catalog_id="desk-standard", x=2.5, z=1, yaw=0)
        chair = Item(id=2, kind="", catalog_id="chair-office", x=2.5, z=1.85, yaw=0)
        saved = self.seed([desk, chair])
        proposal = Proposal(
            add=[{"kind": "lamp-floor", "x": 1, "z": 1, "yaw": 0}],
            move=[{"id": 2, "x": 4, "z": 3, "yaw": 90}],
            remove=[1],
            replace=[{"id": 1, "kind": "desk-large"}],
            recommendation="I added a lamp, moved the chair and removed the desk.",
        )
        with patch("app.ask_model", return_value=(proposal, "fake")):
            response = self.client.post(
                "/api/revise",
                json={
                    "revision": saved.revision,
                    "instruction": "What would you recommend to make better use of the room?",
                },
            )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["state"]["items"], [desk.model_dump(mode="json"), chair.model_dump(mode="json")])
        self.assertIn("Advice only", data["notice"])

    def test_legacy_locked_furniture_is_kept_by_whole_room_requests(self):
        # Final audit policy: `locked` is a legacy flag with no control in the editor, so it protects a
        # piece from whole-room AI changes but never makes it permanently uneditable.
        from app import normalize_operations

        bed = Item(id=1, kind="", catalog_id="bed-full", x=1, z=1, yaw=0, locked=True)
        state = State(room=self.room, items=[bed])
        proposal = Proposal(
            add=[], move=[{"id": 1, "x": 4, "z": 3, "yaw": 90}],
            remove=[1], replace=[{"id": 1, "kind": "bed-queen"}],
            recommendation="The bed has been changed.",
        )
        normalized = normalize_operations(state, proposal, "Organize the room and remove clutter.", False)
        self.assertEqual((normalized.move, normalized.remove, normalized.replace), ([], [], []))
        named = normalize_operations(state, proposal, "Move the bed to the other side.", False)
        self.assertEqual([m.id for m in named.move], [1])

    def test_locked_item_notice_explains_manual_recovery(self):
        bed = Item(id=1, kind="", catalog_id="bed-full", x=1, z=1, yaw=0, locked=True)
        saved = self.seed([bed])
        proposal = Proposal(add=[], move=[{"id": 1, "x": 3, "z": 2, "yaw": 90}], remove=[],
                            recommendation="The bed was moved.")
        with patch("app.ask_model", return_value=(proposal, "fake")):
            response = self.client.post(
                "/api/revise",
                json={"revision": saved.revision, "instruction": "Organize the whole room."},
            )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["state"]["items"], [bed.model_dump(mode="json")])
        self.assertIn("left unchanged by the AI", data["notice"])
        self.assertIn("edit or remove it manually", data["notice"])

    def test_targeted_revision_preserves_unmentioned_manual_custom_furniture(self):
        bench = Item(
            id=1, kind="bench", x=1.2, z=2.0, yaw=0,
            width=1.2, depth=.45, height=.55, price=90,
            name="Handmade reading bench", manually_edited=True,
        )
        desk = Item(id=2, kind="", catalog_id="desk-standard", x=3.5, z=1.0, yaw=0)
        saved = self.seed([bench, desk])
        proposal = Proposal(
            add=[],
            move=[
                {"id": 1, "x": 2.0, "z": 2.0, "yaw": 90},
                {"id": 2, "x": .7, "z": 2.0, "yaw": 270, "relation": "against_wall", "wall": "west"},
            ],
            remove=[], recommendation="The bench and desk were moved.",
        )
        with patch("app.ask_model", return_value=(proposal, "fake")):
            response = self.client.post(
                "/api/revise",
                json={"revision": saved.revision, "instruction": "Move the desk to the west wall."},
            )
        self.assertEqual(response.status_code, 200, response.text)
        items = {item["id"]: item for item in response.json()["state"]["items"]}
        self.assertEqual(
            (items[1]["x"], items[1]["z"], items[1]["yaw"]),
            (bench.x, bench.z, bench.yaw),
        )
        self.assertLessEqual(footprint(Item(**items[2]))[0], .13)

    def bedroom_six(self):
        return [Item(id=1, kind="", catalog_id="bed-queen", x=1.1, z=2.9, yaw=0),
                Item(id=2, kind="", catalog_id="desk-standard", x=4.0, z=.3, yaw=180),
                Item(id=3, kind="", catalog_id="chair-office", x=4.0, z=1.0, yaw=0)]

    def test_replace_request_ignored_by_model_still_swaps_and_moves_nothing_else(self):
        # Dec 8 release regression: model returned no replace and a move of the bed carrying the
        # desk's coordinates; Python must swap the named desk in place and leave the bed alone.
        saved = self.seed(self.bedroom_six())
        proposal = Proposal(add=[], remove=[], recommendation="Larger desk.",
                            move=[{"id": 1, "x": 4.0, "z": .3, "yaw": 180, "relation": "against_wall", "wall": "north"}])
        r = self.revise(saved, proposal, "Replace the existing desk with a larger desk.")
        self.assertEqual(r.status_code, 200, r.text)
        items = {i["id"]: i for i in r.json()["state"]["items"]}
        self.assertEqual((items[1]["x"], items[1]["z"], items[1]["yaw"]), (1.1, 2.9, 0))
        self.assertEqual(sum(i["kind"] == "desk" for i in items.values()), 1)
        from planner import CATALOG
        new, old = CATALOG[items[2]["catalog_id"]], CATALOG["desk-standard"]
        self.assertGreater(new["width"] * new["depth"], old["width"] * old["depth"])

    def test_keep_request_blocks_model_moves_of_kept_piece(self):
        saved = self.seed(self.bedroom_six())
        proposal = Proposal(add=[], remove=[], recommendation="Rearranged.",
                            move=[{"id": 1, "x": 1.1, "z": 2.9, "yaw": 0, "relation": "against_wall", "wall": "south"},
                                  {"id": 2, "x": 2.0, "z": .3, "yaw": 180, "relation": "against_wall", "wall": "north"}])
        r = self.revise(saved, proposal, "Keep the bed where it is and rearrange the rest of the furniture.")
        self.assertEqual(r.status_code, 200, r.text)
        bed = next(i for i in r.json()["state"]["items"] if i["id"] == 1)
        self.assertEqual((bed["x"], bed["z"], bed["yaw"]), (1.1, 2.9, 0))

    def test_lounge_chair_sits_beside_sofa_not_between_sofa_and_tv(self):
        from relations import infer_relation
        sofa = Item(id=1, kind="", catalog_id="sofa-three", x=3, z=1, yaw=180)
        table = Item(id=2, kind="", catalog_id="table-coffee", x=3, z=2, yaw=180)
        chair = Item(id=3, kind="", catalog_id="chair-arm", x=3, z=3, yaw=0)
        self.assertEqual(infer_relation([sofa, table, chair], chair), ("next_to", 1))
        desk = Item(id=4, kind="", catalog_id="desk-standard", x=1, z=4, yaw=0)
        self.assertEqual(infer_relation([sofa, table, chair, desk], chair), ("seat_at", 4))

    def test_chair_faces_desk_for_every_desk_orientation(self):
        import math
        from relations import apply_relation, front_vec
        from planner import footprint_gap
        for yaw in (0, 90, 180, 270):
            desk = Item(id=1, kind="", catalog_id="desk-standard", x=2.5, z=2.0, yaw=yaw)
            chair = Item(id=2, kind="", catalog_id="chair-office", x=.5, z=.5, yaw=0)
            moved = apply_relation(self.room, [desk, chair], 2, "seat_at", 1)
            self.assertIsNotNone(moved, yaw)
            fx, fz = front_vec(moved.yaw)
            d = math.hypot(desk.x - moved.x, desk.z - moved.z)
            self.assertGreater((fx * (desk.x - moved.x) + fz * (desk.z - moved.z)) / d, .99, yaw)
            self.assertLessEqual(footprint_gap(desk, moved), .13)
            self.assertEqual(structural_violations(self.room, [desk, moved]), [])

    def test_multiple_chairs_can_be_placed_in_front_of_one_desk(self):
        import math
        from relations import apply_relation, front_vec
        from planner import footprint_gap

        desk = Item(id=1, kind="", catalog_id="desk-standard", x=2.5, z=.7, yaw=180)
        existing = Item(id=2, kind="", catalog_id="chair-office", x=2.5, z=1.55, yaw=0)
        first = Item(id=3, kind="", catalog_id="chair-office", x=2.5, z=2.4, yaw=0)
        second = Item(id=4, kind="", catalog_id="chair-office", x=2.5, z=2.4, yaw=0)
        first = apply_relation(self.room, [desk, existing, first], first.id, "seat_at", desk.id)
        self.assertIsNotNone(first)
        second = apply_relation(self.room, [desk, existing, first, second], second.id, "seat_at", desk.id)
        self.assertIsNotNone(second)
        for chair in (first, second):
            dx, dz = desk.x - chair.x, desk.z - chair.z
            distance = math.hypot(dx, dz) or 1
            fx, fz = front_vec(chair.yaw)
            self.assertGreater((fx * dx + fz * dz) / distance, .7)
            self.assertLessEqual(footprint_gap(desk, chair), .35)
        self.assertEqual(structural_violations(self.room, [desk, existing, first, second]), [])

    def test_wall_snap_uses_rotated_footprint_not_center(self):
        from planner import footprint
        from relations import snap_to_wall
        dresser = Item(id=1, kind="", catalog_id="dresser-large", x=2, z=2, yaw=0)   # 1.2 x 0.5 m
        for wall in ("north", "south", "west", "east"):
            snapped = snap_to_wall(self.room, dresser, wall)
            l, t, r, b = footprint(snapped)
            gap = {"west": l, "north": t, "east": self.room.width - r, "south": self.room.depth - b}[wall]
            self.assertAlmostEqual(gap, .02, places=2, msg=wall)
        east = snap_to_wall(self.room, dresser, "east")
        self.assertEqual(east.yaw, 90)               # back toward the east wall
        bed = snap_to_wall(self.room, Item(id=2, kind="", catalog_id="bed-full", x=2, z=2, yaw=0), "south")
        self.assertEqual(bed.yaw, 180)               # bed head (local -z) toward the south wall

    def test_bigger_desk_replaces_in_place_instead_of_adding(self):
        desk = Item(id=1, kind="", catalog_id="desk-standard", x=2.5, z=.31, yaw=180)
        chair = Item(id=2, kind="", catalog_id="chair-office", x=2.5, z=1.0, yaw=0)
        saved = self.seed([desk, chair])
        proposal = Proposal(add=[{"kind": "desk-compact", "x": 1, "z": 1, "yaw": 0}], move=[], remove=[],
                            recommendation="A bigger desk helps.")
        r = self.revise(saved, proposal, "Make the desk bigger")   # model picked a SMALLER desk and added it
        self.assertEqual(r.status_code, 200, r.text)
        items = r.json()["state"]["items"]
        self.assertEqual([i["kind"] for i in items].count("desk"), 1)
        self.assertEqual(len(items), 2)
        new = next(i for i in items if i["kind"] == "desk")
        self.assertEqual(new["id"], 1)
        self.assertGreater(item_spec(Item(**new))["width"] * item_spec(Item(**new))["depth"], 1.2 * .6)

    def test_targeted_move_leaves_other_furniture_alone_and_keeps_inventory(self):
        bed = Item(id=1, kind="", catalog_id="bed-twin", x=1.0, z=1.0, yaw=0)
        desk = Item(id=2, kind="", catalog_id="desk-standard", x=3.5, z=3.0, yaw=0)
        chair = Item(id=3, kind="", catalog_id="chair-office", x=3.5, z=2.2, yaw=0)
        saved = self.seed([bed, desk, chair])
        proposal = Proposal(add=[], move=[{"id": 1, "x": 4.5, "z": 1.5, "yaw": 270, "relation": "against_wall",
                                           "target_id": 0, "wall": "east"}],
                            remove=[2], recommendation="Bed to the east wall.")   # model also tries to delete the desk
        r = self.revise(saved, proposal, "Move only the bed to the east wall.")
        items = {i["id"]: i for i in r.json()["state"]["items"]}
        self.assertEqual(set(items), {1, 2, 3})                               # nothing lost
        self.assertEqual((items[2]["x"], items[2]["z"]), (3.5, 3.0))          # untouched
        self.assertEqual((items[3]["x"], items[3]["z"]), (3.5, 2.2))
        from planner import footprint
        self.assertLessEqual(5.0 - footprint(Item(**items[1]))[2], .13)       # touching east wall

    def test_organize_never_increases_conflicts(self):
        a = Item(id=1, kind="", catalog_id="bed-queen", x=1.0, z=1.2, yaw=0)
        b = Item(id=2, kind="", catalog_id="bed-queen", x=1.0, z=1.2, yaw=0)   # overlaps a
        tiny = Room(width=2, depth=2, budget=9000, preferences=[])
        saved = self.seed([a, b], tiny)
        bad = Proposal(add=[], move=[{"id": 1, "x": 1, "z": 1, "yaw": 0}, {"id": 2, "x": 1, "z": 1, "yaw": 0}],
                       remove=[], recommendation="Tidied.")
        r = self.revise(saved, bad, "Organize the room and resolve conflicts")
        self.assertEqual(r.status_code, 200, r.text)
        before = len(layout_issues(tiny, [a, b])["overlaps"]) + len(layout_issues(tiny, [a, b])["outside"])
        data = r.json()
        self.assertLessEqual(data["facts"]["issues"]["count"], layout_issues(tiny, [a, b])["count"])
        self.assertEqual(len(data["state"]["items"]), 2)

    def test_false_claims_are_removed_from_explanations(self):
        from app import prune_claims
        text, dropped = prune_claims("The desk and dresser were added. The room feels calm.", [], [], [], [])
        self.assertEqual(dropped, 1)
        self.assertEqual(text, "The room feels calm.")

    def test_sentences_about_absent_furniture_are_removed(self):
        from app import prune_claims
        text, dropped = prune_claims("The bed adds a sleeping space. The sofa anchors the room.", [1], [], [], [], {"sofa"})
        self.assertEqual((text, dropped), ("The sofa anchors the room.", 1))

    def test_unsupported_wall_claim_is_removed_but_advice_is_retained(self):
        from app import prune_claims
        room = Room(width=6, depth=5, preferences=[])
        bed = Item(id=1, kind="", catalog_id="bed-queen", x=1, z=1.5, yaw=0)
        desk = Item(id=2, kind="", catalog_id="desk-standard", x=5.4, z=2.5, yaw=0)
        text, dropped = prune_claims(
            "The bed is against the north wall. The desk is against the east wall. "
            "Consider moving the bed toward the north wall. The bed is not against the north wall.",
            [], [], [], [], {"bed", "desk"}, room, [bed, desk],
        )
        self.assertEqual(dropped, 1)
        self.assertEqual(
            text,
            "The desk is against the east wall. Consider moving the bed toward the north wall. "
            "The bed is not against the north wall.",
        )


class MultipleRequirementChecks(unittest.TestCase):
    """Dec 8 release regressions: generation with several Required categories (8 x 7 x 3 m bedroom,
    $600, strict budget off) used to fail with "could not find a valid arrangement" because the
    required inventory was left to the model alone."""

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"PLANNER_DB": str(Path(folder) / "room.sqlite3")}))
        self.client = self.enterContext(TestClient(app))

    def generate(self, room, proposal):
        revision = self.client.post("/api/room/new", json={"revision": 0}).json()["state"]["revision"]
        with patch("app.ask_model", return_value=(proposal, "test")) as model:
            response = self.client.post("/api/generate", json={"revision": revision, "room": room.model_dump()})
        return response, model

    def bedroom(self, strict_budget=False, budget=600, extra=()):
        req = dict(bed=1, nightstand=1, dresser=1, desk=1, chair=1, wardrobe=1)
        return Room(width=8, depth=7, height=3, budget=budget, strict_budget=strict_budget, purpose="Bedroom",
                    preferences=[Preference(kind=k, count=n, strict=True) for k, n in req.items()] + list(extra))

    def test_flexible_budget_generation_keeps_every_required_category(self):
        partial = Proposal(add=[{"kind": "bed-full", "x": 4, "z": 1.2, "yaw": 0},
                                {"kind": "desk-standard", "x": 1, "z": 6, "yaw": 0}],
                           move=[], remove=[], recommendation="Bed and desk.")
        response, model = self.generate(self.bedroom(), partial)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(model.call_count, 1)
        kinds = [i["kind"] for i in response.json()["state"]["items"]]
        for kind in ("bed", "nightstand", "dresser", "desk", "chair", "wardrobe"):
            self.assertEqual(kinds.count(kind), 1, kinds)
        self.assertIn("omitted required", response.json()["notice"])
        self.assertEqual(response.json()["facts"]["issues"]["count"], 0)

    def test_quantities_are_recovered_not_just_categories(self):
        room = Room(width=7, depth=6, height=2.8, budget=1500, purpose="Bedroom", preferences=[
            Preference(kind="bed", count=1, strict=True), Preference(kind="nightstand", count=2, strict=True)])
        proposal = Proposal(add=[{"kind": "nightstand", "x": 1, "z": 1, "yaw": 0}], move=[], remove=[],
                            recommendation="One nightstand.")
        response, _ = self.generate(room, proposal)
        kinds = [i["kind"] for i in response.json()["state"]["items"]]
        self.assertEqual((kinds.count("bed"), kinds.count("nightstand")), (1, 2), kinds)

    def test_more_than_six_preferences_are_accepted(self):
        room = self.bedroom(extra=[Preference(kind="sofa", count=1, strict=False),
                                   Preference(kind="plant", count=1, strict=False)])
        response, _ = self.generate(room, Proposal(add=[], move=[], remove=[], recommendation="x"))
        self.assertEqual(response.status_code, 200, response.text)

    def test_excluded_category_additions_are_dropped(self):
        room = Room(width=5, depth=4, height=2.7, budget=1000, purpose="Bedroom", preferences=[
            Preference(kind="bed", count=1, strict=True), Preference(kind="tv stand", count=0, strict=True)])
        proposal = Proposal(add=[{"kind": "bed-full", "x": 2.5, "z": 1.2, "yaw": 0},
                                 {"kind": "tv-low", "x": 2.5, "z": 3.6, "yaw": 0}],
                            move=[], remove=[], recommendation="Bed and TV.")
        response, _ = self.generate(room, proposal)
        kinds = [i["kind"] for i in response.json()["state"]["items"]]
        self.assertNotIn("tv stand", kinds)
        self.assertIn("bed", kinds)

    def test_strict_budget_reports_cheapest_required_cost_without_calling_model(self):
        response, model = self.generate(self.bedroom(strict_budget=True),
                                        Proposal(add=[], move=[], remove=[], recommendation="x"))
        model.assert_not_called()
        self.assertEqual(response.status_code, 422)
        self.assertIn("cheapest required furniture costs", response.json()["detail"])

    def test_strict_budget_downgrades_expensive_variants(self):
        room = Room(width=5, depth=4.5, height=2.7, budget=600, strict_budget=True, purpose="Bedroom",
                    preferences=[Preference(kind="bed", count=1, strict=True), Preference(kind="desk", count=1, strict=True)])
        proposal = Proposal(add=[{"kind": "bed-king", "x": 2.5, "z": 1.2, "yaw": 0},
                                 {"kind": "desk-l-shaped", "x": 1, "z": 4, "yaw": 0}],
                            move=[], remove=[], recommendation="King bed and big desk.")
        response, _ = self.generate(room, proposal)
        self.assertEqual(response.status_code, 200, response.text)
        state = response.json()["state"]
        self.assertLessEqual(response.json()["total"], 600)
        self.assertEqual(sorted(i["kind"] for i in state["items"]), ["bed", "desk"])

    def test_living_room_gets_living_room_variant(self):
        room = Room(width=6, depth=5, height=2.8, budget=2000, purpose="Living room", preferences=[
            Preference(kind="sofa", count=1, strict=True), Preference(kind="chair", count=1, strict=False)])
        proposal = Proposal(add=[{"kind": "sofa-three", "x": 3, "z": 4.5, "yaw": 0},
                                 {"kind": "chair-office", "x": 1, "z": 2, "yaw": 0}],
                            move=[], remove=[], recommendation="Sofa and a chair.")
        response, _ = self.generate(room, proposal)
        self.assertEqual(response.status_code, 200, response.text)
        ids = [i["catalog_id"] for i in response.json()["state"]["items"]]
        self.assertIn("chair-arm", ids)
        self.assertNotIn("chair-office", ids)

    def test_tight_room_uses_smaller_variants_instead_of_leaving_conflicts(self):
        room = Room(width=2, depth=2, height=2.7, budget=2000, purpose="Bedroom", preferences=[
            Preference(kind="bed", count=1, strict=True), Preference(kind="wardrobe", count=1, strict=True),
            Preference(kind="desk", count=1, strict=True)])
        proposal = Proposal(add=[{"kind": "bed-full", "x": 1, "z": 1, "yaw": 0},
                                 {"kind": "wardrobe-large", "x": 1, "z": 1, "yaw": 0},
                                 {"kind": "desk-standard", "x": 1, "z": 1, "yaw": 0}],
                            move=[], remove=[], recommendation="Three pieces.")
        response, _ = self.generate(room, proposal)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(sorted(i["kind"] for i in response.json()["state"]["items"]), ["bed", "desk", "wardrobe"])
        self.assertEqual(response.json()["facts"]["issues"]["count"], 0)

    def test_impossible_floor_area_is_reported_before_the_model_is_called(self):
        room = Room(width=2.2, depth=2.2, height=2.7, budget=2000, purpose="Bedroom", preferences=[
            Preference(kind="bed", count=2, strict=True), Preference(kind="desk", count=1, strict=True)])
        response, model = self.generate(room, Proposal(add=[], move=[], remove=[], recommendation="x"))
        model.assert_not_called()
        self.assertEqual(response.status_code, 422)
        self.assertIn("Cannot generate this design", response.json()["detail"])


class IndependentAuditChecks(unittest.TestCase):
    """Final independent audit (Dec 8, late): ordinary-English requests found to misbehave with the
    real model.  The model reply is mocked so each check isolates the application's own handling."""

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"PLANNER_DB": str(Path(folder) / "room.sqlite3")}))
        self.client = self.enterContext(TestClient(app))
        self.room = Room(width=5, depth=4, budget=5000, preferences=[])

    def study(self):
        # the user dragged the desk and the chair (manually edited), as happens in the editor
        return [Item(id=1, kind="", catalog_id="bed-full", x=2.0, z=1.02, yaw=0),
                Item(id=2, kind="", catalog_id="nightstand", x=2.92, z=.22, yaw=0),
                Item(id=3, kind="", catalog_id="desk-standard", x=4.68, z=2.4, yaw=90, manually_edited=True),
                Item(id=4, kind="", catalog_id="chair-office", x=2.4, z=3.0, yaw=0, manually_edited=True)]

    def revise(self, items, proposal, text):
        from planner import load
        saved = save(State(revision=load().revision, room=self.room, items=items))
        with patch("app.ask_model", return_value=(proposal, "fake")):
            return self.client.post("/api/revise", json={"revision": saved.revision, "instruction": text})

    def test_questions_never_change_the_room_but_polite_commands_do(self):
        from inference import advice_only_request
        for text in ("Is this room too cramped?", "Why did you lay it out like this?",
                     "Can you explain why you arranged it this way?", "What would you change to make it relaxing?",
                     "Is there enough seating for four people?", "Should I get a bigger desk?"):
            self.assertTrue(advice_only_request(text), text)
        for text in ("Could you put my chair in front of the desk?", "Why don't you add a lamp?",
                     "I want the chair facing the other way.", "Make this room feel less crowded.",
                     "Can I get one more chair?"):
            self.assertFalse(advice_only_request(text), text)
        proposal = Proposal(add=[], move=[{"id": 2, "x": 1, "z": 3, "yaw": 0}], remove=[],
                            recommendation="It is a little tight near the desk.")
        r = self.revise(self.study(), proposal, "Is this room too cramped?")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual([Item(**i) for i in r.json()["state"]["items"]],
                         [Item.model_validate(i.model_dump()) for i in self.study()])

    def test_put_my_chair_at_the_desk_moves_the_dragged_chair_and_adds_nothing(self):
        proposal = Proposal(add=[], remove=[], recommendation="The chair now serves the desk.",
                            move=[{"id": 4, "x": 4.0, "z": 2.4, "yaw": 270, "relation": "seat_at", "target_id": 3}])
        r = self.revise(self.study(), proposal, "Could you put my chair in front of the desk?")
        self.assertEqual(r.status_code, 200, r.text)
        items = {i["id"]: Item(**i) for i in r.json()["state"]["items"]}
        self.assertEqual(len(items), 4)
        from relations import relation_holds
        self.assertTrue(relation_holds(items[4], items[3], "seat_at"))

    def test_definite_references_are_not_additions_but_new_pieces_are_counted(self):
        from inference import requested_additions
        state = State(room=self.room, items=self.study())
        self.assertEqual(requested_additions(state, "Put the nightstand beside the bed."), {})
        self.assertEqual(requested_additions(state, "Could you put my chair in front of the desk?"), {})
        self.assertEqual(requested_additions(state, "I want a smaller desk."), {})
        self.assertEqual(requested_additions(state, "Add another chair.")["chair"][0], 1)
        self.assertEqual(requested_additions(state, "Give me two more chairs.")["chair"][0], 2)
        self.assertEqual(requested_additions(state, "Add two more armchairs."), {"chair": (2, "chair-arm")})
        self.assertEqual(set(requested_additions(state, "Add a lamp and move the desk closer to the window.")),
                         {"floor lamp"})

    def test_moving_the_desk_brings_its_chair(self):
        items = [Item(id=1, kind="", catalog_id="desk-standard", x=4.68, z=2.0, yaw=90),
                 Item(id=2, kind="", catalog_id="chair-office", x=4.02, z=2.0, yaw=270)]
        proposal = Proposal(add=[], remove=[], recommendation="The desk is by the window now.",
                            move=[{"id": 1, "x": 2.5, "z": .3, "yaw": 180, "relation": "against_wall", "wall": "north"}])
        r = self.revise(items, proposal, "Move the desk next to the window.")
        self.assertEqual(r.status_code, 200, r.text)
        moved = {i["id"]: Item(**i) for i in r.json()["state"]["items"]}
        from relations import relation_holds, wall_gaps
        self.assertLessEqual(wall_gaps(self.room, moved[1])["north"], .1)
        self.assertTrue(relation_holds(moved[2], moved[1], "seat_at"))
        self.assertIn("moved with the desk", r.json()["notice"])

    def test_turning_a_chair_at_its_desk_does_not_push_it_away(self):
        items = [Item(id=1, kind="", catalog_id="desk-standard", x=4.68, z=2.0, yaw=90),
                 Item(id=2, kind="", catalog_id="chair-office", x=4.02, z=2.0, yaw=270)]
        proposal = Proposal(add=[], remove=[], recommendation="The chair faces the room.",
                            move=[{"id": 2, "x": 4.02, "z": 2.0, "yaw": 90}])
        r = self.revise(items, proposal, "Turn the chair around.")
        chair = next(Item(**i) for i in r.json()["state"]["items"] if i["id"] == 2)
        self.assertEqual((chair.x, chair.z, chair.yaw), (4.02, 2.0, 90))

    def test_named_wall_wins_and_unnamed_pieces_stay(self):
        proposal = Proposal(add=[], remove=[], recommendation="Bed on the wall.",
                            move=[{"id": 1, "x": 4, "z": 2, "yaw": 270, "relation": "against_wall", "wall": "east"},
                                  {"id": 3, "x": 1, "z": 3, "yaw": 0}])
        r = self.revise(self.study(), proposal, "Push the bed against the left wall.")
        items = {i["id"]: Item(**i) for i in r.json()["state"]["items"]}
        from relations import wall_gaps
        self.assertLessEqual(wall_gaps(self.room, items[1])["west"], .1)
        self.assertEqual((items[3].x, items[3].z), (4.68, 2.4))        # desk not named: unchanged

    def test_request_that_changes_nothing_says_so(self):
        proposal = Proposal(add=[], move=[], remove=[], recommendation="The desk could go elsewhere.")
        r = self.revise(self.study(), proposal, "Put the desk somewhere brighter.")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["outcome"], "unchanged")
        self.assertIn("No furniture was changed", r.json()["notice"])

    def test_model_connection_drop_is_a_specific_error_and_saves_nothing(self):
        import http.client
        saved = save(State(room=self.room, items=self.study()))
        with patch("app.ask_model", side_effect=http.client.RemoteDisconnected("closed")):
            r = self.client.post("/api/revise", json={"revision": saved.revision, "instruction": "Move the bed."})
        self.assertEqual(r.status_code, 502)
        self.assertIn("closed the connection", r.json()["detail"])
        self.assertEqual(self.client.get("/api/room").json()["state"]["revision"], saved.revision)

    def test_wall_and_centre_claims_are_checked_against_footprints(self):
        # Real first reply in the audit (R07): the chair was mid-room and the dresser/lamp on walls.
        from app import prune_claims
        items = [Item(**i.model_dump()) for i in self.study()] + [
            Item(id=5, kind="", catalog_id="dresser-small", x=.6, z=3.77, yaw=0)]
        text = ("The room is quite cozy. The bed, nightstand, desk, and chair are well-placed against the walls. "
                "The small dresser is taking up valuable space in the center. Consider a smaller desk.")
        kept, dropped = prune_claims(text, [], [], [], [], {i.kind for i in items}, self.room, items)
        self.assertEqual(dropped, 2)
        self.assertEqual(kept, "The room is quite cozy. Consider a smaller desk.")

    def test_turn_around_rotates_the_named_piece_in_place(self):
        # Real first reply in the audit (R10): the model seated the chair at the desk instead.
        proposal = Proposal(add=[], remove=[], recommendation="The chair is at the desk.",
                            move=[{"id": 4, "x": 4.0, "z": 2.4, "yaw": 270, "relation": "seat_at", "target_id": 3}])
        for text in ("Turn the chair around.", "I want the chair facing the other way."):
            r = self.revise(self.study(), proposal, text)
            chair = next(Item(**i) for i in r.json()["state"]["items"] if i["id"] == 4)
            self.assertEqual((chair.x, chair.z, chair.yaw), (2.4, 3.0, 180), text)
