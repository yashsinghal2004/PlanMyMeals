"""Unknown allergen information is never presented as a clean bill of health, and provenance travels with a food."""

from __future__ import annotations

from planmymeals.agents import presenters
from planmymeals.agents.offline_graph import _diet_verdict
from planmymeals.api.schemas import FoodOut


def unknown(catalog):
    return catalog.get("f039").model_copy(update={"allergens_known": False})  # Steamed Rice, none listed


def test_unknown_allergens_are_said_to_be_unknown(catalog):
    food = unknown(catalog)
    assert "can't confirm" in _diet_verdict("is it gluten-free?", food)
    assert "unknown" in _diet_verdict("is it gluten-free?", food)
    text = presenters.food_info_text(food, [])
    assert "Allergens: unknown." in text and "No common allergens" not in text
    assert FoodOut.of(food).allergen_status == "unknown"


def test_bundled_rows_are_labelled_unverified_per_serving(client):
    client.headers["Authorization"] = (
        "Bearer "
        + client.post("/api/v1/auth/register", json={"email": "p@example.com", "password": "password123"}).json()[
            "access_token"
        ]
    )
    food = client.get("/api/v1/foods/search", params={"q": "dal tadka"}).json()[0]
    assert (food["verification"], food["serving_basis"], food["allergen_status"]) == (
        "sample", "per_serving", "declared"
    )  # fmt: skip
    assert food["source"] and food["serving_g"] == 200
