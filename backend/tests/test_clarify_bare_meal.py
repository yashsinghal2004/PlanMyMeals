"""A verb-less "X and Y for dinner" is asked about before anything is saved."""

from __future__ import annotations

import pytest

from planmymeals.llm.rule_based import bare_meal
from test_reliability import app_with, one, rows, send  # noqa: F401 - app_with is a fixture


@pytest.mark.parametrize(
    "message",
    [
        "I didn't have chawal and daal for dinner",
        "should I have dal for dinner?",
        "can we do rice for dinner",
        "suggest something for dinner",
        "make me a plan for lunch",
        "I want dal for dinner",
        "rice or roti for dinner",
        "no rice for dinner",
        "dal chawal tomorrow for lunch",
        "maine roti nahi khayi for dinner",
    ],
)
def test_requests_questions_and_negations_are_not_food_lists(message):
    assert bare_meal(message) is None


def test_the_word_dal_offers_the_other_dals_and_saves_nothing_first(app_with, settings):  # noqa: F811
    c = app_with()
    events = send(c, "chawal and daal for dinner")
    assert rows(settings) == []
    rice = one(events, "clarify")
    assert rice["query"] == "chawal" and len(rice["options"]) == 1
    cid = one(events, "conversation")["id"]
    events = send(c, "1", conversation_id=cid)
    dal = one(events, "clarify")
    assert [o["label"].split(" (")[0] for o in dal["options"]] == ["Dal Tadka", "Dal Makhani", "Moong Dal"]
    send(c, "2", conversation_id=cid)
    assert rows(settings) == [("Steamed Rice", 1.0), ("Dal Makhani", 1.0)]


def test_a_list_with_an_unknown_food_is_not_half_asked(app_with, settings):  # noqa: F811
    c = app_with()
    events = send(c, "sushi platter and daal for dinner")
    assert not [e for e in events if e["type"] == "clarify"] and rows(settings) == []


def test_every_typed_food_is_asked_about_or_none_is(app_with, settings):  # noqa: F811
    """One typed item can resolve to two foods ("idli with sambar"): none of them may be dropped."""
    c = app_with()
    events = send(c, "idli with sambar and daal for dinner")
    cid = one(events, "conversation")["id"]
    for _ in range(4):
        send(c, "1", conversation_id=cid)
    saved = [name for name, _ in rows(settings)]
    assert saved == [] or {"Idli", "Sambar", "Dal Tadka"} <= set(saved), saved
