from __future__ import annotations

import pytest

from planmymeals.domain.models import Allergen, Diet
from planmymeals.retrieval.hybrid import HybridRetriever, resolve
from planmymeals.retrieval.text import tokenize


def test_catalog_integrity(catalog):
    assert len(catalog) >= 100
    ids = [f.id for f in catalog]
    assert len(ids) == len(set(ids))


def test_catalog_diet_labels_are_consistent_with_allergens(catalog):
    animal = {Allergen.DAIRY, Allergen.EGG, Allergen.FISH, Allergen.SHELLFISH}
    for f in catalog:
        if f.diet == Diet.VEGAN:
            assert not (f.allergens & animal), f"{f.name} labelled vegan but has {f.allergens}"
        if f.diet == Diet.VEGETARIAN:
            assert not (f.allergens & {Allergen.FISH, Allergen.SHELLFISH}), f.name
        assert f.meal_types, f"{f.name} has no meal types"


def test_catalog_macros_are_energy_consistent(catalog):
    """4P + 4C + 9F should explain the calories (loose tolerance: fibre/rounding)."""
    for f in catalog:
        m = f.macros
        est = 4 * m.protein_g + 4 * m.carbs_g + 9 * m.fat_g
        if m.calories >= 40:
            assert abs(est - m.calories) / m.calories < 0.30, f"{f.name}: {est:.0f} vs {m.calories}"


def test_tokenizer_normalises_plurals_and_stopwords():
    assert tokenize("2 Rotis") == ["2", "roti"]
    assert tokenize("a bowl of Dal") == ["dal"]
    assert tokenize("Hummus") == ["hummus"]


@pytest.fixture(scope="module")
def retriever(catalog):
    return HybridRetriever(catalog)


@pytest.mark.parametrize(
    "query,expected",
    [
        ("chapati", "Plain Roti"),
        ("rotis", "Plain Roti"),
        ("chole", "Chana Masala"),
        ("paner", "Paneer"),  # typo
        ("scrambled egg", "Scrambled Eggs"),
        ("dosa", "Plain Dosa"),
        ("idly", "Idli"),
        ("curd", "Curd"),
    ],
)
async def test_search_finds_expected_food(retriever, query, expected):
    hits = await retriever.search(query, k=3)
    assert expected in [h.food.name for h in hits], [h.food.name for h in hits]


async def test_generic_query_is_ambiguous_exact_alias_is_not(retriever):
    assert resolve(await retriever.search("chicken", k=6)).status == "ambiguous"
    exact = resolve(await retriever.search("boiled egg", k=6))
    assert exact.status == "resolved" and exact.best.food.name == "Boiled Egg"


async def test_gibberish_is_not_found(retriever):
    assert resolve(await retriever.search("xqzvw", k=6)).status == "not_found"


async def test_allowed_filter_is_enforced(retriever, catalog):
    vegan = catalog.allowed_for(Diet.VEGAN, [])
    hits = await retriever.search("egg", k=10, allowed=vegan)
    assert all(h.food.diet == Diet.VEGAN for h in hits)


class _StubEmbedder:
    """Deterministic 'embedder' to test dense fusion without the network."""

    async def embed(self, texts):
        return [[float("paneer" in t.lower()), float("egg" in t.lower()), 0.1] for t in texts]


async def test_dense_signal_is_fused_when_available(catalog):
    r = HybridRetriever(catalog, _StubEmbedder())
    await r.build()
    assert r._vectors is not None
    hits = await r.search("paneer", k=3)
    assert hits[0].food.name.startswith("Paneer") or "Paneer" in hits[0].food.name


async def test_embedder_failure_degrades_to_lexical(catalog):
    class Broken:
        async def embed(self, texts):
            raise RuntimeError("down")

    r = HybridRetriever(catalog, Broken())
    await r.build()
    assert r._vectors is None
    assert await r.search("dal", k=3)


async def test_single_shared_token_does_not_auto_resolve(retriever):
    """ "ice cream" shares only "cream" with "Full cream milk": ask the user, never guess silently."""
    res = resolve(await retriever.search("ice cream", k=6))
    assert res.status != "resolved"


async def test_unrelated_foods_are_rejected(retriever):
    for q in ("sushi", "tacos", "ramen", "lasagna"):
        assert resolve(await retriever.search(q, k=6)).status == "not_found", q
