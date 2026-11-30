from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from planmymeals.api.app import create_app
from planmymeals.core.config import PACKAGE_DIR, Settings
from planmymeals.data.catalog import FoodCatalog
from planmymeals.domain.models import ActivityLevel, GoalType, Profile, Sex


@pytest.fixture(scope="session")
def catalog() -> FoodCatalog:
    return FoodCatalog.from_csv(PACKAGE_DIR / "data" / "foods.csv")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        env="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        checkpoint_path=str(tmp_path / "checkpoints.sqlite"),
        jwt_secret="test-secret-test-secret-test-secret",
        llm_provider="rule_based",
        rate_limit_per_minute=10_000,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def auth_client(client):
    res = client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": "password123"})
    assert res.status_code == 201
    client.headers["Authorization"] = f"Bearer {res.json()['access_token']}"
    return client


@pytest.fixture
def adult_profile() -> Profile:
    return Profile(
        age=28,
        sex=Sex.MALE,
        weight_kg=80,
        height_cm=178,
        activity_level=ActivityLevel.MODERATE,
        goal_type=GoalType.LOSE,
    )
