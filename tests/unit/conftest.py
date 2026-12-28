"""Unit tests run against a throwaway Postgres, never the real database.

`DATABASE_URL` is replaced before the app is imported, and tables are emptied
before each test, so the target must be a database whose name ends in `_test`.
"""
import os

import pytest

TEST_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ai_news_test"
)
if not TEST_URL.split("?")[0].endswith("_test"):
    raise RuntimeError("TEST_DATABASE_URL must name a database ending in _test")
os.environ["DATABASE_URL"] = TEST_URL
os.environ["ENVIRONMENT"] = "LOCAL"
os.environ["MY_EMAIL"] = "reader@example.com"
os.environ["GROQ_API_KEY"] = "test"

from app.agent import base as agent_base  # noqa: E402
from app.database import Base, engine, get_session  # noqa: E402
from app.database.migrate import main as migrate  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def schema():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    migrate()


@pytest.fixture(autouse=True)
def clean(schema, monkeypatch):
    with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())
    monkeypatch.setattr(agent_base, "_active_model", None)
    monkeypatch.setattr(agent_base.BaseAgent._chat.retry, "sleep", lambda _: None)
    monkeypatch.setattr("app.scrapers.base.time.sleep", lambda _: None)
    # Tests never reach a real model: agents built without a fake client fail.
    monkeypatch.setattr(agent_base, "OpenAI", lambda **_: None)


@pytest.fixture
def db():
    with get_session() as session:
        yield session
