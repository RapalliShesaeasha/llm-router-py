import pytest

from llm_router.policies import mock_only_policy
from llm_router.providers import MockProvider
from llm_router.router import Router


@pytest.fixture
def mock_router() -> Router:
    return Router(providers=[MockProvider()], policy=mock_only_policy())
