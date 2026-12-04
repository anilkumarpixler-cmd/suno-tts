import pytest

from app.services import story_stream


@pytest.fixture(autouse=True)
def _no_saved_stories_between_tests():
    # Saved stories are remembered in memory: one test must not see another's.
    story_stream._saved_stories.clear()
    yield
    story_stream._saved_stories.clear()
