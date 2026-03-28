"""
conftest.py
===========
Pytest configuration and fixtures for the test suite.
"""

import pytest
import asyncio
import sys
import os
import logging
import importlib.util

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Disable noisy loggers during tests
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("core.logger").setLevel(logging.ERROR)
logging.getLogger("weaviate").setLevel(logging.WARNING)

# Configure pytest-asyncio when available
pytest_plugins = ("pytest_asyncio",) if importlib.util.find_spec("pytest_asyncio") else ()


@pytest.fixture
def event_loop():
    """Create an event loop for async tests."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def async_client():
    """Async HTTP client fixture for testing."""
    import httpx
    
    async with httpx.AsyncClient(base_url="http://localhost:8000") as client:
        yield client
