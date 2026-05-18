import os

# Enable the pytester plugin for integration tests.
pytest_plugins = ["pytester"]

# Ensure a dummy API key is set so the plugin doesn't raise UsageError
# during collection of unit tests (which mock the judge anyway).
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")
