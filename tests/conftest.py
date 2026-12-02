"""Global pytest fixtures preventing offline tests from accidentally calling live external websites."""
import os

# Prevent live Wikipedia/DuckDuckGo/CoinGecko HTTP requests during CI & unit tests.
# Tests exercising AWI use deterministic mock/stub providers or MockTransport.
os.environ.setdefault("GAJAHMADA_AWI_OFFLINE", "1")
