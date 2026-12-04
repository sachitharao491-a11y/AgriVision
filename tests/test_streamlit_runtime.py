"""Tests Streamlit's actual resource cache; model loading is mocked here."""

import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is not installed")
class StreamlitResourceCacheTests(unittest.TestCase):
    def test_get_model_reuses_cached_resource(self):
        from agrivision.streamlit_runtime import get_model

        get_model.clear()
        sentinel_model = object()
        try:
            with patch("agrivision.streamlit_runtime.load_model", return_value=sentinel_model) as loader:
                self.assertIs(get_model(), sentinel_model)
                self.assertIs(get_model(), sentinel_model)
                loader.assert_called_once_with()
        finally:
            get_model.clear()


if __name__ == "__main__":
    unittest.main()
