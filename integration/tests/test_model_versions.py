"""Regression tests for the xgboost-cpu distribution compatibility fix."""
import importlib.metadata as metadata
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict as p


class ModelVersionTests(unittest.TestCase):
    @staticmethod
    def cpu_only_metadata(name):
        if name == "xgboost":
            raise metadata.PackageNotFoundError(name)
        if name in {"xgboost-cpu", "scikit-learn"}:
            return {"xgboost-cpu": "3.1.3", "scikit-learn": "1.8.0"}[name]
        return "test"

    def test_cpu_distribution_runtime_version(self):
        with patch.dict(sys.modules, {"xgboost": SimpleNamespace(__version__="3.1.3")}), \
             patch.object(p.metadata, "version", side_effect=self.cpu_only_metadata):
            self.assertEqual(p.model_package_version("xgboost"), "3.1.3")
            versions = p.package_versions()
            self.assertEqual(versions["xgboost"], "3.1.3")
            self.assertIsNone(versions["distribution:xgboost"])
            self.assertEqual(versions["distribution:xgboost-cpu"], "3.1.3")

    def test_wrong_runtime_version_rejected_before_loading(self):
        with patch.dict(sys.modules, {"xgboost": SimpleNamespace(__version__="3.1.2")}), \
             patch.object(p.metadata, "version", side_effect=self.cpu_only_metadata), \
             patch.object(p.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "xgboost version must be 3.1.3"):
                p.load_models(Path("unused"))
            load.assert_not_called()

    def test_missing_runtime_rejected_before_loading(self):
        with patch.dict(sys.modules, {"xgboost": None}), \
             patch.object(p.metadata, "version", side_effect=self.cpu_only_metadata), \
             patch.object(p.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "xgboost is unavailable"):
                p.load_models(Path("unused"))
            load.assert_not_called()

    def test_other_model_package_version_still_checked(self):
        with patch.object(p.metadata, "version", return_value="0.0"), \
             patch.object(p.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "scikit-learn version must be 1.8.0"):
                p.load_models(Path("unused"))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
