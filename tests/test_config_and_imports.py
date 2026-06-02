import importlib

import pytest

from traffic_accident.config import AccidentConfig
from traffic_accident.constants import FEATURE_DIM_TOTAL


def test_feature_dimension_matches_notebook_layout():
    assert FEATURE_DIM_TOTAL == 1538


def test_default_config_uses_notebook_hyperparameters():
    config = AccidentConfig()
    assert config.frame_sample_rate == 5
    assert config.img_size == 224
    assert config.batch_size == 32
    assert config.max_epochs == 30
    assert config.optimal_binary_threshold == 0.20


def test_importing_config_and_constants_is_import_light():
    importlib.import_module("traffic_accident.config")
    importlib.import_module("traffic_accident.constants")


def test_importing_environment_is_import_light_with_torch(monkeypatch):
    torch = pytest.importorskip("torch")

    def fail_load(*args, **kwargs):
        raise AssertionError("torch.hub.load must not run during imports")

    monkeypatch.setattr(torch.hub, "load", fail_load)
    importlib.import_module("traffic_accident.environment")
