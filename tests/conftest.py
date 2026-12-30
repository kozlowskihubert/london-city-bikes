import pytest
import torch

from src import dataset, predict, train
from tests.helpers import PRED, SEQ


@pytest.fixture
def small_windows(monkeypatch):
    """Patch window sizes everywhere they are read so tests run on tiny data, on the CPU."""
    monkeypatch.setattr(dataset, "SEQ_LENGTH", SEQ)
    monkeypatch.setattr(dataset, "PRED_LENGTH", PRED)
    monkeypatch.setattr(predict, "PRED_LENGTH", PRED)
    monkeypatch.setattr(train, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(predict, "DEVICE", torch.device("cpu"))
