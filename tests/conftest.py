import torch
import pytest


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    torch.manual_seed(0)
    yield
