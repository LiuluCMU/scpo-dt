from __future__ import annotations

import time

import torch
from torch import Tensor, nn

from scpo_dt._registry import register
from scpo_dt.baselines._base import BaselineFit, BaselineSpec, baseline_metric_block, conformal_radius, conformal_split, fit_target_scaler


def _train_torch_model(model: nn.Module, x: Tensor, y: Tensor, epochs: int = 80, lr: float = 5e-3, seed: int = 0) -> None:
    torch.manual_seed(seed)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        optim.zero_grad()
        pred = model(x)
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        optim.step()


class _MLP4L(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 96) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        sizes = [feature_dim, hidden, hidden, hidden, horizon]
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers.append(nn.Linear(a, b))
            layers.append(nn.GELU())
        layers.pop()
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class _LSTMSequence(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 64) -> None:
        super().__init__()
        self.proj_in = nn.Linear(feature_dim, hidden)
        self.cell = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True)
        self.proj_out = nn.Linear(hidden, 1)
        self.horizon = horizon

    def forward(self, x: Tensor) -> Tensor:
        seed = self.proj_in(x).unsqueeze(1).expand(-1, self.horizon, -1).contiguous()
        out, _ = self.cell(seed)
        return self.proj_out(out).squeeze(-1)


class _TinyTransformer(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Linear(feature_dim, hidden)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=hidden * 2, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.position = nn.Parameter(torch.randn(horizon, hidden) * 0.05)
        self.head = nn.Linear(hidden, 1)
        self.horizon = horizon

    def forward(self, x: Tensor) -> Tensor:
        seed = self.embed(x).unsqueeze(1).expand(-1, self.horizon, -1) + self.position
        h = self.encoder(seed)
        return self.head(h).squeeze(-1)


class _TCN(nn.Module):
    def __init__(self, feature_dim: int, horizon: int, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Linear(feature_dim, hidden)
        self.position = nn.Parameter(torch.randn(horizon, hidden) * 0.05)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4)
        self.head = nn.Linear(hidden, 1)
        self.horizon = horizon

    def forward(self, x: Tensor) -> Tensor:
        seed = self.embed(x).unsqueeze(1).expand(-1, self.horizon, -1) + self.position
        h = seed.transpose(1, 2)
        h = torch.relu(self.conv1(h))
        h = torch.relu(self.conv2(h))
        h = torch.relu(self.conv3(h))
        h = h.transpose(1, 2)
        return self.head(h).squeeze(-1)


class _DeepRunner:
    def __init__(self, spec: BaselineSpec, factory, epochs: int = 120, lr: float = 5e-3) -> None:
        self.spec = spec
        self._factory = factory
        self._epochs = epochs
        self._lr = lr

    def fit_and_predict(self, train_features: Tensor, train_targets: Tensor, test_features: Tensor, test_targets: Tensor, seed: int) -> BaselineFit:
        start = time.time()
        torch.manual_seed(seed)
        scaler = fit_target_scaler(train_targets)
        fit_x, fit_y, cal_x, cal_y = conformal_split(train_features, train_targets, fraction=0.3, seed=seed)
        model = self._factory(train_features.shape[-1], train_targets.shape[-1])
        _train_torch_model(model, fit_x, scaler.encode(fit_y), epochs=self._epochs, lr=self._lr, seed=seed)
        with torch.no_grad():
            cal_pred = scaler.decode(model(cal_x))
            test_pred = scaler.decode(model(test_features))
        radius = conformal_radius(cal_pred, cal_y, alpha=0.1)
        lower = test_pred - radius
        upper = test_pred + radius
        metrics = baseline_metric_block(test_pred, test_targets, lower, upper, time.time() - start)
        return BaselineFit(predictions=test_pred, intervals_lower=lower, intervals_upper=upper, metrics=metrics, seed=seed)


register("baseline", "mlp_4l")(lambda: _DeepRunner(BaselineSpec("mlp_4l", "DL"), lambda f, h: _MLP4L(f, h), epochs=120))
register("baseline", "lstm")(lambda: _DeepRunner(BaselineSpec("lstm", "DL"), lambda f, h: _LSTMSequence(f, h), epochs=120))
register("baseline", "transformer")(lambda: _DeepRunner(BaselineSpec("transformer", "DL"), lambda f, h: _TinyTransformer(f, h), epochs=120))
register("baseline", "tcn")(lambda: _DeepRunner(BaselineSpec("tcn", "DL"), lambda f, h: _TCN(f, h), epochs=120))
