"""LSTM and GRU direction models with the agreed fit / predict_proba interface."""
import copy

import numpy as np
import torch
from torch import nn

SEED = 42
# Oldest first. A 5-day lookback built from columns that build_features already has.
STEPS = ["ret_lag_4", "ret_lag_3", "ret_lag_2", "ret_lag_1", "ret_0"]


class _Net(nn.Module):
    def __init__(self, cell: str, hidden: int):
        super().__init__()
        layer = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = layer(input_size=1, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        states, _ = self.rnn(x)
        return self.out(states[:, -1]).squeeze(1)  # logit for UP


class SequenceModel:
    def __init__(self, cell="lstm", hidden=16, epochs=60, patience=8):
        self.cell, self.hidden = cell, hidden
        self.epochs, self.patience = epochs, patience

    def _tensor(self, X):
        values = (X[STEPS].to_numpy() - self.mean) / self.std
        return torch.tensor(values, dtype=torch.float32).unsqueeze(2)

    def fit(self, X_tr, y_tr, X_val, y_val):
        torch.manual_seed(SEED)
        # Scaling is learned from the training window only
        self.mean = X_tr["ret_0"].mean()
        self.std = X_tr["ret_0"].std()
        xt, xv = self._tensor(X_tr), self._tensor(X_val)
        yt = torch.tensor(y_tr.to_numpy(), dtype=torch.float32)
        yv = torch.tensor(y_val.to_numpy(), dtype=torch.float32)

        self.net = _Net(self.cell, self.hidden)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=0.005)
        loss_fn = nn.BCEWithLogitsLoss()
        best_loss, best_state, waited = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            for batch in torch.randperm(len(xt)).split(32):
                optimiser.zero_grad()
                loss_fn(self.net(xt[batch]), yt[batch]).backward()
                optimiser.step()
            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(xv), yv).item()
            if val_loss < best_loss:
                best_loss, waited = val_loss, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                waited += 1
                if waited >= self.patience:
                    break  # early stopping
        self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return P(up) for each row."""
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(self._tensor(X))).numpy()
