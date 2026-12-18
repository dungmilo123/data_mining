"""Fine-tuned title regressor: sentence encoder + mean pooling + linear head, trained with MSE
on '<venue> | <title>' -> Label. About 6 min per fit on CPU for all-MiniLM-L6-v2, well under
a minute on a Colab GPU. Device is chosen by reading_priority/device.py."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .device import get_device
from .hub import REVISIONS

FT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EPOCHS, LR, BS, MAX_LEN = 4, 3e-5, 16, 64


def _texts(df):
    return (df["venue"].fillna("") + " | " + df["title"].fillna("")).tolist()


class _Reg(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, revision=REVISIONS.get(name))
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, batch):
        h = self.enc(**batch).last_hidden_state
        m = batch["attention_mask"].unsqueeze(-1).float()
        return self.head((h * m).sum(1) / m.sum(1)).squeeze(-1)


class FineTuned:
    def __init__(self, name=FT_MODEL, seed=0):
        self.name, self.seed = name, seed
        self.device = get_device()

    def _enc(self, texts):
        b = self.tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        return {k: v.to(self.device) for k, v in b.items()}

    def fit(self, df, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.name, revision=REVISIONS.get(self.name))
        self.model = _Reg(self.name).to(self.device)
        texts, y = _texts(df), np.asarray(y, dtype=np.float32)
        with torch.no_grad():
            self.model.head.bias.fill_(float(y.mean()))
        opt = torch.optim.AdamW(self.model.parameters(), lr=LR, weight_decay=0.01)
        steps = EPOCHS * int(np.ceil(len(texts) / BS))
        warm = 0.1 * steps  # linear warm-up, then linear decay to 0
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, s / warm) * max(0.0, (steps - s) / (steps - warm)))
        self.model.train()
        for _ in range(EPOCHS):
            perm = rng.permutation(len(texts))
            for i in range(0, len(perm), BS):
                idx = perm[i:i + BS]
                pred = self.model(self._enc([texts[j] for j in idx]))
                loss = torch.nn.functional.mse_loss(pred, torch.from_numpy(y[idx]).to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.model.eval()
        return self

    def predict(self, df):
        texts, out = _texts(df), []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                out.append(self.model(self._enc(texts[i:i + 64])).cpu().numpy())
        return np.concatenate(out)
