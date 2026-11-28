"""Word-level LSTM that continues a poem from a seed phrase (PyTorch, CPU friendly).

Data: the free Poetry Foundation poems dataset (573 poems, ~99k words), same columns as the original all.csv:
https://huggingface.co/datasets/merve/poetry . If all.csv is missing it is downloaded.

Unlike the first notebook, poems are split into train / validation / test BY POEM (no overlap), the best epoch is
chosen on validation loss, and the test set is touched once at the end.

Usage:  python poem_lstm.py [--epochs 10]
Writes: results.json, samples.txt, loss_curve.png
"""
import argparse, collections, json, math, os, re, time, urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

URL = "https://huggingface.co/datasets/merve/poetry/resolve/main/poetry.csv"
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--seq", type=int, default=20)
ap.add_argument("--vocab", type=int, default=6000)
ap.add_argument("--emb", type=int, default=128)
ap.add_argument("--hid", type=int, default=256)
ap.add_argument("--drop", type=float, default=0.4)
ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed)

path = "all.csv" if os.path.exists("all.csv") else "poetry.csv"
if not os.path.exists(path):
    urllib.request.urlretrieve(URL, path)
df = pd.read_csv(path)

def tok(t):
    t = str(t).replace("\r", " ").replace("\n", " \n ")
    return re.findall(r"\n|[a-z']+|[,.;:!?]", t.lower())

poems = [tok(c) for c in df["content"]]
rng = np.random.RandomState(args.seed)
order = rng.permutation(len(poems))
n_val = n_test = int(0.1 * len(poems))
test_i, val_i, train_i = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]

cnt = collections.Counter(w for i in train_i for w in poems[i])
itos = ["<pad>", "<unk>"] + [w for w, _ in cnt.most_common(args.vocab - 2)]
stoi = {w: i for i, w in enumerate(itos)}
V = len(itos)
enc = lambda ws: [stoi.get(w, 1) for w in ws]

def make(idx, stride):
    X, Y = [], []
    for i in idx:
        s = enc(poems[i])
        for j in range(0, len(s) - args.seq, stride):
            X.append(s[j:j + args.seq]); Y.append(s[j + args.seq])
    return torch.tensor(X), torch.tensor(Y)

xtr, ytr = make(train_i, args.stride)
xva, yva = make(val_i, 1)
xte, yte = make(test_i, 1)
print(f"poems train/val/test {len(train_i)}/{len(val_i)}/{len(test_i)}  vocab {V}  seqs {len(xtr)}/{len(xva)}/{len(xte)}", flush=True)

class LM(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(V, args.emb, padding_idx=0)
        s.lstm = nn.LSTM(args.emb, args.hid, batch_first=True)
        s.drop = nn.Dropout(args.drop)
        s.out = nn.Linear(args.hid, V)
    def forward(s, x):
        h, _ = s.lstm(s.drop(s.emb(x)))
        return s.out(s.drop(h[:, -1]))

model = LM()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
lossf = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate(x, y):
    model.eval(); tot = 0.0; ok = 0
    for i in range(0, len(x), 1024):
        lo = model(x[i:i + 1024]); tot += lossf(lo, y[i:i + 1024]).item() * len(lo); ok += (lo.argmax(1) == y[i:i + 1024]).sum().item()
    return tot / len(x), ok / len(x)

hist = []; best = (1e9, None, 0); t0 = time.time(); start = 1
CK = "ckpt.pt"   # lets a long run resume after an interruption
if os.path.exists(CK):
    ck = torch.load(CK, weights_only=False)
    model.load_state_dict(ck["m"]); opt.load_state_dict(ck["o"]); sched.load_state_dict(ck["s"]); hist = ck["h"]; best = ck["b"]; start = len(hist) + 1
    print("resumed after epoch", len(hist), flush=True)
for ep in range(start, args.epochs + 1):
    if ep - best[2] >= 4 and best[2]: break
    model.train(); perm = torch.randperm(len(xtr)); tl = 0.0
    for i in range(0, len(xtr), 128):
        b = perm[i:i + 128]
        opt.zero_grad(); l = lossf(model(xtr[b]), ytr[b]); l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tl += l.item() * len(b)
    tl /= len(xtr); vl, va = evaluate(xva, yva); sched.step(vl)
    hist.append(dict(epoch=ep, train_loss=tl, val_loss=vl, val_acc=va))
    if vl < best[0]: best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep)
    print(f"epoch {ep} train {tl:.3f} val {vl:.3f} (ppl {math.exp(vl):.0f}) acc {va:.3f}  {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(m=model.state_dict(), o=opt.state_dict(), s=sched.state_dict(), h=hist, b=best), CK)
    if time.time() - t0 > 40: print("pausing, rerun to resume", flush=True); raise SystemExit(3)

model.load_state_dict(best[1])
tel, tea = evaluate(xte, yte)
# context: unigram baseline perplexity on the same test targets
tot = sum(cnt.values()); uni = np.array([cnt.get(w, 0) for w in itos], dtype=float); uni[1] = tot - sum(cnt[w] for w in itos[2:])
uni = (uni + 1) / (uni + 1).sum()
uni_ppl = math.exp(-np.mean(np.log(uni[yte.numpy()])))
res = dict(best_epoch=best[2], test_loss=tel, test_perplexity=math.exp(tel), test_next_word_acc=tea, unigram_test_perplexity=uni_ppl,
           val_loss_at_best=best[0], vocab=V, params=sum(p.numel() for p in model.parameters()), history=hist,
           split=dict(train_poems=len(train_i), val_poems=len(val_i), test_poems=len(test_i)), args=vars(args))
json.dump(res, open("results.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k not in ("history",)}, indent=1), flush=True)

@torch.no_grad()
def generate(seed, n=24, temp=0.8):
    model.eval(); ws = tok(seed)
    for _ in range(n):
        e = enc(ws)[-args.seq:]; e = [0] * (args.seq - len(e)) + e
        p = torch.softmax(model(torch.tensor([e]))[0] / temp, 0).numpy()
        p[0] = 0; p[1] = 0; p /= p.sum()
        ws.append(itos[np.random.choice(V, p=p)])
    return re.sub(r" ([,.;:!?])", r"\1", " ".join(ws)).replace(" \n ", "\n")

np.random.seed(1)
with open("samples.txt", "w") as f:
    f.write("Real, unedited output of the best checkpoint. Temperature 0.8, sampled once per seed.\n\n")
    for s in ["Love is a thing that", "Upon the silent night", "My heart remembers"]:
        f.write(f"Seed: {s!r}\n{generate(s)}\n\n")
print(open("samples.txt").read())
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 3)); ep = [h["epoch"] for h in hist]; plt.plot(ep, [h["train_loss"] for h in hist], label="train"); plt.plot(ep, [h["val_loss"] for h in hist], label="validation")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout(); plt.savefig("loss_curve.png", dpi=120)
except Exception as e:
    print("no plot:", e)
