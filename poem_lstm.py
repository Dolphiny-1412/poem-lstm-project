"""Word-level LSTM that continues a poem from a seed phrase (PyTorch, CPU friendly).

Data (both free, downloaded on first run):
  --corpus full  Poetry Foundation poems, 13,854 poems / ~4.4M words
                 https://huggingface.co/datasets/shahules786/PoetryFoundationData
  --corpus small the 573-poem subset the first version used, kept so the old
                 numbers can be reproduced and compared
                 https://huggingface.co/datasets/merve/poetry

Training: poems are split into train / validation / test BY POEM, the loss is taken at
every position of a 20-word window (teacher forcing), the learning rate follows a warmup
then cosine decay, and the best epoch is chosen on validation loss. The test set is scored
once, at the end, with the same next-word metric the first version reported.

Usage:  python poem_lstm.py --corpus full --config large --epochs 6
Writes: results.json, samples.txt, loss_curve.png
A run checkpoints to ckpt.pt after every epoch and can be resumed by rerunning the same
command; --max-seconds lets it stop early and exit cleanly so it can be resumed in a loop.
"""
import argparse, collections, json, math, os, re, time, urllib.request

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)   # reproducible on a single CPU core

DATA = {
    "full": ("https://huggingface.co/datasets/shahules786/PoetryFoundationData/resolve/main/"
             "data/train-00000-of-00001-486832872ed96d17.parquet", "poetry_foundation.parquet"),
    "small": ("https://huggingface.co/datasets/merve/poetry/resolve/main/poetry.csv", "poetry_small.csv"),
    # Project Gutenberg poetry, CC0-1.0 dataset card, underlying texts public domain
    "gutenberg": ("https://huggingface.co/datasets/biglam/gutenberg-poetry-corpus/resolve/main/"
                  "data/train-00000-of-00001-fa9fb9e1f16eed7e.parquet", "gutenberg_poetry.parquet"),
}

# Two settings, scored on the same held-out test set. "base" keeps the size of the first
# version (2.7M parameters); "large" is the bigger one.
CONFIGS = {
    "base": dict(vocab=8000, emb=128, hid=256, layers=1, drop=0.3, tie=False, batch=128, lr=2e-3),
    "large": dict(vocab=8000, emb=512, hid=512, layers=1, drop=0.3, tie=True, batch=64, lr=1.5e-3),
}

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", choices=["gutenberg", "full", "small"], default="gutenberg")
ap.add_argument("--max-books", type=int, default=320,
                help="gutenberg: how many randomly chosen poetry books to use as the corpus (seed fixed)")
ap.add_argument("--config", choices=list(CONFIGS), default="large")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--seq", type=int, default=20)
ap.add_argument("--patience", type=int, default=3, help="epochs without validation improvement before stopping")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps-per-epoch", type=int, default=0,
                help="windows sampled per epoch; 0 means one pass over the training words")
ap.add_argument("--max-seconds", type=float, default=0, help="stop after this many seconds of training and checkpoint")
ap.add_argument("--legacy", action="store_true",
                help="the first version's recipe: constant learning rate, loss only on the last word of each window")
ap.add_argument("--eval-small", action="store_true",
                help="also score the 573-poem corpus' own held-out test poems, for a like-for-like comparison")
ap.add_argument("--vocab-from", choices=["full", "small"], default=None,
                help="build the vocabulary from this corpus instead of the training one (for a like-for-like comparison)")
ap.add_argument("--tag", default="", help="prefix for the output files, e.g. small_base")
# individual overrides of the chosen config
for k in ("vocab", "emb", "hid", "layers", "drop", "batch", "lr"):
    ap.add_argument("--" + k, type=type(CONFIGS["base"][k]), default=None)
ap.add_argument("--tie", dest="tie", action="store_true", default=None)
args = ap.parse_args()

cfg = dict(CONFIGS[args.config])
for k in ("vocab", "emb", "hid", "layers", "drop", "batch", "lr", "tie"):
    if getattr(args, k) is not None:
        cfg[k] = getattr(args, k)

torch.manual_seed(args.seed)
np.random.seed(args.seed)

url, fname = DATA[args.corpus]
if not os.path.exists(fname):
    print("downloading", url, flush=True)
    urllib.request.urlretrieve(url, fname)

if args.corpus == "gutenberg":
    # one poetry book per document, split by book so no book appears in two sets
    import pyarrow.parquet as pq
    ids = np.unique(pq.read_table(fname, columns=["gutenberg_id"]).column("gutenberg_id").to_numpy())
    pick = np.sort(np.random.RandomState(args.seed).choice(ids, min(args.max_books, len(ids)), replace=False))
    wanted = {int(x) for x in pick}
    books = {}
    for batch in pq.ParquetFile(fname).iter_batches(batch_size=200000, columns=["line", "gutenberg_id"]):
        for g, l in zip(batch.column("gutenberg_id").to_pylist(), batch.column("line").to_pylist()):
            if g in wanted:
                books.setdefault(g, []).append(l)
    texts = ["\n".join(books[int(g)]) for g in pick if int(g) in books]
else:
    import pandas as pd
    df = pd.read_parquet(fname) if fname.endswith(".parquet") else pd.read_csv(fname)
    if args.corpus == "full":         # the full corpus has a few repeated poems
        df = df.dropna(subset=["content"]).drop_duplicates(subset=["content"])
    else:                             # the 573-poem subset is kept exactly as published
        df = df.dropna(subset=["content"])
    texts = list(df["content"])


def tok(t):
    t = str(t).replace("\r", " ").replace("\n", " \n ")
    return re.findall(r"\n|[a-z']+|[,.;:!?]", t.lower())


PREP = (f"prep_{args.corpus}{args.max_books if args.corpus == 'gutenberg' else ''}_{args.seed}_"
        f"{args.seq}_{cfg['vocab']}_{args.vocab_from or args.corpus}.pkl")
poems = [tok(t) for t in texts]
rng = np.random.RandomState(args.seed)
order = rng.permutation(len(poems))
n_val = n_test = int(0.1 * len(poems))
test_i, val_i, train_i = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]

vsrc = args.vocab_from or args.corpus
if vsrc == args.corpus:
    cnt = collections.Counter(w for i in train_i for w in poems[i])
else:                                  # vocabulary (and so the baseline) taken from another corpus
    vurl, vfname = DATA[vsrc]
    if not os.path.exists(vfname):
        urllib.request.urlretrieve(vurl, vfname)
    vdf = pd.read_parquet(vfname) if vfname.endswith(".parquet") else pd.read_csv(vfname)
    vdf = vdf.dropna(subset=["content"])
    if vsrc == "full":
        vdf = vdf.drop_duplicates(subset=["content"])
    vpoems = [tok(c) for c in vdf["content"]]
    vr = np.random.RandomState(args.seed).permutation(len(vpoems))
    nv = int(0.1 * len(vpoems))
    v_train = vr[2 * nv:]
    cnt = collections.Counter(w for i in v_train for w in vpoems[i])
    print(f"vocabulary from {vsrc}: {len(v_train)} training poems", flush=True)
itos = ["<pad>", "<unk>"] + [w for w, _ in cnt.most_common(cfg["vocab"] - 2)]
stoi = {w: i for i, w in enumerate(itos)}
V = len(itos)
enc = lambda ws: np.array([stoi.get(w, 1) for w in ws], dtype=np.int32)

train_poems = [enc(poems[i]) for i in train_i if len(poems[i]) > args.seq]
n_train_tokens = int(sum(len(p) for p in train_poems))


def windows(idx):
    """Every next-word example in these poems: --seq words of context and the word after
    them, one example per position (the same protocol the first version scored)."""
    X, Y = [], []
    for i in idx:
        s = enc(poems[i])
        for j in range(len(s) - args.seq):
            X.append(s[j:j + args.seq])
            Y.append(s[j + args.seq])
    return torch.from_numpy(np.stack(X)), torch.from_numpy(np.array(Y, dtype=np.int64))


if os.path.exists(PREP):                     # skip tokenising and window building on every run
    import pickle
    with open(PREP, "rb") as f:
        train_poems, xva, yva, xte, yte = pickle.load(f)
else:
    xva, yva = windows(val_i)
    xte, yte = windows(test_i)
    # on a big corpus the val/test sets hold hundreds of thousands of positions; scoring a random
    # sample of them is enough for early stopping and for the final number
    VAL_CAP, TEST_CAP = 25000, 60000
    def capset(x, y, cap):
        if len(x) <= cap:
            return x, y
        g = np.random.RandomState(args.seed)
        keep = np.sort(g.choice(len(x), cap, replace=False))
        return x[keep], y[keep]
    xva, yva = capset(xva, yva, VAL_CAP)
    xte, yte = capset(xte, yte, TEST_CAP)
    import pickle
    with open(PREP, "wb") as f:
        pickle.dump((train_poems, xva, yva, xte, yte), f)


class LM(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(V, cfg["emb"], padding_idx=0)
        s.drop = nn.Dropout(cfg["drop"])
        s.lstm = nn.LSTM(cfg["emb"], cfg["hid"], num_layers=cfg["layers"], batch_first=True,
                         dropout=cfg["drop"] if cfg["layers"] > 1 else 0.0)
        s.out = nn.Linear(cfg["hid"], V, bias=not cfg["tie"])
        if cfg["tie"]:
            assert cfg["emb"] == cfg["hid"], "tying the output to the embedding needs emb == hid"
            s.out.weight = s.emb.weight

    def forward(s, x, last=False):
        h, _ = s.lstm(s.drop(s.emb(x)))
        return s.out(s.drop(h[:, -1] if last else h))


model = LM()
n_params = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
lossf = nn.CrossEntropyLoss()
steps_per_epoch = args.steps_per_epoch or max(1, n_train_tokens // (cfg["batch"] * args.seq))
total_steps = steps_per_epoch * args.epochs


def lr_at(step):
    warm = max(1, int(0.05 * total_steps))
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    p = (step - warm) / max(1, total_steps - warm)
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(x, y, bs=512):
    model.eval()
    tot = 0.0
    ok = 0
    for i in range(0, len(x), bs):
        lo = model(x[i:i + bs], last=True)
        tot += lossf(lo, y[i:i + bs]).item() * len(lo)
        ok += (lo.argmax(1) == y[i:i + bs]).sum().item()
    return tot / len(x), ok / len(x)


tag = args.tag or f"{args.corpus}_{args.config}"
CK = f"ckpt_{tag}.pt"
hist, best, done = [], (1e9, None, 0), 0     # done = training steps already finished
if os.path.exists(CK):
    ck = torch.load(CK, weights_only=False)
    model.load_state_dict(ck["m"]); opt.load_state_dict(ck["o"])
    hist, best, done = ck["h"], ck["b"], ck.get("done", ck.get("step", len(ck["h"]) * steps_per_epoch))
    print(f"resumed after {done} steps ({len(hist)} epochs)", flush=True)

print(f"corpus {args.corpus}: poems {len(poems)}  train/val/test {len(train_i)}/{len(val_i)}/{len(test_i)}  "
      f"vocab {V}  train tokens {n_train_tokens}  val/test windows {len(xva)}/{len(xte)}", flush=True)
print(f"config {args.config}: {cfg}  params {n_params}  steps/epoch {steps_per_epoch}", flush=True)

t0 = time.time()
gen = torch.Generator().manual_seed(args.seed)
for ep in range(done // steps_per_epoch + 1, args.epochs + 1):
    model.train()
    ep_loss, seen, words = 0.0, 0, 0
    first = done % steps_per_epoch if ep == done // steps_per_epoch + 1 else 0
    for it in range(first, steps_per_epoch):
        step = (ep - 1) * steps_per_epoch + it
        if not args.legacy:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
        pick = torch.randint(0, len(train_poems), (cfg["batch"],), generator=gen)
        X = np.empty((cfg["batch"], args.seq), dtype=np.int32)
        Y = np.empty((cfg["batch"], 1 if args.legacy else args.seq), dtype=np.int64)
        for k, pi in enumerate(pick.tolist()):
            p = train_poems[pi]
            j = int(torch.randint(0, len(p) - args.seq, (1,), generator=gen))
            X[k] = p[j:j + args.seq]
            if args.legacy:
                Y[k, 0] = p[j + args.seq]
            else:
                Y[k] = p[j + 1:j + 1 + args.seq]
        xb, yb = torch.from_numpy(X), torch.from_numpy(Y)
        opt.zero_grad()
        if args.legacy:
            l = lossf(model(xb, last=True), yb[:, 0])
        else:
            l = lossf(model(xb).reshape(-1, V), yb.reshape(-1))
        l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ep_loss += l.item() * len(yb); seen += len(yb); words += len(yb) * args.seq
        if (it + 1) % 100 == 0:
            print(f"  step {it + 1}/{steps_per_epoch} loss {ep_loss / seen:.3f} "
                  f"{words / (time.time() - t0):.0f} words/s", flush=True)
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            torch.save(dict(m=model.state_dict(), o=opt.state_dict(), h=hist, b=best, done=step + 1), CK)
            print(f"stopping at {time.time() - t0:.0f}s mid-epoch {ep}; rerun to resume", flush=True)
            raise SystemExit(3)
    tl = ep_loss / seen
    vl, va = evaluate(xva, yva)
    hist.append(dict(epoch=ep, train_loss=tl, val_loss=vl, val_acc=va, lr=opt.param_groups[0]["lr"]))
    if vl < best[0]:
        best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep)
    print(f"epoch {ep} train {tl:.3f} val {vl:.3f} (ppl {math.exp(vl):.0f}) acc {va:.3f}  "
          f"{time.time() - t0:.0f}s", flush=True)
    torch.save(dict(m=model.state_dict(), o=opt.state_dict(), h=hist, b=best, done=ep * steps_per_epoch), CK)
    if ep - best[2] >= args.patience:
        print("early stop: no validation improvement for", args.patience, "epochs", flush=True)
        break

model.load_state_dict(best[1])
tel, tea = evaluate(xte, yte)

# no-context baseline: the unigram distribution of the training words, scored on the same test words
tot = sum(cnt.values())
uni = np.array([cnt.get(w, 0) for w in itos], dtype=float)
uni[1] = tot - sum(cnt[w] for w in itos[2:])
uni = (uni + 1) / (uni + 1).sum()
uni_ppl = math.exp(-np.mean(np.log(uni[yte.numpy()])))

if args.eval_small and args.corpus == "full":
    import pandas as pd
    small = pd.read_csv(DATA["small"][1]).dropna(subset=["content"])
    sp = [tok(c) for c in small["content"]]
    r = np.random.RandomState(args.seed).permutation(len(sp))
    si = r[:int(0.1 * len(sp))]                       # the same 57 held-out poems as the first version
    xs, ys = [], []
    for i in si:
        e = enc(sp[i])
        for j in range(len(e) - args.seq):
            xs.append(e[j:j + args.seq]); ys.append(e[j + args.seq])
    xs = torch.from_numpy(np.stack(xs)); ys = torch.from_numpy(np.array(ys, dtype=np.int64))
    sel, sac = evaluate(xs, ys)
    small_uni_ppl = math.exp(-np.mean(np.log(uni[ys.numpy()])))
    print(f"573-poem held-out test poems: ppl {math.exp(sel):.1f}  acc {sac:.4f}  "
          f"unigram {small_uni_ppl:.1f}  windows {len(xs)}", flush=True)

res = dict(best_epoch=best[2], test_loss=tel, test_perplexity=math.exp(tel),
           test_next_word_acc=tea, unigram_test_perplexity=uni_ppl, val_loss_at_best=best[0],
           vocab=V, params=n_params, config=args.config, corpus=args.corpus,
           split=dict(train_poems=len(train_i), val_poems=len(val_i), test_poems=len(test_i),
                      train_tokens=n_train_tokens, test_windows=len(xte)),
           settings=cfg, seed=args.seed, seq=args.seq, history=hist,
           words_seen=steps_per_epoch * args.epochs * cfg["batch"] * args.seq,
           eval_windows=dict(val=len(xva), test=len(xte)),
           torch=torch.__version__)
if args.eval_small and args.corpus == "full":
    res.update(small_test_perplexity=math.exp(sel), small_test_next_word_acc=sac,
               small_unigram_test_perplexity=small_uni_ppl, small_test_windows=len(xs))
json.dump(res, open(f"results_{tag}.json", "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k not in ("history",)}, indent=1), flush=True)


@torch.no_grad()
def generate(seed, n=24, temp=0.8):
    model.eval()
    ws = tok(seed)
    for _ in range(n):
        e = enc(ws)[-args.seq:]
        e = np.concatenate([np.zeros(args.seq - len(e), dtype=np.int32), e])
        p = torch.softmax(model(torch.from_numpy(e)[None], last=True)[0] / temp, 0).numpy()
        p[0] = 0; p[1] = 0; p /= p.sum()
        ws.append(itos[np.random.choice(V, p=p)])
    return re.sub(r" ([,.;:!?])", r"\1", " ".join(ws)).replace(" \n ", "\n")


np.random.seed(1)
with open(f"samples_{tag}.txt", "w") as f:
    f.write(f"Real, unedited output of the best checkpoint ({args.corpus}/{args.config}, seed {args.seed}).\n"
            "Temperature 0.8, sampled once per seed.\n\n")
    for s in ["Love is a thing that", "Upon the silent night", "My heart remembers"]:
        f.write(f"Seed: {s!r}\n{generate(s)}\n\n")
print(open(f"samples_{tag}.txt").read())

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 3))
    ep = [h["epoch"] for h in hist]
    plt.plot(ep, [h["train_loss"] for h in hist], label="train")
    plt.plot(ep, [h["val_loss"] for h in hist], label="validation")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.tight_layout()
    plt.savefig(f"loss_curve_{tag}.png", dpi=120)
except Exception as e:
    print("no plot:", e)
