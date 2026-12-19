"""Train and fine-tune CLAP on ESC-50, and compare with zero-shot.

    python scripts/finetune_clap_esc50.py            # Colab T4: about 15-25 minutes
    python scripts/finetune_clap_esc50.py --smoke    # tiny random model + made-up sounds (checks the code on a CPU)

ESC-50 = 2,000 five-second clips of everyday sounds, 50 classes, 40 clips each, split by the authors into 5 folds.
We train on folds 1-3, choose the best epoch on fold 4, and report fold 5 (never used for any choice).

Three versions of the same model, all tested on fold 5:
  A. zero-shot      CLAP as it is: each clip gets the class whose text ("the sound of a dog") is closest
  B. linear probe   CLAP frozen; a small classifier trained on its 512-number audio embeddings
  C. fine-tuned     CLAP's last audio stage + projection unfrozen and trained, with a cosine classifier
                    that starts from the zero-shot text embeddings (so training starts at zero-shot accuracy)

Writes results/finetune/: metrics.json, results.md, curves.png, accuracy.png, confusion.png, tsne.png,
and results/finetune_results.zip with all of them.
"""
import argparse
import copy
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESC_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
MODEL_ID = "laion/larger_clap_general"
SR = 48000
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = (1, 2, 3), 4, 5
SEED = 0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data
def download_esc50(data_dir: str) -> str:
    """Folder with meta/esc50.csv and audio/; downloaded once (about 600 MB)."""
    import requests
    base = os.path.join(data_dir, "ESC-50-master")
    if os.path.exists(os.path.join(base, "meta", "esc50.csv")):
        return base
    os.makedirs(data_dir, exist_ok=True)
    zpath = os.path.join(data_dir, "esc50.zip")
    log("downloading ESC-50 ...")
    with requests.get(ESC_URL, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(zpath + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(zpath + ".part", zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(data_dir)
    os.remove(zpath)
    return base


def load_esc50(base: str):
    """(waves list of float32 at 48 kHz, meta DataFrame)."""
    import librosa
    import pandas as pd
    meta = pd.read_csv(os.path.join(base, "meta", "esc50.csv"))
    log(f"loading {len(meta)} clips at {SR} Hz ...")
    waves = [librosa.load(os.path.join(base, "audio", f), sr=SR, mono=True)[0].astype(np.float32)
             for f in meta["filename"]]
    return waves, meta


def smoke_data(n_classes: int = 5, per_class: int = 10):
    """Made-up sounds: one tone frequency per class + noise, folds 1-5 like ESC-50."""
    import pandas as pd
    rng = np.random.default_rng(SEED)
    rows, waves = [], []
    t = np.arange(int(SR * 1.0)) / SR
    for c in range(n_classes):
        for k in range(per_class):
            w = 0.3 * np.sin(2 * np.pi * (300 + 400 * c) * t) + 0.05 * rng.standard_normal(len(t))
            waves.append(w.astype(np.float32))
            rows.append({"filename": f"c{c}_{k}.wav", "fold": k % 5 + 1, "target": c, "category": f"class_{c}",
                         "esc10": c < 3})
    return waves, pd.DataFrame(rows)


# ---------------------------------------------------------------- model
class Clap:
    """The CLAP model, its feature extractor and a text encoder (real or a tiny random one)."""

    def __init__(self, smoke: bool, device: str):
        from transformers import ClapConfig, ClapFeatureExtractor, ClapModel, ClapProcessor
        self.device = device
        if smoke:
            cfg = ClapConfig(
                text_config={"vocab_size": 100, "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                             "intermediate_size": 32, "max_position_embeddings": 40},
                audio_config={"hidden_size": 32, "depths": [1, 1], "num_attention_heads": [2, 2],
                              "patch_embeds_hidden_size": 16, "enable_fusion": False, "window_size": 8,
                              "spec_size": 256, "num_mel_bins": 64},
                projection_dim=16)
            self.model = ClapModel(cfg)
            self.features = ClapFeatureExtractor(truncation="rand_trunc", max_length_s=2)
            self.tokenizer = None
        else:
            self.model = ClapModel.from_pretrained(MODEL_ID)
            proc = ClapProcessor.from_pretrained(MODEL_ID)
            self.features, self.tokenizer = proc.feature_extractor, proc.tokenizer
        self.model.to(device).eval()

    def mel(self, waves: list, batch: int = 64) -> dict:
        """Log-mel inputs for every clip (computed once, kept on the CPU in float16)."""
        feats, longer = [], []
        for i in range(0, len(waves), batch):
            out = self.features(waves[i:i + batch], sampling_rate=SR, return_tensors="pt")
            feats.append(out["input_features"].half())
            if "is_longer" in out:
                longer.append(out["is_longer"])
        return {"input_features": torch.cat(feats), "is_longer": torch.cat(longer) if longer else None}

    def audio_embed(self, x: torch.Tensor, is_longer=None) -> torch.Tensor:
        kw = {"input_features": x.to(self.device).float()}
        if is_longer is not None:
            kw["is_longer"] = is_longer.to(self.device)
        return self.model.get_audio_features(**kw)

    @torch.no_grad()
    def embed_all(self, mel: dict, batch: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(mel["input_features"]), batch):
            il = None if mel["is_longer"] is None else mel["is_longer"][i:i + batch]
            out.append(F.normalize(self.audio_embed(mel["input_features"][i:i + batch], il), dim=-1).float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def text_embed(self, texts: list) -> torch.Tensor:
        if self.tokenizer is None:  # smoke: deterministic made-up token ids per text
            ids = torch.tensor([[(hash(t) + 7 * j) % 97 + 2 for j in range(6)] for t in texts])
            kw = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        else:
            kw = dict(self.tokenizer(texts, padding=True, return_tensors="pt"))
        kw = {k: v.to(self.device) for k, v in kw.items()}
        return F.normalize(self.model.get_text_features(**kw), dim=-1).float().cpu()

    def unfreeze_last_stage(self) -> list:
        """Freeze everything, then unfreeze the last audio stage, its final norm and the audio projection."""
        for p in self.model.parameters():
            p.requires_grad = False
        enc = self.model.audio_model.audio_encoder
        parts = [enc.layers[-1], enc.norm, self.model.audio_projection]
        params = [p for m in parts for p in m.parameters()]
        for p in params:
            p.requires_grad = True
        return params


def class_prompts(categories: list) -> list:
    """Two prompts per class, e.g. 'the sound of a dog', 'dog'; the zero-shot class vector is their mean."""
    out = []
    for c in categories:
        name = c.replace("_", " ")
        out += [f"the sound of a {name}", name]
    return out


def class_text_vectors(clap: Clap, categories: list) -> torch.Tensor:
    t = clap.text_embed(class_prompts(categories)).view(len(categories), 2, -1).mean(1)
    return F.normalize(t, dim=-1)


# ---------------------------------------------------------------- training
def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(1) == y).float().mean())


def train_probe(e_tr, y_tr, e_va, y_va, n_classes, epochs=150, lr=1e-3):
    """B: a linear classifier on frozen, standardised embeddings; the best epoch on validation is kept."""
    torch.manual_seed(SEED)
    mu, sd = e_tr.mean(0), e_tr.std(0) + 1e-6
    head = nn.Linear(e_tr.shape[1], n_classes)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    hist, best = [], (-1.0, None, 0)
    xs, xv = (e_tr - mu) / sd, (e_va - mu) / sd
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(xs))
        tl, tc = 0.0, 0
        for i in range(0, len(xs), 64):
            idx = perm[i:i + 64]
            out = head(xs[idx])
            loss = F.cross_entropy(out, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += float(loss) * len(idx)
            tc += int((out.argmax(1) == y_tr[idx]).sum())
        head.eval()
        with torch.no_grad():
            ov = head(xv)
            vl, va = float(F.cross_entropy(ov, y_va)), accuracy(ov, y_va)
        hist.append({"epoch": ep + 1, "train_loss": tl / len(xs), "train_acc": tc / len(xs), "val_loss": vl, "val_acc": va})
        if va > best[0]:
            best = (va, copy.deepcopy(head.state_dict()), ep + 1)
    head.load_state_dict(best[1])
    return (lambda e: head((e - mu) / sd)), hist, best[2]


def spec_augment(x: torch.Tensor) -> torch.Tensor:
    """Two time masks, two frequency masks and a random circular time shift on the log-mel input (B, C, T, F)."""
    x = x.clone()
    b, _, t, f = x.shape
    for i in range(b):
        x[i] = torch.roll(x[i], int(torch.randint(0, t, (1,))), dims=1)
        for _ in range(2):
            w = int(torch.randint(0, max(1, t // 10), (1,)))
            s = int(torch.randint(0, max(1, t - w), (1,)))
            x[i, :, s:s + w, :] = x[i].min()
            w = int(torch.randint(0, max(1, f // 8), (1,)))
            s = int(torch.randint(0, max(1, f - w), (1,)))
            x[i, :, :, s:s + w] = x[i].min()
    return x


def finetune(clap: Clap, mel: dict, y: torch.Tensor, tr: np.ndarray, va: np.ndarray, text_vecs: torch.Tensor,
             epochs: int, batch: int = 16, scale: float = 30.0):
    """C: last audio stage + projection + a cosine classifier initialised from the zero-shot text vectors."""
    torch.manual_seed(SEED)
    dev = clap.device
    backbone = clap.unfreeze_last_stage()
    head = nn.Parameter(text_vecs.clone().to(dev))
    opt = torch.optim.AdamW([{"params": backbone, "lr": 3e-5}, {"params": [head], "lr": 1e-3}], weight_decay=1e-4)
    use_amp = dev == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def logits_of(idx, augment):
        x = mel["input_features"][idx]
        if augment:
            x = spec_augment(x.float())
        il = None if mel["is_longer"] is None else mel["is_longer"][idx]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            e = clap.audio_embed(x, il)
        return scale * F.normalize(e.float(), dim=-1) @ F.normalize(head, dim=-1).T

    def evaluate(idx_all):
        tot_l, tot_c = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(idx_all), 32):
                idx = idx_all[i:i + 32]
                out = logits_of(idx, False)
                yy = y[idx].to(dev)
                tot_l += float(F.cross_entropy(out, yy)) * len(idx)
                tot_c += int((out.argmax(1) == yy).sum())
        return tot_l / len(idx_all), tot_c / len(idx_all)

    hist = []
    vl, va_acc = evaluate(va)
    hist.append({"epoch": 0, "train_loss": None, "train_acc": None, "val_loss": vl, "val_acc": va_acc})
    log(f"fine-tune epoch 0 (= zero-shot start): val acc {va_acc:.3f}")
    best = (va_acc, copy.deepcopy([p.detach().cpu() for p in backbone]), head.detach().cpu().clone(), 0)
    clap.model.eval()  # dropout off and batch-norm statistics frozen; gradients still flow to the unfrozen part
    for ep in range(1, epochs + 1):
        perm = tr[np.random.default_rng(SEED + ep).permutation(len(tr))]
        tl, tc = 0.0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            out = logits_of(idx, True)
            yy = y[idx].to(dev)
            loss = F.cross_entropy(out, yy)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += float(loss) * len(idx)
            tc += int((out.argmax(1) == yy).sum())
        vl, va_acc = evaluate(va)
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "train_acc": tc / len(tr), "val_loss": vl, "val_acc": va_acc})
        log(f"fine-tune epoch {ep}: train loss {tl / len(tr):.3f} acc {tc / len(tr):.3f} | val loss {vl:.3f} acc {va_acc:.3f}")
        if va_acc > best[0]:
            best = (va_acc, copy.deepcopy([p.detach().cpu() for p in backbone]), head.detach().cpu().clone(), ep)
    with torch.no_grad():  # restore the best epoch
        for p, b in zip(backbone, best[1]):
            p.copy_(b.to(dev))
        head.copy_(best[2].to(dev))
    return (lambda idx: logits_of(idx, False)), hist, best[3]


# ---------------------------------------------------------------- plots
def plot_all(out_dir, hist_probe, hist_ft, accs, cm, categories, tsne_before, tsne_after, tsne_labels, tsne_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for r, (h, name, n) in enumerate(((hist_probe, "B. Linear probe (CLAP frozen)", 40),
                                      (hist_ft, "C. Fine-tuning (last stage unfrozen)", None))):
        h = h[:n] if n else h
        tr = [x for x in h if x["train_loss"] is not None]
        ax[r, 0].plot([x["epoch"] for x in tr], [x["train_loss"] for x in tr], "--", label="train")
        ax[r, 0].plot([x["epoch"] for x in h], [x["val_loss"] for x in h], label="validation (fold 4)")
        ax[r, 1].plot([x["epoch"] for x in tr], [x["train_acc"] for x in tr], "--", label="train")
        ax[r, 1].plot([x["epoch"] for x in h], [x["val_acc"] for x in h], label="validation (fold 4)")
        ax[r, 1].axhline(accs["zero_shot"], color="tab:red", ls=":", lw=1, label="zero-shot test accuracy")
        ax[r, 0].set(title=f"{name}: loss", xlabel="epoch", ylabel="cross-entropy")
        ax[r, 1].set(title=f"{name}: accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0.5, 1.01))
        ax[r, 0].legend(fontsize=8)
        ax[r, 1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "curves.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    names = ["A. zero-shot", "B. linear probe", "C. fine-tuned"]
    vals = [accs["zero_shot"], accs["linear_probe"], accs["fine_tuned"]]
    bars = ax.bar(names, vals, color=["#9e9e9e", "tab:blue", "tab:orange"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", fontsize=10)
    ax.set(ylim=(0, 1.08), ylabel="test accuracy (fold 5)", title="ESC-50 test accuracy (400 clips, 50 classes)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "accuracy.png"), dpi=130)
    plt.close(fig)

    n = len(categories)
    fig, ax = plt.subplots(figsize=(12, 11))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), categories, rotation=90, fontsize=6)
    ax.set_yticks(range(n), categories, fontsize=6)
    ax.set(xlabel="predicted", ylabel="true", title="Fine-tuned CLAP: confusion matrix on the test fold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    cmap = plt.get_cmap("tab10")
    for a, pts, title in ((ax[0], tsne_before, "Before: zero-shot CLAP embeddings"),
                          (ax[1], tsne_after, "After: fine-tuned CLAP embeddings")):
        for k, name in enumerate(tsne_names):
            m = tsne_labels == k
            a.scatter(pts[m, 0], pts[m, 1], s=22, color=cmap(k % 10), label=name)
        a.set(title=title, xticks=[], yticks=[])
    ax[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tsne.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny random model and made-up sounds (code check only)")
    ap.add_argument("--epochs", type=int, default=12, help="fine-tuning epochs")
    ap.add_argument("--data-dir", default="/content/esc50")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "finetune"))
    args = ap.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)

    waves, meta = smoke_data() if args.smoke else load_esc50(download_esc50(args.data_dir))
    categories = list(meta.sort_values("target").drop_duplicates("target")["category"])
    y = torch.tensor(meta["target"].values)
    fold = meta["fold"].values
    tr, va, te = (np.where(np.isin(fold, TRAIN_FOLDS))[0], np.where(fold == VAL_FOLD)[0], np.where(fold == TEST_FOLD)[0])
    log(f"{len(categories)} classes · train {len(tr)} · validation {len(va)} · test {len(te)} · device {device}")

    clap = Clap(args.smoke, device)
    mel = clap.mel(waves)
    log(f"log-mel inputs ready {tuple(mel['input_features'].shape)}")

    # A. zero-shot
    emb = clap.embed_all(mel)
    text_vecs = class_text_vectors(clap, categories)
    zs_logits = emb @ text_vecs.T
    acc_zs = accuracy(zs_logits[te], y[te])
    log(f"A. zero-shot test accuracy {acc_zs:.3f}")

    # B. linear probe on frozen embeddings
    probe, hist_probe, best_probe = train_probe(emb[tr], y[tr], emb[va], y[va], len(categories))
    with torch.no_grad():
        acc_lp = accuracy(probe(emb[te]), y[te])
    log(f"B. linear probe test accuracy {acc_lp:.3f} (best epoch {best_probe})")

    # C. fine-tuning
    ft_logits_of, hist_ft, best_ft = finetune(clap, mel, y, tr, va, text_vecs, args.epochs)
    with torch.no_grad():
        ft_test = torch.cat([ft_logits_of(te[i:i + 32]).float().cpu() for i in range(0, len(te), 32)])
    acc_ft = accuracy(ft_test, y[te])
    log(f"C. fine-tuned test accuracy {acc_ft:.3f} (best epoch {best_ft})")
    emb_after = clap.embed_all({"input_features": mel["input_features"][te],
                                "is_longer": None if mel["is_longer"] is None else mel["is_longer"][te]})

    # confusion matrix, most confused pairs, per-class accuracy (fine-tuned, test fold)
    n = len(categories)
    pred, true = ft_test.argmax(1).numpy(), y[te].numpy()
    cm = np.zeros((n, n), dtype=int)
    for t_, p_ in zip(true, pred):
        cm[t_, p_] += 1
    pairs = sorted(((int(cm[i, j]), categories[i], categories[j]) for i in range(n) for j in range(n) if i != j and cm[i, j]),
                   reverse=True)[:8]
    zs_pred = zs_logits[te].argmax(1).numpy()
    per_class = []
    for k, c in enumerate(categories):
        m = true == k
        if m.any():
            per_class.append({"class": c, "zero_shot": float((zs_pred[m] == k).mean()), "fine_tuned": float((pred[m] == k).mean())})
    gains = sorted(per_class, key=lambda r: r["fine_tuned"] - r["zero_shot"], reverse=True)

    # t-SNE of the test clips of the ESC-10 subset (10 classes), before vs after fine-tuning
    from sklearn.manifold import TSNE
    sub = np.where(meta["esc10"].values[te])[0]
    sub_classes = sorted(set(true[sub]))
    labels = np.array([sub_classes.index(c) for c in true[sub]])
    perp = max(2, min(15, len(sub) // 4))
    tsne_b = TSNE(n_components=2, perplexity=perp, random_state=SEED, init="pca").fit_transform(emb[te][sub].numpy())
    tsne_a = TSNE(n_components=2, perplexity=perp, random_state=SEED, init="pca").fit_transform(emb_after[sub].numpy())
    accs = {"zero_shot": acc_zs, "linear_probe": acc_lp, "fine_tuned": acc_ft}
    plot_all(args.out, hist_probe, hist_ft, accs, cm, categories, tsne_b, tsne_a, labels,
             [categories[c] for c in sub_classes])

    n_train_params = sum(p.numel() for p in clap.model.parameters() if p.requires_grad)
    n_params = sum(p.numel() for p in clap.model.parameters())
    metrics = {"dataset": "ESC-50 (smoke test: made-up sounds)" if args.smoke else "ESC-50",
               "model": "tiny random CLAP" if args.smoke else MODEL_ID, "device": device,
               "split": {"train_folds": list(TRAIN_FOLDS), "val_fold": VAL_FOLD, "test_fold": TEST_FOLD,
                         "n_train": len(tr), "n_val": len(va), "n_test": len(te), "n_classes": n},
               "test_accuracy": accs, "best_epoch": {"linear_probe": best_probe, "fine_tuned": best_ft},
               "fine_tune": {"epochs": args.epochs, "batch": 16, "lr_backbone": 3e-5, "lr_head": 1e-3,
                             "trainable_params": n_train_params, "total_params": n_params,
                             "augmentation": "SpecAugment (2 time + 2 frequency masks) + random circular shift"},
               "most_confused": [{"count": c, "true": a, "predicted": b} for c, a, b in pairs],
               "biggest_gains": gains[:5], "per_class": per_class,
               "history": {"linear_probe": hist_probe, "fine_tuned": hist_ft},
               "minutes": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)

    lines = ["# CLAP on ESC-50: zero-shot vs linear probe vs fine-tuning", "",
             f"Model `{metrics['model']}` on {device}. Train folds 1-3 ({len(tr)} clips), best epoch chosen on fold 4 "
             f"({len(va)}), test = fold 5 ({len(te)} clips, {n} classes), never used for any choice.", "",
             "| Version | What is trained | Test accuracy |", "|---|---|---|",
             f"| A. Zero-shot | nothing | {acc_zs:.1%} |",
             f"| B. Linear probe | a linear classifier on frozen embeddings (best epoch {best_probe}) | {acc_lp:.1%} |",
             f"| C. Fine-tuned | last audio stage + projection + cosine classifier, {n_train_params / 1e6:.1f} M of "
             f"{n_params / 1e6:.1f} M parameters (best epoch {best_ft} of {args.epochs}) | {acc_ft:.1%} |", "",
             "## Most confused pairs after fine-tuning (test fold)", "", "| True | Predicted as | Clips |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for c, a, b in pairs]
    lines += ["", "## Biggest gains from fine-tuning (test fold, per class)", "", "| Class | Zero-shot | Fine-tuned |",
              "|---|---|---|"]
    lines += [f"| {r['class']} | {r['zero_shot']:.0%} | {r['fine_tuned']:.0%} |" for r in gains[:5]]
    lines += ["", f"Run time: {metrics['minutes']} minutes. Figures: curves.png, accuracy.png, confusion.png, tsne.png."]
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    zpath = os.path.join(os.path.dirname(args.out), "finetune_results.zip")
    with zipfile.ZipFile(zpath, "w") as z:
        for name in ("metrics.json", "results.md", "curves.png", "accuracy.png", "confusion.png", "tsne.png"):
            z.write(os.path.join(args.out, name), f"finetune/{name}")
    print("\n".join(lines))
    log(f"done in {metrics['minutes']} min -> {zpath}")


if __name__ == "__main__":
    main()
