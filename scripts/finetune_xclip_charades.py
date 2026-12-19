"""Train and fine-tune X-CLIP to tell OPENING from CLOSING (Charades), and test it on our own door video.

    python scripts/finetune_xclip_charades.py           # Colab T4: about 40-60 minutes (the 13 GB download is most of it)
    python scripts/finetune_xclip_charades.py --smoke   # tiny random model + made-up videos (checks the code on a CPU)

Charades (AllenAI): 9,848 videos of everyday indoor activities, 157 action classes with start/end times.
We keep the open/close pairs: door, window, refrigerator, closet/cabinet, laptop, book (12 classes) and cut one
2-second clip (8 frames, exactly what X-CLIP reads in our app) from the middle of each labelled action.
Train = Charades' official training videos (15% of them held out to choose the best epoch);
test = Charades' official test videos, never used for any choice.

Three versions, all tested on the same clips:
  A. zero-shot      X-CLIP as it is (the app today): nearest class text, e.g. "opening a door"
  B. linear probe   X-CLIP frozen; a linear classifier trained on its video embeddings
  C. fine-tuned     X-CLIP's last 2 vision layers + frame-integration transformer + projection unfrozen,
                    cosine classifier started from the zero-shot text vectors
Extra check: our own subway-door video (R211, the project's door), where the true opening and closing
frames are known: for each 2-s window inside the opening or the closing, is it called "opening a door" or
"closing a door"?

Writes results/xclip_finetune/ (metrics.json, results.md, curves.png, accuracy.png, confusion.png, door_test.png)
and results/xclip_finetune_results.zip.
"""
import argparse
import copy
import csv
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
VIDEO_URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"
ANNOT_URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip"
DOOR_URL = "https://commons.wikimedia.org/wiki/Special:FilePath/R211_Door_Closing.webm"
MODEL_ID = "microsoft/xclip-base-patch32"
OBJECTS = ["door", "window", "refrigerator", "closet/cabinet", "laptop", "book"]
N_FRAMES, CLIP_S = 8, 2.0
SEED = 0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data: Charades
def download(url: str, path: str) -> str:
    import requests
    if os.path.exists(path):
        return path
    log(f"downloading {os.path.basename(path)} ...")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        total, done, step = int(r.headers.get("content-length", 0)), 0, 1 << 30
        with open(path + ".part", "wb") as f:
            for chunk in r.iter_content(8 << 20):
                f.write(chunk)
                done += len(chunk)
                if done // step != (done - len(chunk)) // step:
                    log(f"  {done / 1e9:.1f} of {total / 1e9:.1f} GB")
    os.replace(path + ".part", path)
    return path


def read_classes(path: str) -> dict:
    """{'c006': 'Closing a door', ...} from Charades_v1_classes.txt."""
    out = {}
    for line in open(path):
        line = line.strip()
        if line:
            code, name = line.split(" ", 1)
            out[code] = name
    return out


def select_classes(classes: dict) -> list:
    """[(code, name)] for 'Opening a X' / 'Closing a X' with X in OBJECTS, both directions present."""
    found = {}
    for code, name in classes.items():
        m = re.fullmatch(r"(Opening|Closing) (?:a |an |the )?(.+)", name)
        if m and m.group(2) in OBJECTS:
            found[(m.group(2), m.group(1))] = (code, name)
    out = []
    for obj in OBJECTS:
        if (obj, "Opening") in found and (obj, "Closing") in found:
            out += [found[(obj, "Opening")], found[(obj, "Closing")]]
    return out


def read_instances(csv_path: str, codes: dict) -> list:
    """[(video_id, label_index, start_s, end_s)] for the selected classes."""
    out = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            for item in (row["actions"] or "").split(";"):
                parts = item.split()
                if len(parts) == 3 and parts[0] in codes:
                    s, e = float(parts[1]), float(parts[2])
                    if e > s:
                        out.append((row["id"], codes[parts[0]], s, e))
    return out


def cap_per_class(instances: list, cap: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for x in instances:
        by[x[1]].append(x)
    out = []
    for k in sorted(by):
        items = by[k]
        idx = rng.permutation(len(items))[:cap]
        out += [items[i] for i in sorted(idx)]
    return out


# ---------------------------------------------------------------- frames
def frame_times(center: float, duration: float) -> list:
    """8 frame times across a 2-s window centred on `center`, kept inside the video."""
    c = min(max(center, CLIP_S / 2), max(CLIP_S / 2, duration - CLIP_S / 2))
    return [c - CLIP_S / 2 + CLIP_S / N_FRAMES * (k + 0.5) for k in range(N_FRAMES)]


def clip_frames(path: str, center: float, duration: float, size: int) -> np.ndarray:
    """8 frames (4 per second) of the 2-s window centred on `center`, as uint8 (8, size, size, 3).

    One fast ffmpeg call: seek to the window start, take 4 frames a second, scale + centre-crop to a square."""
    start = frame_times(center, duration)[0] - CLIP_S / N_FRAMES / 2
    vf = f"fps={N_FRAMES / CLIP_S:g},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}"
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{CLIP_S + 0.3:.3f}", "-i", path,
                          "-vf", vf, "-frames:v", str(N_FRAMES), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    n = len(out) // (size * size * 3)
    if n == 0:
        raise ValueError("no frames decoded")
    frames = np.frombuffer(out[:n * size * size * 3], dtype=np.uint8).reshape(n, size, size, 3)
    if n < N_FRAMES:  # very end of a video: repeat the last frame
        frames = np.concatenate([frames, np.repeat(frames[-1:], N_FRAMES - n, axis=0)])
    return frames


def video_duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out else 0.0


def build_clips(instances: list, video_path, size: int, store_path: str, workers: int = 6) -> tuple:
    """All clips as a uint8 memmap (N, 8, size, size, 3) on disk; one ffmpeg call per clip, several at a time."""
    from concurrent.futures import ThreadPoolExecutor
    store = np.lib.format.open_memmap(store_path, mode="w+", dtype=np.uint8, shape=(len(instances), N_FRAMES, size, size, 3))
    ok = np.zeros(len(instances), bool)
    durations = {}

    def one(i):
        vid, _, s, e = instances[i]
        path = video_path(vid)
        if vid not in durations:
            durations[vid] = video_duration(path)
        store[i] = clip_frames(path, (s + e) / 2, durations[vid], size)
        return i

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, i) for i in range(len(instances))]
        for n, f in enumerate(futures):
            try:
                ok[f.result()] = True
            except Exception as exc:  # missing or broken video: skip that clip
                if (~ok[:n + 1]).sum() <= 5:
                    log(f"  skipped clip {n}: {str(exc)[:120]}")
            if (n + 1) % 500 == 0:
                log(f"  {n + 1} of {len(instances)} clips")
    store.flush()
    log(f"clips ready: {int(ok.sum())} of {len(instances)}")
    return store, ok


# ---------------------------------------------------------------- model
class XClip:
    def __init__(self, smoke: bool, device: str):
        from transformers import XCLIPConfig, XCLIPModel, XCLIPProcessor
        self.device = device
        if smoke:
            cfg = XCLIPConfig(
                text_config={"vocab_size": 100, "hidden_size": 32, "intermediate_size": 37, "num_hidden_layers": 1,
                             "num_attention_heads": 2, "max_position_embeddings": 40},
                vision_config={"hidden_size": 32, "intermediate_size": 37, "num_hidden_layers": 2, "num_attention_heads": 2,
                               "image_size": 32, "patch_size": 16, "num_frames": N_FRAMES, "mit_hidden_size": 32,
                               "mit_intermediate_size": 64, "mit_num_hidden_layers": 1, "mit_num_attention_heads": 2},
                projection_dim=32, prompt_layers=1, prompt_attention_heads=2, prompt_num_attention_heads=2)
            self.model, self.tokenizer = XCLIPModel(cfg), None
            mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
        else:
            self.model = XCLIPModel.from_pretrained(MODEL_ID)
            proc = XCLIPProcessor.from_pretrained(MODEL_ID)
            self.tokenizer = proc.tokenizer
            mean, std = proc.image_processor.image_mean, proc.image_processor.image_std
        self.size = self.model.config.vision_config.image_size
        self.mean = torch.tensor(mean).view(1, 1, 3, 1, 1).to(device)
        self.std = torch.tensor(std).view(1, 1, 3, 1, 1).to(device)
        self.model.to(device).eval()

    def pixels(self, clips_uint8: np.ndarray, flip: bool = False) -> torch.Tensor:
        """uint8 (B, 8, H, W, 3) -> normalised float (B, 8, 3, H, W) on the device."""
        x = torch.from_numpy(np.ascontiguousarray(clips_uint8)).to(self.device).permute(0, 1, 4, 2, 3).float() / 255.0
        if flip:
            x = torch.flip(x, dims=[4])
        return (x - self.mean) / self.std

    def video_embed(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model.get_video_features(pixel_values=pixel_values)

    @torch.no_grad()
    def embed_all(self, clips: np.ndarray, idx: np.ndarray, batch: int = 16) -> torch.Tensor:
        out = []
        for i in range(0, len(idx), batch):
            out.append(F.normalize(self.video_embed(self.pixels(clips[idx[i:i + batch]])), dim=-1).float().cpu())
        return torch.cat(out) if out else torch.zeros(0)

    @torch.no_grad()
    def text_embed(self, texts: list) -> torch.Tensor:
        if self.tokenizer is None:
            ids = torch.tensor([[(hash(t) + 7 * j) % 97 + 2 for j in range(6)] for t in texts])
            kw = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        else:
            kw = dict(self.tokenizer(texts, padding=True, return_tensors="pt"))
        kw = {k: v.to(self.device) for k, v in kw.items()}
        return F.normalize(self.model.get_text_features(**kw), dim=-1).float().cpu()

    def unfreeze_top(self) -> list:
        for p in self.model.parameters():
            p.requires_grad = False
        parts = list(self.model.vision_model.encoder.layers[-2:]) + [
            self.model.vision_model.post_layernorm, self.model.visual_projection, self.model.mit]
        params = [p for m in parts for p in m.parameters()]
        for p in params:
            p.requires_grad = True
        return params


def class_vectors(xc: XClip, names: list) -> torch.Tensor:
    texts = []
    for n in names:
        texts += [n.lower(), f"a person {n.lower()}"]
    t = xc.text_embed(texts).view(len(names), 2, -1).mean(1)
    return F.normalize(t, dim=-1)


# ---------------------------------------------------------------- training
def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(1) == y).float().mean()) if len(y) else float("nan")


def train_probe(e_tr, y_tr, e_va, y_va, n_classes, epochs=150, lr=1e-3):
    torch.manual_seed(SEED)
    mu, sd = e_tr.mean(0), e_tr.std(0) + 1e-6
    head = nn.Linear(e_tr.shape[1], n_classes)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    xs, xv = (e_tr - mu) / sd, (e_va - mu) / sd
    hist, best = [], (-1.0, None, 0)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(xs))
        tl, tc = 0.0, 0
        for i in range(0, len(xs), 64):
            j = perm[i:i + 64]
            out = head(xs[j])
            loss = F.cross_entropy(out, y_tr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += float(loss.detach()) * len(j)
            tc += int((out.argmax(1) == y_tr[j]).sum())
        head.eval()
        with torch.no_grad():
            ov = head(xv)
            vl, va = float(F.cross_entropy(ov, y_va)), accuracy(ov, y_va)
        hist.append({"epoch": ep + 1, "train_loss": tl / len(xs), "train_acc": tc / len(xs), "val_loss": vl, "val_acc": va})
        if va > best[0]:
            best = (va, copy.deepcopy(head.state_dict()), ep + 1)
    head.load_state_dict(best[1])
    return (lambda e: head((e - mu) / sd)), hist, best[2]


def finetune(xc: XClip, clips, y, tr, va, text_vecs, epochs, batch=8, scale=30.0):
    torch.manual_seed(SEED)
    dev = xc.device
    backbone = xc.unfreeze_top()
    head = nn.Parameter(text_vecs.clone().to(dev))
    opt = torch.optim.AdamW([{"params": backbone, "lr": 2e-5}, {"params": [head], "lr": 1e-3}], weight_decay=1e-4)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(SEED)

    def logits_of(idx, augment):
        # Augment with a left-right flip only: playing a clip backwards would turn "opening" into "closing".
        x = xc.pixels(clips[idx], flip=bool(augment and rng.random() < 0.5))
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            e = xc.video_embed(x)
        return scale * F.normalize(e.float(), dim=-1) @ F.normalize(head, dim=-1).T

    def evaluate(idx_all):
        tl, tc = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(idx_all), 16):
                j = idx_all[i:i + 16]
                out = logits_of(j, False)
                yy = y[j].to(dev)
                tl += float(F.cross_entropy(out, yy)) * len(j)
                tc += int((out.argmax(1) == yy).sum())
        return tl / len(idx_all), tc / len(idx_all)

    hist = []
    vl, vacc = evaluate(va)
    hist.append({"epoch": 0, "train_loss": None, "train_acc": None, "val_loss": vl, "val_acc": vacc})
    log(f"fine-tune epoch 0 (= zero-shot start): val acc {vacc:.3f}")
    best = (vacc, [p.detach().cpu().clone() for p in backbone], head.detach().cpu().clone(), 0)
    xc.model.eval()
    for ep in range(1, epochs + 1):
        perm = tr[np.random.default_rng(SEED + ep).permutation(len(tr))]
        tl, tc = 0.0, 0
        for i in range(0, len(perm), batch):
            j = np.sort(perm[i:i + batch])  # sorted indices read the memmap faster
            out = logits_of(j, True)
            yy = y[j].to(dev)
            loss = F.cross_entropy(out, yy)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += float(loss) * len(j)
            tc += int((out.argmax(1) == yy).sum())
        vl, vacc = evaluate(va)
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "train_acc": tc / len(tr), "val_loss": vl, "val_acc": vacc})
        log(f"fine-tune epoch {ep}: train loss {tl / len(tr):.3f} acc {tc / len(tr):.3f} | val loss {vl:.3f} acc {vacc:.3f}")
        if vacc > best[0]:
            best = (vacc, [p.detach().cpu().clone() for p in backbone], head.detach().cpu().clone(), ep)
    with torch.no_grad():
        for p, b in zip(backbone, best[1]):
            p.copy_(b.to(dev))
        head.copy_(best[2].to(dev))
    def classify(clip_batch_uint8):
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                e = xc.video_embed(xc.pixels(clip_batch_uint8))
            return (scale * F.normalize(e.float(), dim=-1) @ F.normalize(head, dim=-1).T).float().cpu()
    return classify, hist, best[3]


# ---------------------------------------------------------------- our door video
def door_windows(path: str, door: dict, size: int):
    """2-s windows every 0.25 s; truth 'open' / 'close' / '' by the window centre, from the frame annotation."""
    fps = door["fps"]
    op = (door["opening_start_frame"] / fps, door["opening_end_frame"] / fps)
    cl = (door["closing_start_frame"] / fps, door["closing_end_frame"] / fps)
    dur = video_duration(path)
    centers = np.arange(CLIP_S / 2, dur - CLIP_S / 2 + 1e-6, 0.25)
    truth = ["open" if op[0] <= c <= op[1] else "close" if cl[0] <= c <= cl[1] else "" for c in centers]
    clips = np.stack([clip_frames(path, c, dur, size) for c in centers])
    return centers, truth, clips, op, cl


# ---------------------------------------------------------------- smoke data
def make_smoke_data(base: str, size: int = 64):
    """Tiny Charades look-alike: 2 objects x open/close, a bar sweeping right (opening) or left (closing)."""
    vids = os.path.join(base, "Charades_v1_480")
    os.makedirs(vids, exist_ok=True)
    classes = {"c006": "Closing a door", "c008": "Opening a door", "c089": "Closing a window", "c090": "Opening a window",
               "c100": "Holding a cup"}
    with open(os.path.join(base, "classes.txt"), "w") as f:
        f.writelines(f"{k} {v}\n" for k, v in classes.items())
    rows = {"train": [], "test": []}
    for n in range(16):
        code = ["c006", "c008", "c089", "c090"][n % 4]
        direction = 1 if code in ("c008", "c090") else -1
        color = "white" if code in ("c006", "c008") else "yellow"
        vid = f"V{n:03d}"
        x_expr = f"if(gt({direction},0),t*60,240-t*60)"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=240x160:d=4:r=10",
                        "-f", "lavfi", "-i", f"color=c={color}:s=30x80:d=4:r=10",
                        "-filter_complex", f"[0][1]overlay=x='{x_expr}':y=40:shortest=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", os.path.join(vids, f"{vid}.mp4")], check=True)
        rows["test" if n >= 12 else "train"].append({"id": vid, "actions": f"{code} 0.50 3.50", "length": "4"})
    paths = {}
    for split, rs in rows.items():
        p = os.path.join(base, f"Charades_v1_{split}.csv")
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "actions", "length"])
            w.writeheader()
            w.writerows(rs)
        paths[split] = p
    door = os.path.join(base, "door.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=240x160:d=9:r=30",
                    "-f", "lavfi", "-i", "color=c=white:s=30x80:d=9:r=30", "-filter_complex",
                    "[0][1]overlay=x='if(lt(t,4.5),t*40,180-(t-4.5)*40)':y=40:shortest=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", door], check=True)
    return os.path.join(base, "classes.txt"), paths, (lambda v: os.path.join(vids, f"{v}.mp4")), door


# ---------------------------------------------------------------- plots
def plot_all(out, hist_probe, hist_ft, accs, cm, names, door):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for r, (h, name, n) in enumerate(((hist_probe, "B. Linear probe (X-CLIP frozen)", 40),
                                      (hist_ft, "C. Fine-tuning (top layers unfrozen)", None))):
        h = h[:n] if n else h
        trn = [x for x in h if x["train_loss"] is not None]
        ax[r, 0].plot([x["epoch"] for x in trn], [x["train_loss"] for x in trn], "--", label="train")
        ax[r, 0].plot([x["epoch"] for x in h], [x["val_loss"] for x in h], label="validation")
        ax[r, 1].plot([x["epoch"] for x in trn], [x["train_acc"] for x in trn], "--", label="train")
        ax[r, 1].plot([x["epoch"] for x in h], [x["val_acc"] for x in h], label="validation")
        ax[r, 1].axhline(accs["zero_shot"], color="tab:red", ls=":", lw=1, label="zero-shot test accuracy")
        ax[r, 0].set(title=f"{name}: loss", xlabel="epoch", ylabel="cross-entropy")
        ax[r, 1].set(title=f"{name}: accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0, 1.01))
        ax[r, 0].legend(fontsize=8)
        ax[r, 1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels = ["A. zero-shot", "B. linear probe", "C. fine-tuned"]
    vals = [accs["zero_shot"], accs["linear_probe"], accs["fine_tuned"]]
    bars = ax.bar(labels, vals, color=["#9e9e9e", "tab:blue", "tab:orange"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center")
    ax.set(ylim=(0, 1.08), ylabel="test accuracy", title=f"Charades open/close test accuracy ({len(names)} classes)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "accuracy.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set(xlabel="predicted", ylabel="true", title="Fine-tuned X-CLIP on the Charades test clips")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "confusion.png"), dpi=130)
    plt.close(fig)

    if door is not None:
        fig, ax = plt.subplots(figsize=(10, 3.2))
        c = door["centers"]
        ax.axvspan(*door["opening"], color="tab:green", alpha=0.15, label="true opening")
        ax.axvspan(*door["closing"], color="tab:red", alpha=0.15, label="true closing")
        for r, key in enumerate(["zero_shot", "linear_probe", "fine_tuned"]):
            p = np.array(door["p_closing"][key])
            ax.plot(c, p, marker="o", ms=3, label=f"{key.replace('_', ' ')}: P(closing)")
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.set(xlabel="time in our door video (s)", ylabel="P(closing a door)", ylim=(-0.02, 1.02),
               title="Our subway-door video: opening or closing? (above 0.5 = 'closing')")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(os.path.join(out, "door_test.png"), dpi=130)
        plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--train-cap", type=int, default=160, help="most training clips per class")
    ap.add_argument("--test-cap", type=int, default=80, help="most test clips per class")
    ap.add_argument("--data-dir", default="/content/charades")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "xclip_finetune"))
    args = ap.parse_args()
    torch.manual_seed(SEED)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    xc = XClip(args.smoke, device)
    size = xc.size
    if args.smoke:
        classes_txt, csvs, video_path, door_path = make_smoke_data(args.data_dir)
    else:
        with zipfile.ZipFile(download(ANNOT_URL, os.path.join(args.data_dir, "Charades.zip"))) as z:
            z.extractall(args.data_dir)
        import glob
        def find(name):
            hits = glob.glob(os.path.join(args.data_dir, "**", name), recursive=True)
            if not hits:
                raise FileNotFoundError(f"{name} not found in the Charades annotations")
            return hits[0]
        classes_txt = find("Charades_v1_classes.txt")
        csvs = {s: find(f"Charades_v1_{s}.csv") for s in ("train", "test")}
        video_path = None  # set after the needed videos are extracted
        door_path = None

    chosen = select_classes(read_classes(classes_txt))
    names = [n for _, n in chosen]
    codes = {c: i for i, (c, _) in enumerate(chosen)}
    log(f"{len(names)} classes: {', '.join(names)}")
    train_all = read_instances(csvs["train"], codes)
    test_all = read_instances(csvs["test"], codes)
    train_inst = cap_per_class(train_all, args.train_cap, SEED)
    test_inst = cap_per_class(test_all, args.test_cap, SEED + 1)
    log(f"clips: train {len(train_inst)} (of {len(train_all)}), test {len(test_inst)} (of {len(test_all)})")

    if not args.smoke:
        zpath = download(VIDEO_URL, os.path.join(args.data_dir, "Charades_v1_480.zip"))
        need = {v for v, *_ in train_inst + test_inst}
        vdir = os.path.join(args.data_dir, "videos")
        os.makedirs(vdir, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            members = {os.path.splitext(os.path.basename(n))[0]: n for n in z.namelist() if n.endswith(".mp4")}
            log(f"extracting {len(need)} of {len(members)} videos ...")
            for v in need:
                if v in members:
                    target = os.path.join(vdir, f"{v}.mp4")
                    if not os.path.exists(target):
                        with z.open(members[v]) as src, open(target, "wb") as dst:
                            dst.write(src.read())
        video_path = lambda v: os.path.join(vdir, f"{v}.mp4")  # noqa: E731
        import requests
        from vms.data_prep import USER_AGENT
        door_path = os.path.join(args.data_dir, "R211_Door_Closing.webm")
        if not os.path.exists(door_path):
            r = requests.get(DOOR_URL, headers={"User-Agent": USER_AGENT}, timeout=120)
            r.raise_for_status()
            open(door_path, "wb").write(r.content)

    # decode all clips once (grouped per video) into uint8 arrays on disk
    log("decoding clips ...")
    all_inst = train_inst + test_inst
    clips, ok = build_clips(all_inst, video_path, size, os.path.join(args.data_dir, f"clips_{size}.npy"))
    y = torch.tensor([lab for _, lab, _, _ in all_inst])
    n_tr = len(train_inst)
    vids = np.array([v for v, *_ in all_inst])
    train_videos = sorted(set(vids[:n_tr]))
    rng = np.random.default_rng(SEED)
    val_videos = set(rng.choice(train_videos, size=max(1, round(0.15 * len(train_videos))), replace=False))
    idx = np.arange(len(all_inst))
    tr = idx[(idx < n_tr) & ok & ~np.isin(vids, list(val_videos))]
    va = idx[(idx < n_tr) & ok & np.isin(vids, list(val_videos))]
    te = idx[(idx >= n_tr) & ok]
    log(f"train {len(tr)} · validation {len(va)} · test {len(te)} clips (validation = 15% of training videos)")

    # A. zero-shot
    text_vecs = class_vectors(xc, names)
    emb = torch.zeros(len(all_inst), text_vecs.shape[1])
    good = idx[ok]
    emb[good] = xc.embed_all(clips, good)
    acc_zs = accuracy(emb[te] @ text_vecs.T, y[te])
    log(f"A. zero-shot test accuracy {acc_zs:.3f}")

    # B. linear probe
    probe, hist_probe, best_probe = train_probe(emb[tr], y[tr], emb[va], y[va], len(names))
    with torch.no_grad():
        acc_lp = accuracy(probe(emb[te]), y[te])
    log(f"B. linear probe test accuracy {acc_lp:.3f} (best epoch {best_probe})")

    # our door video, before fine-tuning (A and B)
    door = None
    door_open, door_close = names.index("Opening a door") if "Opening a door" in names else None, \
        names.index("Closing a door") if "Closing a door" in names else None
    if door_path and door_open is not None and door_close is not None:
        door_json = json.load(open(os.path.join(ROOT, "data", "annotations", "door_source.json")))
        if args.smoke:
            door_json = {"fps": 30, "opening_start_frame": 30, "opening_end_frame": 120, "closing_start_frame": 160,
                         "closing_end_frame": 240}
        centers, truth, dclips, op, cl = door_windows(door_path, door_json, size)
        demb = xc.embed_all(dclips, np.arange(len(dclips)))

        def p_close(logits):  # probability of "closing" between the two door classes
            two = torch.stack([logits[:, door_open], logits[:, door_close]], 1)
            return torch.softmax(two, 1)[:, 1].detach().numpy()
        with torch.no_grad():
            p_zs = p_close(30.0 * demb @ text_vecs.T)
            p_lp = p_close(probe(demb))
        door = {"centers": centers.tolist(), "truth": truth, "opening": op, "closing": cl,
                "p_closing": {"zero_shot": p_zs.tolist(), "linear_probe": p_lp.tolist()}}

    # C. fine-tuning
    ft, hist_ft, best_ft = finetune(xc, clips, y, tr, va, text_vecs, args.epochs)
    ft_test = torch.cat([ft(clips[te[i:i + 16]]) for i in range(0, len(te), 16)])
    acc_ft = accuracy(ft_test, y[te])
    log(f"C. fine-tuned test accuracy {acc_ft:.3f} (best epoch {best_ft})")
    if door is not None:
        door["p_closing"]["fine_tuned"] = p_close(torch.cat([ft(dclips[i:i + 16]) for i in range(0, len(dclips), 16)])).tolist()

    def direction_acc(logits, yy):
        """Opening vs closing right, whatever the object (classes come in opening/closing pairs)."""
        return float(((logits.argmax(1) % 2) == (yy % 2)).float().mean()) if len(yy) else float("nan")
    zs_test = emb[te] @ text_vecs.T
    with torch.no_grad():
        lp_test = probe(emb[te])
    dir_acc = {"zero_shot": direction_acc(zs_test, y[te]), "linear_probe": direction_acc(lp_test, y[te]),
               "fine_tuned": direction_acc(ft_test, y[te])}

    door_summary = None
    if door is not None:
        labeled = [i for i, t in enumerate(door["truth"]) if t]
        door_summary = {}
        for key, ps in door["p_closing"].items():
            right = sum((ps[i] > 0.5) == (door["truth"][i] == "close") for i in labeled)
            door_summary[key] = {"correct": int(right), "windows": len(labeled)}

    n = len(names)
    pred, true = ft_test.argmax(1).numpy(), y[te].numpy()
    cm = np.zeros((n, n), dtype=int)
    for t_, p_ in zip(true, pred):
        cm[t_, p_] += 1
    zs_pred = zs_test.argmax(1).numpy()
    per_class = [{"class": c, "n_test": int((true == k).sum()),
                  "zero_shot": float((zs_pred[true == k] == k).mean()) if (true == k).any() else None,
                  "fine_tuned": float((pred[true == k] == k).mean()) if (true == k).any() else None}
                 for k, c in enumerate(names)]
    accs = {"zero_shot": acc_zs, "linear_probe": acc_lp, "fine_tuned": acc_ft}
    plot_all(args.out, hist_probe, hist_ft, accs, cm, names, door)

    n_trainable = sum(p.numel() for p in xc.model.parameters() if p.requires_grad)
    n_params = sum(p.numel() for p in xc.model.parameters())
    metrics = {"dataset": "made-up smoke videos" if args.smoke else "Charades (AllenAI), open/close classes",
               "model": "tiny random X-CLIP" if args.smoke else MODEL_ID, "device": device, "classes": names,
               "split": {"train": len(tr), "val": len(va), "test": len(te), "train_cap_per_class": args.train_cap,
                         "test_cap_per_class": args.test_cap, "test_source": "Charades official test videos"},
               "test_accuracy": accs, "direction_accuracy": dir_acc,
               "best_epoch": {"linear_probe": best_probe, "fine_tuned": best_ft},
               "fine_tune": {"epochs": args.epochs, "batch": 8, "lr_backbone": 2e-5, "lr_head": 1e-3,
                             "trainable_params": n_trainable, "total_params": n_params,
                             "unfrozen": "last 2 vision layers, post-layernorm, visual projection, MIT",
                             "augmentation": "random left-right flip (never time reversal)"},
               "door_test": door_summary, "door_curve": door, "per_class": per_class,
               "history": {"linear_probe": hist_probe, "fine_tuned": hist_ft},
               "minutes": round((time.time() - t0) / 60, 1)}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1, default=float)

    L = ["# X-CLIP on Charades: opening vs closing", "",
         f"Model `{metrics['model']}` on {device}. {n} classes: {', '.join(names)}. "
         f"Clips: train {len(tr)}, validation {len(va)} (15% of training videos), test {len(te)} "
         "(Charades' official test videos, never used for any choice).", "",
         "| Version | What is trained | Test accuracy (all classes) | Opening vs closing right |", "|---|---|---|---|",
         f"| A. Zero-shot | nothing | {acc_zs:.1%} | {dir_acc['zero_shot']:.1%} |",
         f"| B. Linear probe | linear classifier on frozen video embeddings (best epoch {best_probe}) | {acc_lp:.1%} | {dir_acc['linear_probe']:.1%} |",
         f"| C. Fine-tuned | top of X-CLIP, {n_trainable / 1e6:.1f} M of {n_params / 1e6:.1f} M parameters (best epoch {best_ft} of {args.epochs}) | {acc_ft:.1%} | {dir_acc['fine_tuned']:.1%} |", ""]
    if door_summary:
        L += ["## Our own subway-door video (2-s windows inside the true opening or closing)", "",
              "| Version | Windows called the right direction |", "|---|---|"]
        L += [f"| {k.replace('_', ' ')} | {v['correct']} of {v['windows']} |" for k, v in door_summary.items()]
        L += [""]
    L += ["## Per class (test)", "", "| Class | Test clips | Zero-shot | Fine-tuned |", "|---|---|---|---|"]
    L += [f"| {r['class']} | {r['n_test']} | {r['zero_shot']:.0%} | {r['fine_tuned']:.0%} |" for r in per_class if r["n_test"]]
    L += ["", f"Run time: {metrics['minutes']} minutes. Figures: curves.png, accuracy.png, confusion.png, door_test.png."]
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    zpath = os.path.join(os.path.dirname(args.out), "xclip_finetune_results.zip")
    with zipfile.ZipFile(zpath, "w") as z:
        for name in ("metrics.json", "results.md", "curves.png", "accuracy.png", "confusion.png", "door_test.png"):
            fp = os.path.join(args.out, name)
            if os.path.exists(fp):
                z.write(fp, f"xclip_finetune/{name}")
    print("\n".join(L))
    log(f"done in {metrics['minutes']} min -> {zpath}")


if __name__ == "__main__":
    main()
