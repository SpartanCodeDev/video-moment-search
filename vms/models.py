"""CLAP (sounds) and X-CLIP (actions) scorers (PLAN §4.1).

torch and transformers are imported inside the functions that need them, so the
numpy helpers at the bottom (and the tests) work on a machine without torch.
"""

from __future__ import annotations

import numpy as np

CLAP_SR = 48000  # CLAP is trained on 48 kHz audio


def pick_device() -> str:
    """'cuda' if a GPU is available, else 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


class ClapScorer:
    """Cosine similarity between 1-s audio windows and text prompts."""

    def __init__(self, model_name: str, device: str, padding: str = "repeatpad",
                 batch_size: int = 32):
        from transformers import ClapModel, ClapProcessor
        self.device = device
        self.padding = padding
        self.batch_size = batch_size
        self.model = ClapModel.from_pretrained(model_name).to(device).eval()
        self.processor = ClapProcessor.from_pretrained(model_name)
        self._text_cache: dict[tuple, object] = {}

    def embed_texts(self, texts: list[str]):
        """(T, D) L2-normalized text embeddings, cached per list of texts."""
        import torch
        key = tuple(texts)
        if key not in self._text_cache:
            tokens = self.processor.tokenizer(texts, padding=True, return_tensors="pt")
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            with torch.no_grad():
                emb = self.model.get_text_features(**tokens)
            self._text_cache[key] = torch.nn.functional.normalize(emb.float(), dim=-1)
        return self._text_cache[key]

    def embed_windows(self, windows: list[np.ndarray], progress=None) -> np.ndarray:
        """(N, D) float32, L2-normalized audio embeddings (the features score_windows compares with text)."""
        import torch
        rows, done = [], 0
        for batch in _batches(windows, self.batch_size):
            # Calling the feature extractor directly works the same across transformers versions.
            features = self.processor.feature_extractor(
                [np.asarray(w, dtype=np.float32) for w in batch], sampling_rate=CLAP_SR,
                padding=self.padding, return_tensors="pt")
            features = {k: v.to(self.device) for k, v in features.items()}
            with torch.no_grad():
                audio_emb = self.model.get_audio_features(**features)
            audio_emb = torch.nn.functional.normalize(audio_emb.float(), dim=-1)
            rows.append(audio_emb.cpu().numpy())
            done += len(batch)
            if progress:
                progress(done, len(windows))
        if not rows:
            return np.zeros((0, self.model.config.projection_dim), dtype=np.float32)
        return np.concatenate(rows).astype(np.float32)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """(T, D) float32, L2-normalized text embeddings (free-text search, T21)."""
        return self.embed_texts(list(texts)).cpu().numpy().astype(np.float32)

    @property
    def logit_scale(self) -> float:
        """CLAP's learned temperature for audio-text similarity (14.3 if the model has none)."""
        try:
            return float(self.model.logit_scale_a.exp())
        except AttributeError:
            return 14.3

    def score_windows(self, windows: list[np.ndarray], texts: list[str],
                      progress=None) -> np.ndarray:
        """(N, T) cosine similarity of every audio window with every text."""
        text_emb = self.embed_text(texts)
        return (self.embed_windows(windows, progress) @ text_emb.T).astype(np.float32)


class XClipScorer:
    """Scores 8-frame video clips against action prompts with X-CLIP."""

    def __init__(self, model_name: str, device: str, batch_size: int = 16):
        from transformers import XCLIPModel, XCLIPProcessor
        self.device = device
        self.batch_size = batch_size
        self.model = XCLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = XCLIPProcessor.from_pretrained(model_name)
        self._text_cache: dict[tuple, np.ndarray] = {}

    def score_and_embed(self, clips: list[list[np.ndarray]], texts: list[str],
                        progress=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (cosine (N, T), logits (N, T), video_emb (N, D)) for N clips of 8 RGB frames each.

        X-CLIP's text features depend on the video ("video-conditioned prompts"),
        so we must run the full model and read logits_per_video; dividing by the
        logit scale turns the logits back into cosine similarities. The video
        embeddings come from the same forward pass (L2-normalized, float32).
        """
        import torch
        tokens = self.processor.tokenizer(texts, padding=True, return_tensors="pt")
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        cos_rows, logit_rows, emb_rows, done = [], [], [], 0
        for batch in _batches(clips, self.batch_size):
            pixels = self.processor(videos=[list(c) for c in batch],
                                    return_tensors="pt")["pixel_values"].to(self.device)
            with torch.no_grad():
                out = self.model(input_ids=tokens["input_ids"],
                                 attention_mask=tokens["attention_mask"], pixel_values=pixels)
                logits = out.logits_per_video.float()
                cosine = logits / self.model.logit_scale.exp().float()
                video_emb = torch.nn.functional.normalize(out.video_embeds.float(), dim=-1)
            logit_rows.append(logits.cpu().numpy())
            cos_rows.append(cosine.cpu().numpy())
            emb_rows.append(video_emb.cpu().numpy())
            done += len(batch)
            if progress:
                progress(done, len(clips))
        if not cos_rows:
            empty = np.zeros((0, len(texts)), dtype=np.float32)
            return empty, empty.copy(), np.zeros((0, self.model.config.projection_dim), dtype=np.float32)
        return (np.concatenate(cos_rows).astype(np.float32),
                np.concatenate(logit_rows).astype(np.float32),
                np.concatenate(emb_rows).astype(np.float32))

    def score_windows(self, clips: list[list[np.ndarray]], texts: list[str],
                      progress=None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (cosine (N, T), logits (N, T)); see score_and_embed."""
        cosine, logits, _ = self.score_and_embed(clips, texts, progress)
        return cosine, logits

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """(T, D) float32, L2-normalized plain text features (free-text search, T21).

        These are NOT video-conditioned, which is what lets us compare any text
        with the stored video embeddings without re-running the video.
        """
        import torch
        key = tuple(texts)
        if key not in self._text_cache:
            tokens = self.processor.tokenizer(list(texts), padding=True, return_tensors="pt")
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            with torch.no_grad():
                emb = self.model.get_text_features(input_ids=tokens["input_ids"],
                                                   attention_mask=tokens["attention_mask"])
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
            if len(self._text_cache) > 256:     # queries are few; just keep the cache small
                self._text_cache.clear()
            self._text_cache[key] = emb.cpu().numpy().astype(np.float32)
        return self._text_cache[key]

    @property
    def logit_scale(self) -> float:
        """X-CLIP's learned temperature (about 100)."""
        return float(self.model.logit_scale.exp())


def class_scores(matrix: np.ndarray, texts: list[str],
                 prompts_by_class: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Raw class score = mean over the class's prompt columns (PLAN §4.1)."""
    column = {t: i for i, t in enumerate(texts)}
    return {label: matrix[:, [column[p] for p in prompts]].mean(axis=1)
            for label, prompts in prompts_by_class.items()}


def softmax_class_scores(logits: np.ndarray, texts: list[str],
                         prompts_by_class: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Softmax over ALL prompt columns per row, then sum each class's columns."""
    shifted = logits - logits.max(axis=1, keepdims=True)  # subtract the max for numerical safety
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    column = {t: i for i, t in enumerate(texts)}
    return {label: probs[:, [column[p] for p in prompts]].sum(axis=1)
            for label, prompts in prompts_by_class.items()}
