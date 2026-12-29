"""Self-contained PyTorch Lightning DataModule for curated MONET (LAION/COYO 80/20) + cached eval galleries.

Reads read-only from the verified scratch caches in /gpfs/scratch/acw749/nclap/results/ without importing nCLAP.
Streams training shards via bounded HTTPS range requests with parallel JPEG decode and SHA-256 holdout exclusion.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import queue
import random
import re
import tarfile
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import lightning.pytorch as pl
import numpy as np
import requests
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, IterableDataset

BASE_CACHE = Path("/gpfs/scratch/acw749/nclap/results/pliap_100k_20261217")
CURATED_CACHE = Path("/gpfs/scratch/acw749/nclap/results/pliap_curated_20261219")
DATASET = "jasperai/monet"
CHUNK_BYTES = 16 << 20
MAX_SHARD_BYTES = 64 << 30


def _decode_jpeg_224_u8(blob: bytes) -> np.ndarray:
    """Fast libjpeg-turbo DCT-draft decode to RGB uint8 224x224x3 (3-4x faster than full-res bicubic)."""
    with Image.open(io.BytesIO(blob), formats=["JPEG"]) as im:
        if im.width * im.height > 50_000_000:
            raise ValueError("oversized")
        im.draft("RGB", (224, 224))
        rgb = ImageOps.fit(
            ImageOps.exif_transpose(im).convert("RGB"),
            (224, 224),
            method=Image.Resampling.BILINEAR,
        )
        return np.array(rgb, dtype=np.uint8)


class _RangePrefix:
    """Bounded HTTP range reader with retry."""

    def __init__(self, rev: str, shard: str):
        self.url = f"https://huggingface.co/datasets/{DATASET}/resolve/{rev}/{shard}"
        self.pos, self.end = 0, MAX_SHARD_BYTES
        self.buf = io.BytesIO()
        self.session = requests.Session()

    def read(self, size: int) -> bytes:
        data = self.buf.read(size)
        if data or self.pos >= self.end:
            return data
        last = min(self.pos + CHUNK_BYTES, self.end) - 1
        for attempt in range(4):
            try:
                headers = {"Range": f"bytes={self.pos}-{last}", "Accept-Encoding": "identity"}
                with self.session.get(self.url, headers=headers, timeout=(12, 40), stream=True) as r:
                    r.raise_for_status()
                    span, total = r.headers.get("Content-Range", "").split("/")
                    end = min(last, int(total) - 1)
                    if r.status_code != 206 or span != f"bytes {self.pos}-{end}":
                        raise ValueError("unexpected HTTP range")
                    body = r.raw.read(end + 1 - self.pos)
                    if len(body) != end + 1 - self.pos:
                        raise IOError("truncated chunk")
                self.end = min(self.end, int(total))
                self.pos = end + 1
                self.buf = io.BytesIO(body)
                return self.buf.read(size)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        return b""

    def close(self):
        self.session.close()


class _AheadStream:
    """Async single-chunk read-ahead wrapper over _RangePrefix (hides HTTP latency behind tar+JPEG decode)."""

    def __init__(self, source: _RangePrefix, pool: ThreadPoolExecutor):
        self.source = source
        self.buf = memoryview(b"")
        self.future = pool.submit(self.source.read, CHUNK_BYTES)
        self.pool = pool

    def read(self, n: int) -> bytes:
        if not self.buf:
            if self.future is None:
                return b""
            block = self.future.result()
            self.buf = memoryview(block)
            self.future = self.pool.submit(self.source.read, CHUNK_BYTES) if block else None
        out = bytes(self.buf[:n])
        self.buf = self.buf[n:]
        return out

    def close(self):
        if self.future and not self.future.cancel():
            self.future.add_done_callback(lambda _f: self.source.close())
        else:
            self.source.close()


DENSE_CAPTION_FIELDS = (
    "caption_florence-2-large",
    "caption_internvl-3-8b",
    "caption_sharegpt4v-7b",
    "caption_gemini-2.5-flash-lite",
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _sample_subcaption(text: str, rng_byte: int, max_chars: int = 240) -> str:
    """DreamLIP/CLIPS-style random 1-2 sentence sampling for long dense captions so secondary attributes are learned."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if len(sents) <= 1:
        return text
    n_take = 1 if (rng_byte & 1) == 0 else 2
    # 50% opening span (main subject), 50% random interior/later span (secondary objects & attributes)
    if (rng_byte & 2) == 0 or len(sents) <= n_take:
        start = 0
    else:
        start = (rng_byte >> 2) % (len(sents) - n_take + 1)
    return " ".join(sents[start : start + n_take]).strip()


def _select_caption(meta: dict, caption_policy: str, seed: int, shard: str, key: str) -> str | None:
    """Select caption string according to caption_policy ('original', 'mixed', or 'multicap')."""
    if caption_policy == "original":
        cap = meta.get("caption_original")
        return cap.strip() if isinstance(cap, str) and cap.strip() else None

    h = hashlib.sha256(f"{seed}/{shard}/{key}".encode()).digest()
    if caption_policy == "mixed":
        field = "caption_original" if h[0] < 128 else "caption_florence-2-large"
        cap = meta.get(field)
        return cap.strip() if isinstance(cap, str) and cap.strip() else None

    if caption_policy == "multicap":
        orig = meta.get("caption_original")
        has_orig = isinstance(orig, str) and bool(orig.strip())
        # 30% original alt-text when available (keeps concise web/human query style); 70% diverse dense VLM captions
        if has_orig and h[0] < 77:
            return orig.strip()
        avail = [meta[f].strip() for f in DENSE_CAPTION_FIELDS if isinstance(meta.get(f), str) and meta[f].strip()]
        if avail:
            chosen = avail[h[1] % len(avail)]
            return _sample_subcaption(chosen, h[2])
        return orig.strip() if has_orig else None

    raise ValueError(f"Unknown caption_policy: {caption_policy}")


def _iter_shard_items(
    rev: str,
    shard: str,
    seed: int = 17,
    caption_policy: str = "original",
    fetch_pool: ThreadPoolExecutor | None = None,
):
    """Yield (rgb_u8_224x224x3, caption_str, digest_hex, source_id) from one MONET tar shard."""
    raw_stream = _RangePrefix(rev, shard)
    stream = _AheadStream(raw_stream, fetch_pool) if fetch_pool is not None else raw_stream
    key, parts = None, {}
    try:
        with tarfile.open(fileobj=stream, mode="r|", bufsize=256 * 1024) as tar:
            for entry in tar:
                ident, _, suffix = entry.name.partition(".")
                if not entry.isfile() or suffix not in ("jpg", "json"):
                    continue
                if ident != key:
                    parts, key = {}, ident
                if entry.size > 32 * 1024 ** 2 or suffix in parts:
                    continue
                fobj = tar.extractfile(entry)
                if fobj is None:
                    continue
                parts[suffix] = fobj.read()
                if len(parts) != 2:
                    continue
                blob, raw = parts["jpg"], parts["json"]
                parts = {}
                try:
                    meta = json.loads(raw)
                    caption = _select_caption(meta, caption_policy, seed, shard, key or "")
                    if not caption:
                        continue
                    source = str(meta.get("id", key))
                    digest = hashlib.sha256(blob).hexdigest()
                    arr = _decode_jpeg_224_u8(blob)
                except Exception:
                    continue
                yield arr, caption, digest, source
    finally:
        stream.close()


def load_eval_galleries(
    base_cache: Path = BASE_CACHE,
    curated_cache: Path = CURATED_CACHE,
    smoke: bool = False,
    caption_policy: str = "original",
) -> tuple[dict[str, list[tuple[torch.Tensor, list[str], str]]], set[str], set[str]]:
    """Load cached evaluation galleries + forbidden digests/sources.

    Returns:
        galleries: dict mapping pool_name -> list of (uint8_3x224x224, list[str] captions, digest_str)
        forbid_digests: set of SHA-256 digests excluded from training
        forbid_sources: set of source IDs excluded from training
    """
    galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]] = {}
    forbid_digests: set[str] = set()
    forbid_sources: set[str] = set()

    # 1. Flickr30K (1000 imgs / 5000 caps) & COCO (5000 imgs / 25010 caps)
    for fname, key in (("flickr30k.pt", "flickr30k"), ("captions.pt", "coco")):
        d = torch.load(base_cache / fname, map_location="cpu", mmap=True, weights_only=False)
        rows = []
        for x, caps, dig in d.values():
            forbid_digests.add(dig)
            rows.append((x, list(caps), dig))
        galleries[key] = rows[:64] if smoke else rows

    # 2. Curated MONET held-out (2048 LAION/COYO 80/20): keep orig100-heldout.pt for both 'original' & 'multicap'
    # so all 4 eval galleries remain 100% identical across data-mix experiments!
    orig_path = curated_cache / "orig100_1221" / "orig100-heldout.pt"
    mixed_path = curated_cache / "image-heldout.pt"
    heldout_path = orig_path if (caption_policy in ("original", "multicap") and orig_path.exists()) else mixed_path
    cur_rows = torch.load(heldout_path, map_location="cpu", weights_only=True)
    monet_cur = []
    for x, caps, meta in cur_rows:
        dig = meta["digest"] if isinstance(meta, dict) else str(meta)
        src_id = meta.get("source", "") if isinstance(meta, dict) else ""
        forbid_digests.add(dig)
        if src_id:
            forbid_sources.add(str(src_id))
        cap_list = list(caps) if isinstance(caps, (list, tuple)) else [str(caps)]
        monet_cur.append((x, cap_list, dig))
    galleries["monet_heldout"] = monet_cur[:64] if smoke else monet_cur

    # Also forbid digests/sources from the other curated holdout file if both exist
    other_path = mixed_path if heldout_path == orig_path else orig_path
    if other_path.exists():
        for _, _, meta in torch.load(other_path, map_location="cpu", weights_only=True):
            if isinstance(meta, dict):
                if "digest" in meta:
                    forbid_digests.add(meta["digest"])
                if meta.get("source"):
                    forbid_sources.add(str(meta["source"]))

    # 3. MONET Florence held-out (reserved 16 shards -> 2048 pairs)
    fl_saved = torch.load(base_cache / "heldout-jasperai_monet.pt", map_location="cpu", mmap=True, weights_only=False)
    kept = []
    for group in fl_saved["groups"]:
        for x, t, m in group:
            dig = m["digest"]
            src_id = str(m.get("source", ""))
            if dig in forbid_digests or (src_id and src_id in forbid_sources):
                continue
            forbid_digests.add(dig)
            if src_id:
                forbid_sources.add(src_id)
            x_u8 = x if x.dtype == torch.uint8 else (x * 127.5 + 127.5).round().clamp(0, 255).to(torch.uint8)
            kept.append((x_u8, [t], dig))
    random.Random(17).shuffle(kept)
    # Split off 100 disjoint images for the zero-leakage reference bank (bank_z & bank_prior_pmi)
    ref_bank = kept[2048 : 2048 + 100] if len(kept) >= 2148 else kept[-100:]
    monet_fl = kept[:2048]
    galleries["monet_florence"] = monet_fl[:64] if smoke else monet_fl
    galleries["ref_bank"] = ref_bank[:24] if smoke else ref_bank
    return galleries, forbid_digests, forbid_sources


class _MONETStreamDataset(IterableDataset):
    """Multi-process + multi-threaded read-ahead HTTPS range-streaming MONET dataset (laion_coyo 80/20 or all5 mix)."""

    def __init__(
        self,
        rev: str,
        subset_specs: list[tuple[list[str], int]],
        forbid_digests: set[str],
        forbid_sources: set[str],
        batch_size: int = 128,
        seed: int = 17,
        caption_policy: str = "original",
        tokenizer_name: str | None = "bert-base-uncased",
        max_text_len: int = 64,
    ):
        super().__init__()
        self.rev = rev
        # list of (shards_list, n_worker_threads_for_subset); batcher draws 1 item per worker round-robin
        self.subset_specs = subset_specs
        self.n_workers = sum(nw for _, nw in subset_specs)
        self.forbid_digests = forbid_digests
        self.forbid_sources = forbid_sources
        self.batch_size = batch_size
        self.seed = seed
        self.caption_policy = caption_policy
        self.tokenizer_name = tokenizer_name
        self.max_text_len = max_text_len

    def __iter__(self) -> Iterator[dict[str, object]]:
        wi = torch.utils.data.get_worker_info()
        proc_id = 0 if wi is None else wi.id
        n_procs = 1 if wi is None else wi.num_workers

        # Assign each thread (subset_shards, w_idx, stride) cleanly across DataLoader worker processes
        worker_assignments: list[tuple[list[str], int, int]] = []
        for shards, nw in self.subset_specs:
            my_shards = shards[proc_id::n_procs]
            for w_idx in range(nw):
                worker_assignments.append((my_shards, w_idx, nw))

        tokenizer = None
        if self.tokenizer_name:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, local_files_only=True)

        stop = threading.Event()
        queues = [queue.Queue(maxsize=256) for _ in range(self.n_workers)]
        batch_q: queue.Queue = queue.Queue(maxsize=4)
        seen_digests = set(self.forbid_digests)
        lock = threading.Lock()
        fetch_pool = ThreadPoolExecutor(max_workers=self.n_workers, thread_name_prefix="http_ahead")

        def worker_fn(idx: int):
            shards, w_idx, stride = worker_assignments[idx]
            rng = random.Random(self.seed + 901 + proc_id * 37 + idx)
            buf = []
            epoch = 0
            while not stop.is_set():
                order = shards[w_idx::stride]
                if epoch > 0:
                    order = list(order)
                    rng.shuffle(order)
                for shard in order:
                    if stop.is_set():
                        return
                    try:
                        for arr, caption, dig, src_id in _iter_shard_items(
                            self.rev,
                            shard,
                            seed=self.seed,
                            caption_policy=self.caption_policy,
                            fetch_pool=fetch_pool,
                        ):
                            if stop.is_set():
                                return
                            if src_id in self.forbid_sources:
                                continue
                            with lock:
                                if dig in seen_digests:
                                    continue
                                seen_digests.add(dig)
                            buf.append((arr, caption))
                            if len(buf) >= 64:
                                item = buf.pop(rng.randrange(len(buf)))
                                while not stop.is_set():
                                    try:
                                        queues[idx].put(item, timeout=0.5)
                                        break
                                    except queue.Full:
                                        continue
                    except Exception:
                        time.sleep(1.0)
                        continue
                epoch += 1

        # Exact proportional cycle across all worker streams (e.g. 4:1 LAION:COYO or 3:1:1:1:1 all5)
        cycle = list(range(self.n_workers))

        def batcher_fn():
            seq = 0
            while not stop.is_set():
                arrs, texts = [], []
                for _ in range(self.batch_size):
                    q_idx = cycle[seq % len(cycle)]
                    seq += 1
                    while not stop.is_set():
                        try:
                            arr, cap = queues[q_idx].get(timeout=0.5)
                            arrs.append(arr)
                            texts.append(cap)
                            break
                        except queue.Empty:
                            continue
                    if stop.is_set():
                        return
                batch_u8 = np.stack(arrs, axis=0)  # (B, 224, 224, 3) uint8
                item: dict[str, object] = {"images_u8": batch_u8, "texts": texts}
                if tokenizer is not None:
                    enc = tokenizer(
                        texts,
                        padding="max_length",
                        truncation=True,
                        max_length=self.max_text_len,
                        return_tensors="np",
                    )
                    item["input_ids_np"] = enc["input_ids"].astype(np.int64, copy=False)
                    item["attention_mask_np"] = enc["attention_mask"].astype(np.bool_, copy=False)
                while not stop.is_set():
                    try:
                        batch_q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        threads = [threading.Thread(target=worker_fn, args=(i,), daemon=True) for i in range(self.n_workers)]
        threads.append(threading.Thread(target=batcher_fn, daemon=True))
        for t in threads:
            t.start()

        try:
            while True:
                raw_b = batch_q.get()
                out: dict[str, object] = {
                    "images": torch.from_numpy(raw_b["images_u8"]),
                    "texts": raw_b["texts"],
                }
                if "input_ids_np" in raw_b:
                    out["input_ids"] = torch.from_numpy(raw_b["input_ids_np"])
                    out["attention_mask"] = torch.from_numpy(raw_b["attention_mask_np"])
                yield out
        finally:
            stop.set()
            fetch_pool.shutdown(wait=False, cancel_futures=True)


class _LocalSmokeDataset(IterableDataset):
    """Offline smoke dataset cycling over a small cached MONET tensor slice for fast contract tests."""

    def __init__(self, rows: list[tuple[torch.Tensor, list[str], str]], batch_size: int = 16):
        super().__init__()
        self.rows = rows
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[dict[str, object]]:
        rng = random.Random(17)
        while True:
            imgs, texts = [], []
            for _ in range(self.batch_size):
                x_u8, caps, _ = self.rows[rng.randrange(len(self.rows))]
                imgs.append(x_u8)
                texts.append(caps[0])
            yield {"images": torch.stack(imgs, dim=0), "texts": texts}


class MONETDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for Stage 1 MONET image-text training + 4 cached evaluation galleries."""

    def __init__(
        self,
        batch_size: int = 128,
        seed: int = 17,
        caption_policy: str = "original",
        data_mix: str = "laion_coyo",
        smoke: bool = False,
        num_workers: int = 4,
        tokenizer_name: str | None = "bert-base-uncased",
        max_text_len: int = 64,
        base_cache: str = str(BASE_CACHE),
        curated_cache: str = str(CURATED_CACHE),
    ):
        super().__init__()
        self.batch_size = batch_size
        self.seed = seed
        self.caption_policy = caption_policy
        self.data_mix = data_mix
        self.smoke = smoke
        self.num_workers = 0 if smoke else num_workers
        self.tokenizer_name = tokenizer_name
        self.max_text_len = max_text_len
        self.base_cache = Path(base_cache)
        self.curated_cache = Path(curated_cache)
        self.eval_galleries: dict[str, list[tuple[torch.Tensor, list[str], str]]] = {}
        self.forbid_digests: set[str] = set()
        self.forbid_sources: set[str] = set()
        self.train_ds: IterableDataset | None = None

    def setup(self, stage: str | None = None):
        if self.eval_galleries:
            return
        self.eval_galleries, self.forbid_digests, self.forbid_sources = load_eval_galleries(
            self.base_cache, self.curated_cache, smoke=self.smoke, caption_policy=self.caption_policy
        )
        if self.smoke:
            self.train_ds = _LocalSmokeDataset(self.eval_galleries["monet_heldout"], batch_size=self.batch_size)
            return

        manifest = json.loads((self.base_cache / "jasperai_monet.json").read_text())
        rev = manifest["rev"]
        files = manifest["files"][16:]  # exclude original 16 reserved Florence holdout shards
        laion = [p for p in files if p.split("/")[1] == "laion"][8:]  # exclude 8 curated holdout shards
        coyo = [p for p in files if p.split("/")[1] == "coyo"][2:]    # exclude 2 curated holdout shards

        if self.data_mix == "laion_coyo":
            subset_specs = [(laion, 4), (coyo, 1)]
        elif self.data_mix == "all5":
            cc_by = [p for p in files if p.split("/")[1] == "commoncatalog-cc-by"]
            mega = [p for p in files if p.split("/")[1] == "megalith10m"]
            cc12m = [p for p in files if p.split("/")[1] == "cc12m"]
            # Balanced 7-stream mix across all 5 MONET subsets (~105M unique images):
            # 3/7 LAION (~43%), 1/7 COYO (~14%), 1/7 CommonCatalog-CC-BY (~14%), 1/7 Megalith10M (~14%), 1/7 CC12M (~14%)
            subset_specs = [(laion, 3), (coyo, 1), (cc_by, 1), (mega, 1), (cc12m, 1)]
        else:
            raise ValueError(f"Unknown data_mix: {self.data_mix}")

        self.train_ds = _MONETStreamDataset(
            rev=rev,
            subset_specs=subset_specs,
            forbid_digests=self.forbid_digests,
            forbid_sources=self.forbid_sources,
            batch_size=self.batch_size,
            seed=self.seed,
            caption_policy=self.caption_policy,
            tokenizer_name=self.tokenizer_name,
            max_text_len=self.max_text_len,
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None
        # Multi-process DataLoader (4 independent GILs -> 16 LAION + 4 COYO HTTPS/libjpeg streams!)
        kwargs = dict(
            batch_size=None,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        if self.num_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 3
        return DataLoader(self.train_ds, **kwargs)
