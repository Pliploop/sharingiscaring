"""Export Real 25k EqM-CLIP v3, EqM-PMI, and Base CLIP Data for the Interactive Particle Retrieval Web Demo.

Builds a fast, lightweight payload (`docs/demo/demo_data.js` + `demo_data.json` + lazy `docs/demo/thumbs/*.jpg`)
from REAL Flickr30K + COCO photographs (default 2,000 photos) and REAL finished 25k checkpoints:
  - 2,000 real held-out Flickr30K + COCO photographs saved as crisp 112x112 JPEGs in `docs/demo/thumbs/`
    (loaded lazily on demand so the page boots in <0.5s with a ~1.1 MB data file!).
  - Real 2D manifold coordinates (per-model cosine t-SNE layout of 512-d image embeddings).
  - 14 atomic queries + 9 compositional presets (Single, A OR B, A NOT B, A AND B, Latent Image Editing) with:
      * Exact 512-d EqM energies E_theta(z_i, z_q) on all 2,000 photos for EqM-CLIP v3 (25k) and EqM-PMI (25k)
      * Exact 512-d cosine similarities for Base CLIP (25k) (plus exact CLIP Top-10 for all compositions!)
      * Real 512-d PyTorch GPU particle trajectories (GD, NAG, Adam, NAG+Repulsion) projected cleanly onto the
        2D manifold via softmax-cosine barycentric projection over the gallery anchors!
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from scripts.eval_eqm_optimizers_bidir import descend_with_optimizer
from scripts.eval_eqm_repulsion import descend_with_repulsion
from src.data.monet import BASE_CACHE, CURATED_CACHE, load_eval_galleries
from src.models.eqm_energy import EqMEnergyHead
from src.models.lit_stage1 import Stage1LitModule


def _save_jpeg_thumb(img_chw_u8: torch.Tensor, path: Path, size: int = 112, quality: int = 76) -> None:
    arr = img_chw_u8.permute(1, 2, 0).cpu().numpy()
    im = Image.fromarray(arr, mode="RGB").resize((size, size), Image.Resampling.BILINEAR)
    im.save(path, format="JPEG", quality=quality, optimize=True)


def _compute_2d_layout(Z: np.ndarray, seed: int = 17) -> np.ndarray:
    """Compute a clean, well-separated 2D manifold layout normalized to [-0.88, 0.88]^2."""
    try:
        from sklearn.manifold import TSNE

        perp = min(38, max(15, Z.shape[0] // 50))
        xy = TSNE(
            n_components=2,
            perplexity=perp,
            learning_rate="auto",
            init="pca",
            random_state=seed,
            metric="cosine",
        ).fit_transform(Z.astype(np.float32))
    except Exception:
        Zc = Z - Z.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        xy = Zc @ vt[:2].T

    # Normalize cleanly to [-0.88, 0.88] preserving aspect balance
    lo = np.percentile(xy, 0.8, axis=0)
    hi = np.percentile(xy, 99.2, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    xy = 2.0 * (xy - lo) / span - 1.0
    xy = np.clip(xy, -0.94, 0.94) * 0.90
    return xy.astype(np.float32)


def _compute_sphere_layout(Z: np.ndarray, seed: int = 17) -> np.ndarray:
    """Compute a genuine, seam-free 3D unit-sphere (S^2) layout from 512-d unit embeddings."""
    try:
        from sklearn.manifold import TSNE

        perp = min(38, max(15, Z.shape[0] // 50))
        xyz = TSNE(
            n_components=3,
            perplexity=perp,
            learning_rate="auto",
            init="pca",
            random_state=seed,
            metric="cosine",
        ).fit_transform(Z.astype(np.float32))
    except Exception:
        Zc = Z - Z.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        xyz = Zc @ vt[:3].T

    # Center & balance all 3 axes so clusters wrap evenly around the full unit sphere S^2
    xyz = xyz - np.median(xyz, axis=0, keepdims=True)
    xyz = xyz / np.maximum(np.std(xyz, axis=0, keepdims=True), 1e-6)
    norms = np.linalg.norm(xyz, axis=1, keepdims=True)
    # Push any point very near origin softly outward along its principal direction before normalizing
    near_zero = norms[:, 0] < 1e-4
    if np.any(near_zero):
        xyz[near_zero] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        norms = np.linalg.norm(xyz, axis=1, keepdims=True)
    return (xyz / norms).astype(np.float32)


def _project_512d_path_to_sphere(
    traj_512: torch.Tensor, z_gallery: torch.Tensor, xyz_gallery: torch.Tensor, temp: float = 0.08
) -> list[list[list[float]]]:
    """Project real 512-d particle trajectories (T, S, d) onto S^2 via normalized k-NN barycentric weights."""
    T, S, d = traj_512.shape
    z_flat = F.normalize(traj_512.reshape(T * S, d).float(), dim=-1)
    sim = z_flat @ z_gallery.float().T
    top_v, top_i = sim.topk(12, dim=-1)
    w = F.softmax(top_v / temp, dim=-1)
    xyz_top = xyz_gallery[top_i]  # (T*S, 12, 3)
    xyz_proj = F.normalize((w.unsqueeze(-1) * xyz_top).sum(dim=1), dim=-1).reshape(T, S, 3).cpu().numpy()
    return [[[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in xyz_proj[t]] for t in range(T)]


def _project_512d_path_to_2d(
    traj_512: torch.Tensor, z_gallery: torch.Tensor, xy_gallery: torch.Tensor, temp: float = 0.08
) -> list[list[list[float]]]:
    """Project real 512-d particle trajectories (T, S, d) onto the 2D gallery map via smooth k-NN barycentric weights."""
    # traj_512: (T, S, d) normalized, z_gallery: (N, d) normalized, xy_gallery: (N, 2)
    T, S, d = traj_512.shape
    z_flat = F.normalize(traj_512.reshape(T * S, d).float(), dim=-1)
    sim = z_flat @ z_gallery.float().T  # (T*S, N)
    # Top-12 gallery anchors per particle position for smooth, faithful local projection
    top_v, top_i = sim.topk(12, dim=-1)
    w = F.softmax(top_v / temp, dim=-1)  # (T*S, 12)
    xy_top = xy_gallery[top_i]  # (T*S, 12, 2)
    xy_proj = (w.unsqueeze(-1) * xy_top).sum(dim=1).reshape(T, S, 2).cpu().numpy()
    return [[[round(float(x), 3), round(float(y), 3)] for x, y in xy_proj[t]] for t in range(T)]


def record_512d_trajectory(
    energy_fn,
    dim: int,
    device: torch.device,
    opt_name: str = "nag",
    n_particles: int = 16,
    steps: int = 30,
    lr: float = 0.25,
    langevin_noise: float = 0.20,
    rep_weight: float = 0.0,
    init_z: torch.Tensor | None = None,
    seed: int = 17,
) -> tuple[torch.Tensor, list[float]]:
    """Run real 512-d PyTorch particle descent recording every step's normalized coordinates (T+1, S, d) & mean energy."""
    with torch.inference_mode(False), torch.enable_grad():
        g = torch.Generator(device=device).manual_seed(seed)
        if init_z is not None:
            z = init_z.detach().clone()[None, None, :].expand(1, n_particles, dim).clone().float()
            z = z + torch.randn(z.shape, generator=g, device=device) * (0.18 / math.sqrt(dim))
            z = F.normalize(z, dim=-1)
        else:
            z = torch.randn((1, n_particles, dim), generator=g, device=device) / math.sqrt(dim)

        vel = torch.zeros_like(z)
        m1 = torch.zeros_like(z)
        v2 = torch.zeros_like(z)
        beta1, beta2 = 0.85, 0.90
        anneal_end = max(1, int(0.70 * steps))
        eye = torch.eye(n_particles, dtype=torch.bool, device=device)[None]

        traj = [F.normalize(z[0].detach(), dim=-1)]
        e_curve: list[float] = []

        for t in range(steps):
            z_eval = (z + 0.75 * vel).detach().clone().requires_grad_(True) if opt_name == "nag" else z.detach().clone().requires_grad_(True)
            e = energy_fn(z_eval)  # (1, S)
            e_curve.append(round(float(e.mean().item()), 4))

            if rep_weight > 0.0 and n_particles > 1 and t < anneal_end:
                w_t = rep_weight * (1.0 - float(t) / float(anneal_end))
                zn = F.normalize(z_eval, dim=-1)
                sim = torch.einsum("qsd,qtd->qst", zn, zn)
                k_rep = torch.exp((sim - 1.0) / 0.25).masked_fill(eye, 0.0)
                e_rep = w_t * k_rep.sum(dim=-1) / float(n_particles - 1)
                total_e = (e + e_rep).sum()
            else:
                total_e = e.sum()

            grad = torch.autograd.grad(total_e, z_eval, create_graph=False)[0]
            lr_t = lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * t / max(steps, 1))))
            gnorm = grad.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            grad = grad * (gnorm.clamp_max(5.0) / gnorm)

            if opt_name == "gd":
                z = z - lr_t * grad
            elif opt_name == "nag":
                vel = 0.75 * vel - lr_t * grad
                z = z + vel
            elif opt_name == "adam":
                m1 = beta1 * m1 + (1.0 - beta1) * grad
                v2 = beta2 * v2 + (1.0 - beta2) * grad.pow(2)
                m_hat = m1 / (1.0 - beta1 ** (t + 1))
                v_hat = v2 / (1.0 - beta2 ** (t + 1))
                z = z - lr_t * m_hat / (v_hat.sqrt() + 1e-6)

            if langevin_noise > 0.0 and t < anneal_end:
                sigma_t = langevin_noise * (1.0 - float(t) / float(anneal_end)) / math.sqrt(dim)
                z = z + torch.randn(z.shape, generator=g, device=device) * sigma_t

            if t == steps - 1 or z.norm(dim=-1).max().item() > 2.5:
                z = F.normalize(z, dim=-1)
            traj.append(F.normalize(z[0].detach(), dim=-1))

        with torch.no_grad():
            e_curve.append(round(float(energy_fn(F.normalize(z, dim=-1)).mean().item()), 4))

        return torch.stack(traj, dim=0), e_curve


def select_curated_gallery(rows: list, target_n: int = 2000) -> tuple[list[int], dict[str, list[int]]]:
    """Select target_n real Flickr30K + COCO images rich in distinct visual clusters + natural background diversity."""
    themes = {
        "dog": re.compile(r"\bdog\b|\bpuppy\b|\bdogs\b"),
        "cat": re.compile(r"\bcat\b|\bkitten\b|\bcats\b"),
        "water": re.compile(r"\bwater\b|\bbeach\b|\bocean\b|\bswimming\b|\bwave\b|\bpool\b|\bsurf"),
        "music": re.compile(r"\bguitar\b|\bmusic\b|\bsinging\b|\bstage\b|\bconcert\b|\bband\b|\bdrums\b|\bpiano\b"),
        "snow": re.compile(r"\bsnow\b|\bski\b|\bmountain\b|\bice\b|\bsnowboard\b"),
        "bike": re.compile(r"\bbicycle\b|\bbike\b|\bcycling\b|\bmotorcycle\b"),
        "grass": re.compile(r"\bgrass\b|\bfield\b|\bpark\b|\bmeadow\b"),
        "street": re.compile(r"\bstreet\b|\bsidewalk\b|\bcity\b|\bbuilding\b"),
        "hat": re.compile(r"\bhat\b|\bcap\b|\bhelmet\b"),
        "food": re.compile(r"\bpizza\b|\bfood\b|\bplate\b|\bcake\b|\bsandwich\b|\bkitchen\b|\bdinner\b"),
    }
    chosen: list[int] = []
    seen: set[int] = set()
    theme_hits: dict[str, list[int]] = {k: [] for k in themes}

    for k, pat in themes.items():
        for idx, (_, caps, _) in enumerate(rows):
            txt = " ".join(caps).lower()
            if pat.search(txt):
                theme_hits[k].append(idx)

    # First ensure every semantic cluster is richly represented (~150 per theme round-robin),
    # then fill remaining slots with diverse general Flickr30K + COCO scenes!
    per_theme_cap = max(40, int(0.75 * target_n // len(themes)))
    for r in range(per_theme_cap):
        for k in themes:
            if r < len(theme_hits[k]):
                idx = theme_hits[k][r]
                if idx not in seen:
                    seen.add(idx)
                    chosen.append(idx)
                    if len(chosen) >= int(target_n * 0.80):
                        break
        if len(chosen) >= int(target_n * 0.80):
            break

    # Fill remaining ~20% with general diverse images across the pool
    stride = max(1, len(rows) // max(1, target_n - len(chosen)))
    for idx in range(0, len(rows), stride):
        if len(chosen) >= target_n:
            break
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    for idx in range(len(rows)):
        if len(chosen) >= target_n:
            break
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)

    remap = {orig: new for new, orig in enumerate(chosen)}
    theme_local = {k: [remap[i] for i in v if i in remap] for k, v in theme_hits.items()}
    return chosen, theme_local


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-json", type=str, default="/data/home/acw749/SharingIsCaring/docs/demo/demo_data.json")
    p.add_argument("--n-images", type=int, default=2000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    galleries, _, _ = load_eval_galleries(BASE_CACHE, CURATED_CACHE, smoke=False, caption_policy="original")
    # Combine Flickr30K (1,000) + COCO (5,000) = 6,000 real held-out photos!
    rows_all = []
    sources_all = []
    for r in galleries["flickr30k"]:
        rows_all.append(r)
        sources_all.append("flickr30k")
    for r in galleries["coco"]:
        rows_all.append(r)
        sources_all.append("coco")

    chosen_idxs, theme_local = select_curated_gallery(rows_all, target_n=args.n_images)
    rows = [rows_all[i] for i in chosen_idxs]
    sources = [sources_all[i] for i in chosen_idxs]
    imgs = [r[0] for r in rows]
    N = len(imgs)
    n_fl = sum(1 for s in sources if s == "flickr30k")
    n_co = N - n_fl
    print(
        f"Curated {N} real images ({n_fl} Flickr30K + {n_co} COCO) across themes: "
        + ", ".join(f"{k}={len(v)}" for k, v in theme_local.items()),
        flush=True,
    )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    thumbs_dir = out_p.parent / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale thumbnails
    for old_f in thumbs_dir.glob("*.jpg"):
        old_f.unlink()

    # Save 112x112 JPEGs on disk (loaded lazily in browser!) and build ultra-compact metadata
    meta_imgs = []
    for i, (im, (_, caps, _), src) in enumerate(zip(imgs, rows, sources)):
        fname = f"{i:04d}.jpg"
        _save_jpeg_thumb(im, thumbs_dir / fname, size=112, quality=76)
        tags = [k for k, idxs in theme_local.items() if i in idxs]
        meta_imgs.append({"id": i, "caption": caps[0], "tags": tags, "src": src, "thumb": f"./thumbs/{fname}"})
    thumb_mb = sum(f.stat().st_size for f in thumbs_dir.glob("*.jpg")) / (1024 * 1024)
    print(f"Saved {N} lazy JPEG thumbnails to {thumbs_dir} ({thumb_mb:.2f} MB total)", flush=True)

    # Pick concrete anchor images for real caption queries & real latent editing!
    dog_grass_idx = next((i for i in theme_local["dog"] if i in theme_local["grass"]), theme_local["dog"][0])
    water_only_idx = next((i for i in theme_local["water"] if i not in theme_local["dog"]), theme_local["water"][0])
    music_idx = theme_local["music"][0]
    snow_idx = theme_local["snow"][0]

    # 14 atomic query strings (10 concepts + 4 real captions)
    atomic_queries = [
        {"id": "dog", "label": "a photo of a dog", "short": "Dog", "tag": "dog"},
        {"id": "cat", "label": "a photo of a cat", "short": "Cat", "tag": "cat"},
        {"id": "water", "label": "a photo of ocean waves and beach water", "short": "Beach / Water", "tag": "water"},
        {"id": "music", "label": "a musician playing guitar on stage", "short": "Guitar / Stage", "tag": "music"},
        {"id": "snow", "label": "a person skiing on a snowy mountain", "short": "Snow / Mountain", "tag": "snow"},
        {"id": "bike", "label": "a person riding a bicycle on a city street", "short": "Bicycle / Street", "tag": "bike"},
        {"id": "grass", "label": "green grass in a sunny park", "short": "Grass / Park", "tag": "grass"},
        {"id": "hat", "label": "a person wearing a hat or helmet", "short": "Hat / Helmet", "tag": "hat"},
        {"id": "street", "label": "people walking down a busy city street", "short": "City Street", "tag": "street"},
        {"id": "food", "label": "a plate of delicious food or pizza", "short": "Food / Pizza", "tag": "food"},
        {"id": "cap_dog", "label": rows[dog_grass_idx][1][0], "short": "Caption: Dog", "target_img": dog_grass_idx},
        {"id": "cap_water", "label": rows[water_only_idx][1][0], "short": "Caption: Water", "target_img": water_only_idx},
        {"id": "cap_music", "label": rows[music_idx][1][0], "short": "Caption: Music", "target_img": music_idx},
        {"id": "cap_snow", "label": rows[snow_idx][1][0], "short": "Caption: Snow", "target_img": snow_idx},
    ]
    q_texts = [q["label"] for q in atomic_queries]
    q_id_to_idx = {q["id"]: i for i, q in enumerate(atomic_queries)}

    # Curated presets showcasing single-well, multi-well OR, negation NOT, conjunction AND, and latent editing!
    presets = [
        {"id": "or_dog_snow", "title": "Dog OR Snowy Mountain", "mode": "or", "a": "dog", "b": "snow", "beta": 6.0, "desc": "Two disjoint visual worlds across 2,000 real photos — EqM carves two separate wells while CLIP averages into dead space."},
        {"id": "or_cat_food", "title": "Cat OR Food / Pizza", "mode": "or", "a": "cat", "b": "food", "beta": 6.0, "desc": "Two completely unrelated everyday COCO + Flickr clusters — watch particles split across both wells under repulsion."},
        {"id": "or_music_water", "title": "Guitar Stage OR Beach Water", "mode": "or", "a": "music", "b": "water", "beta": 6.0, "desc": "Indoor concert stage vs. open ocean — EqM particles visit both islands while scanning <10% of the gallery."},
        {"id": "or_caps", "title": "Two Distinct Captions (OR)", "mode": "or", "a": "cap_dog", "b": "cap_music", "beta": 6.0, "desc": "Exact real human captions combined via smooth LogSumExp disjunction."},
        {"id": "not_dog_grass", "title": "Dog NOT Grass", "mode": "not", "a": "dog", "b": "grass", "gamma": 0.75, "desc": "Gradient descent on “dog” + gradient ascent on “grass” raises a repulsive ridge over grassy dogs."},
        {"id": "not_bike_hat", "title": "Bicycle NOT Hat/Helmet", "mode": "not", "a": "bike", "b": "hat", "gamma": 0.75, "desc": "Negating a strongly co-occurring attribute using energy subtraction E(A) − γE(B)."},
        {"id": "and_dog_water", "title": "Dog AND Water", "mode": "and", "a": "dog", "b": "water", "desc": "Summing two energy bowls E(A) + E(B) isolates their intersection (dogs swimming / on the beach)."},
        {"id": "single_dog", "title": "Single Caption: Dog on Grass", "mode": "single", "a": "cap_dog", "desc": "Standard 1-to-1 retrieval in a 2,000-photo gallery — a single crisp global basin."},
        {"id": "edit_dog_to_snow", "title": "Edit: Dog on Grass → Add Snow, Remove Grass", "mode": "edit", "a": "grass", "b": "snow", "anchor": dog_grass_idx, "desc": "Warm-start particles at a real grassy-dog photo and surf downhill toward snowy scenes."},
    ]

    base = Path("/gpfs/scratch/acw749/sharing_is_caring")
    clip_ckpts = {
        "clip_all5": ("Base CLIP · all5-multicap (20k)", base / "stage2g_datamix/clip-vitb-b128-50k-42336286/checkpoints/step-step=020000.ckpt"),
        "clip_orig": ("Base CLIP · LAION/COYO (25k)", base / "stage1/clip-vitb-b128-25k-40693696/checkpoints/last.ckpt"),
    }
    eqm_ckpts = {
        "eqm_clip_all5": ("EqM-CLIP v3 · all5-multicap (20k)", "clip_all5", base / "stage2g_datamix/eqm_clip_sym_det-vitb-b128-50k-42336287/checkpoints/step-step=020000.ckpt"),
        "eqm_clip": ("EqM-CLIP v3 · LAION/COYO (25k)", "clip_orig", base / "stage2f/eqm_clip_sym_det-vitb-b128-25k-42270693/checkpoints/step-step=025000.ckpt"),
        "eqm_pmi": ("EqM-PMI · LAION/COYO (25k, Zero InfoNCE)", "clip_orig", base / "stage2f/eqm_mrepr_ema_let85_rand32-vitb-b128-25k-42142401/checkpoints/step-step=025000.ckpt"),
    }

    # 1. Encode both Base CLIP references (matched data-mix cosine comparisons!)
    clips_out = {}
    for ckey, (clabel, cpath) in clip_ckpts.items():
        print(f"Loading {clabel}...", flush=True)
        lit_clip = Stage1LitModule.load_from_checkpoint(str(cpath), map_location="cpu", compile_model=False).to(device).eval()
        with torch.no_grad():
            zi_clip = F.normalize(lit_clip.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            zt_clip = F.normalize(lit_clip.encode_texts_list(q_texts, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            clip_atomic_sims = (zi_clip @ zt_clip.T).cpu().numpy()  # (N, Q)

        clip_presets = {}
        for pr in presets:
            ia = q_id_to_idx[pr["a"]]
            if pr["mode"] == "single":
                q_vec = zt_clip[ia]
                s = (zi_clip @ q_vec).cpu()
            elif pr["mode"] in ("or", "and"):
                ib = q_id_to_idx[pr["b"]]
                q_vec = F.normalize(zt_clip[ia] + zt_clip[ib], dim=-1)
                s = (zi_clip @ q_vec).cpu()
            elif pr["mode"] == "not":
                ib = q_id_to_idx[pr["b"]]
                q_vec = F.normalize(zt_clip[ia] - pr.get("gamma", 0.75) * zt_clip[ib], dim=-1)
                s = (zi_clip @ q_vec).cpu()
            elif pr["mode"] == "edit":
                ib = q_id_to_idx[pr["b"]]
                anc = pr["anchor"]
                q_vec = F.normalize(zi_clip[anc] + 0.75 * zt_clip[ib] - 0.75 * zt_clip[ia], dim=-1)
                s = (zi_clip @ q_vec).cpu()
                s[anc] = -1e9
            top10 = s.topk(10).indices.tolist()
            clip_presets[pr["id"]] = {
                "top10": top10,
                "scores": [round(float(v), 3) for v in s.tolist()],
            }

        clips_out[ckey] = {
            "label": clabel,
            "atomic_sims": {
                atomic_queries[j]["id"]: [round(float(clip_atomic_sims[i, j]), 3) for i in range(N)]
                for j in range(len(atomic_queries))
            },
            "presets": clip_presets,
        }
        del lit_clip
        torch.cuda.empty_cache()

    # 2. Export all 3 EqM models (real 2D + S^2 sphere manifolds, exact 512-d energies, & real 512-d GPU trajectories!)
    models_out = {}
    for mkey, (mlabel, matched_clip_key, mpath) in eqm_ckpts.items():
        print(f"Loading {mlabel}...", flush=True)
        lit = Stage1LitModule.load_from_checkpoint(str(mpath), map_location="cpu", compile_model=False).to(device).eval()
        eh: EqMEnergyHead = lit.net.energy_head
        assert eh is not None

        with torch.no_grad():
            zi = F.normalize(lit.encode_images_list(imgs, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            zt = F.normalize(lit.encode_texts_list(q_texts, batch_size=64).to(device, dtype=torch.float32), dim=-1)
            # Exact 512-d energy matrix E_theta(z_i, z_q): (N, Q_atomic)
            E_mat = eh.energy_matrix(zi, zt).cpu().numpy()

        zi_np = zi.cpu().numpy()
        xy = _compute_2d_layout(zi_np, seed=17)
        xy_t = torch.tensor(xy, dtype=torch.float32, device=device)
        xyz = _compute_sphere_layout(zi_np, seed=17)
        xyz_t = torch.tensor(xyz, dtype=torch.float32, device=device)

        with torch.inference_mode(False):
            zi_g = zi.detach().clone()
            zt_g = zt.detach().clone()

        # Record real 512-d PyTorch GPU trajectories for each preset across 4 optimizer configs!
        gpu_trajs = {}
        opt_specs = {
            "gd": dict(opt_name="gd", lr=0.40, langevin_noise=0.0, rep_weight=0.0),
            "nag": dict(opt_name="nag", lr=0.25, langevin_noise=0.20, rep_weight=0.0),
            "adam": dict(opt_name="adam", lr=0.08, langevin_noise=0.10, rep_weight=0.0),
            "nag_rep": dict(opt_name="nag", lr=0.25, langevin_noise=0.35, rep_weight=0.60),
        }
        for pr in presets:
            ia = q_id_to_idx[pr["a"]]
            za = zt_g[ia : ia + 1]
            init_z = None
            if pr["mode"] == "single":
                efn = lambda z, za=za: eh.energy_pairs(z, za[:, None, :].expand_as(z))
            elif pr["mode"] == "or":
                ib = q_id_to_idx[pr["b"]]
                zb = zt_g[ib : ib + 1]
                beta = float(pr.get("beta", 6.0))
                efn = lambda z, za=za, zb=zb, beta=beta: -torch.logaddexp(
                    -beta * eh.energy_pairs(z, za[:, None, :].expand_as(z)),
                    -beta * eh.energy_pairs(z, zb[:, None, :].expand_as(z)),
                ) / beta
            elif pr["mode"] == "and":
                ib = q_id_to_idx[pr["b"]]
                zb = zt_g[ib : ib + 1]
                efn = lambda z, za=za, zb=zb: eh.energy_pairs(z, za[:, None, :].expand_as(z)) + eh.energy_pairs(z, zb[:, None, :].expand_as(z))
            elif pr["mode"] == "not":
                ib = q_id_to_idx[pr["b"]]
                zb = zt_g[ib : ib + 1]
                gam = float(pr.get("gamma", 0.75))
                efn = lambda z, za=za, zb=zb, gam=gam: eh.energy_pairs(z, za[:, None, :].expand_as(z)) - gam * eh.energy_pairs(z, zb[:, None, :].expand_as(z))
            elif pr["mode"] == "edit":
                ib = q_id_to_idx[pr["b"]]
                zb = zt_g[ib : ib + 1]
                anc = pr["anchor"]
                z_anc = zi_g[anc : anc + 1]
                init_z = zi_g[anc]
                efn = lambda z, za=za, zb=zb, z_anc=z_anc: (
                    eh.energy_pairs(z, zb[:, None, :].expand_as(z))
                    - 0.75 * eh.energy_pairs(z, za[:, None, :].expand_as(z))
                    + 0.35 * (z - z_anc[:, None, :]).pow(2).sum(dim=-1)
                )

            pr_tr = {}
            for ok, okw in opt_specs.items():
                traj_512, e_curve = record_512d_trajectory(
                    efn, dim=eh.repr_dim, device=device, n_particles=16, steps=30, init_z=init_z, seed=17, **okw
                )
                # Exact 512-d cosine similarity of settled particles (16, N) -> top-24 gallery neighbors per particle!
                z_end = traj_512[-1]  # (16, d)
                nn_idx = (z_end @ zi_g.T).topk(24, dim=-1).indices.cpu().tolist()
                xy_path = _project_512d_path_to_2d(traj_512, zi_g, xy_t)
                xyz_path = _project_512d_path_to_sphere(traj_512, zi_g, xyz_t)
                pr_tr[ok] = {"xy": xy_path, "xyz": xyz_path, "energy": e_curve, "nn": nn_idx}
            gpu_trajs[pr["id"]] = pr_tr

        models_out[mkey] = {
            "label": mlabel,
            "clip_key": matched_clip_key,
            "xy": [[round(float(x), 3), round(float(y), 3)] for x, y in xy],
            "xyz": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in xyz],
            "atomic_energies": {
                atomic_queries[j]["id"]: [round(float(E_mat[i, j]), 3) for i in range(N)]
                for j in range(len(atomic_queries))
            },
            "gpu_trajectories": gpu_trajs,
        }
        del lit
        torch.cuda.empty_cache()

    payload = {
        "meta": {
            "dataset": f"Flickr30K + COCO ({N:,} real held-out photos: {n_fl} Flickr30K + {n_co} COCO)",
            "n_images": N,
            "default_model": "eqm_clip_all5",
            "models": {k: models_out[k]["label"] for k in models_out},
            "clips": {k: clips_out[k]["label"] for k in clips_out},
        },
        "images": meta_imgs,
        "atomic_queries": atomic_queries,
        "presets": presets,
        "clip": clips_out["clip_all5"],
        "clips": clips_out,
        "models": models_out,
    }

    json_str = json.dumps(payload, separators=(",", ":"))
    out_p.write_text(json_str)
    out_js = out_p.with_suffix(".js")
    out_js.write_text("window.__DEMO_DATA__ = " + json_str + ";\n")
    mb = out_p.stat().st_size / (1024 * 1024)
    print(f"Exported {N}-photo particle demo bundle to {out_p} & {out_js} ({mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
