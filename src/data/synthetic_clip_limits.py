"""Synthetic CLIP-Limitations Benchmark: Multi-Mode, Compositional, Editing & Feature Suppression.

Designed from first principles to expose the structural ceilings of single-vector cosine retrieval
(DeepMind LIMIT sign-rank wall, one-to-many centroid collapse, negation/disjunction failure,
bag-of-words binding failure, and contrastive feature suppression) alongside standard 1-to-1 retrieval.

World structure (N=8 patches, patch_dim=32, 2x4 grid):
  - Entity 1 (Left 4 patches):  (obj_1 in 0..7, attr_1 in 0..7)
  - Entity 2 (Right 4 patches): (obj_2 in 0..7, attr_2 in 0..7), obj_2 != obj_1, attr_2 != attr_1
  - Global Style:               style in 0..5 (affects all 8 patches)
  - Uncaptioned Hidden Factor:  hidden in 0..7 (visible across all 8 patches, NEVER mentioned in captions!)
  - Multi-Mode Super-Hierarchy:
      super_obj  = obj // 2  (4 super-objects, each grouping 2 orthogonal visual object prototypes)
      super_attr = attr // 2 (4 super-attributes, each grouping 2 orthogonal visual attribute prototypes)
    -> Broad query "<super_attr> <super_obj>" genuinely matches 2x2 = 4 DISJOINT visual prototype modes!
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# Vocabulary layout (small, clean, deterministic; 0=PAD, 1=BOS, 2=MASK, 3=EOS)
PAD_ID = 0
BOS_ID = 1
MASK_ID = 2
EOS_ID = 3
# 4..11:  obj_0..obj_7
# 12..19: attr_0..attr_7
# 20..25: style_0..style_5
# 26..29: super_obj_0..super_obj_3
# 30..33: super_attr_0..super_attr_3
# 34..43: syntactic boilerplate / filler tokens (like web alt-text stopwords!)
OBJ_OFFSET = 4
ATTR_OFFSET = 12
STYLE_OFFSET = 20
SOBJ_OFFSET = 26
SATTR_OFFSET = 30
FILLER_OFFSET = 34
NUM_FILLERS = 10
VOCAB_SIZE = FILLER_OFFSET + NUM_FILLERS  # 44
MAX_TEXT_LEN = 12


@dataclass
class WorldSpec:
    num_patches: int = 8
    patch_dim: int = 32
    n_obj: int = 8
    n_attr: int = 8
    n_style: int = 6
    n_hidden: int = 8
    noise_std: float = 0.12
    seed: int = 42


class SyntheticMultimodalWorld:
    """Deterministic generative world for stress-testing single-vector vs multi-well energy retrieval."""

    def __init__(self, spec: WorldSpec | None = None):
        self.spec = spec or WorldSpec()
        s = self.spec
        g = torch.Generator().manual_seed(s.seed)

        # Orthogonal/well-separated continuous visual prototypes so disjoint modes truly live far apart!
        def _ortho_bank(n: int, dim: int) -> torch.Tensor:
            q, _ = torch.linalg.qr(torch.randn(dim, max(n, dim), generator=g))
            return q[:, :n].T.contiguous() * (dim ** 0.5 / 2.0)

        self.obj_proto = _ortho_bank(s.n_obj, s.patch_dim)       # (8, P)
        self.attr_proto = _ortho_bank(s.n_attr, s.patch_dim)     # (8, P)
        self.style_proto = _ortho_bank(s.n_style, s.patch_dim)   # (6, P)
        self.hidden_proto = _ortho_bank(s.n_hidden, s.patch_dim) # (8, P)
        # Spatial positional modulation across the 8 patches + mild nonlinear mixing
        self.patch_pos = torch.randn(s.num_patches, s.patch_dim, generator=g) * 0.25
        self.bind_w = torch.randn(s.patch_dim, s.patch_dim, generator=g) / (s.patch_dim ** 0.5)

    def render_patches(
        self,
        obj1: torch.Tensor,
        attr1: torch.Tensor,
        obj2: torch.Tensor,
        attr2: torch.Tensor,
        style: torch.Tensor,
        hidden: torch.Tensor,
        gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Render (B, 8, P) visual patch sequences with explicit entity binding + uncaptioned factor."""
        B = obj1.size(0)
        s = self.spec
        o1, a1 = self.obj_proto[obj1], self.attr_proto[attr1]
        o2, a2 = self.obj_proto[obj2], self.attr_proto[attr2]
        st = self.style_proto[style]
        hd = self.hidden_proto[hidden]

        # Explicit multiplicative binding (o * a) makes ("red dog + blue car") distinguishable from ("blue dog + red car")!
        bind1 = torch.tanh((o1 * a1) @ self.bind_w)
        bind2 = torch.tanh((o2 * a2) @ self.bind_w)

        left = 0.85 * o1 + 0.85 * a1 + 0.70 * bind1 + 0.55 * st + 0.65 * hd   # (B, P)
        right = 0.85 * o2 + 0.85 * a2 + 0.70 * bind2 + 0.55 * st + 0.65 * hd  # (B, P)

        patches = torch.empty((B, s.num_patches, s.patch_dim), dtype=torch.float32)
        patches[:, :4, :] = left[:, None, :]
        patches[:, 4:, :] = right[:, None, :]
        patches = patches + self.patch_pos[None, :, :]
        if s.noise_std > 0:
            noise = torch.randn(patches.shape, generator=gen) * s.noise_std
            patches = patches + noise
        return patches

    @staticmethod
    def _pad_seqs(seqs: list[list[int]], max_len: int = MAX_TEXT_LEN) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(seqs)
        tids = torch.full((B, max_len), PAD_ID, dtype=torch.long)
        tmask = torch.zeros((B, max_len), dtype=torch.bool)
        for i, seq in enumerate(seqs):
            L = min(len(seq), max_len)
            tids[i, :L] = torch.tensor(seq[:L], dtype=torch.long)
            tmask[i, :L] = True
        return tids, tmask

    def format_specific_caption(
        self, o1: int, a1: int, o2: int, a2: int, st: int, gen: torch.Generator | None = None
    ) -> list[int]:
        f1 = FILLER_OFFSET + int(torch.randint(0, NUM_FILLERS, (1,), generator=gen).item())
        f2 = FILLER_OFFSET + int(torch.randint(0, NUM_FILLERS, (1,), generator=gen).item())
        return [
            BOS_ID,
            f1,
            STYLE_OFFSET + st,
            ATTR_OFFSET + a1,
            OBJ_OFFSET + o1,
            f2,
            ATTR_OFFSET + a2,
            OBJ_OFFSET + o2,
            EOS_ID,
        ]

    def format_single_entity_caption(self, o: int, a: int, gen: torch.Generator | None = None) -> list[int]:
        f1 = FILLER_OFFSET + int(torch.randint(0, NUM_FILLERS, (1,), generator=gen).item())
        return [BOS_ID, f1, ATTR_OFFSET + a, OBJ_OFFSET + o, EOS_ID]

    def format_broad_caption(self, so: int, sa: int, gen: torch.Generator | None = None) -> list[int]:
        f1 = FILLER_OFFSET + int(torch.randint(0, NUM_FILLERS, (1,), generator=gen).item())
        return [BOS_ID, f1, SATTR_OFFSET + sa, SOBJ_OFFSET + so, EOS_ID]

    def format_single_concept_query(self, kind: str, idx: int) -> list[int]:
        """Deterministic query for single attribute/object/super-concept (used for zero-shot AND/NOT/OR/Edit)."""
        if kind == "obj":
            return [BOS_ID, FILLER_OFFSET, OBJ_OFFSET + idx, EOS_ID]
        if kind == "attr":
            return [BOS_ID, FILLER_OFFSET, ATTR_OFFSET + idx, EOS_ID]
        if kind == "style":
            return [BOS_ID, FILLER_OFFSET, STYLE_OFFSET + idx, EOS_ID]
        if kind == "sobj":
            return [BOS_ID, FILLER_OFFSET, SOBJ_OFFSET + idx, EOS_ID]
        if kind == "sattr":
            return [BOS_ID, FILLER_OFFSET, SATTR_OFFSET + idx, EOS_ID]
        raise ValueError(f"Unknown concept kind: {kind}")

    def sample_items(self, n: int, seed: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        s = self.spec
        obj1 = torch.randint(0, s.n_obj, (n,), generator=g)
        attr1 = torch.randint(0, s.n_attr, (n,), generator=g)
        # Ensure entity 2 has distinct obj & attr from entity 1 for unambiguous swap-binding
        obj2 = (obj1 + torch.randint(1, s.n_obj, (n,), generator=g)) % s.n_obj
        attr2 = (attr1 + torch.randint(1, s.n_attr, (n,), generator=g)) % s.n_attr
        style = torch.randint(0, s.n_style, (n,), generator=g)
        hidden = torch.randint(0, s.n_hidden, (n,), generator=g)
        patches = self.render_patches(obj1, attr1, obj2, attr2, style, hidden, gen=g)
        return {
            "patches": patches,
            "obj1": obj1,
            "attr1": attr1,
            "obj2": obj2,
            "attr2": attr2,
            "style": style,
            "hidden": hidden,
        }

    def sample_training_batch(self, batch_size: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
        """Sample a realistic multi-granularity batch (50% specific, 20% single-entity, 15% single-concept, 15% broad multi-mode)."""
        s = self.spec
        obj1 = torch.randint(0, s.n_obj, (batch_size,), generator=gen)
        attr1 = torch.randint(0, s.n_attr, (batch_size,), generator=gen)
        obj2 = (obj1 + torch.randint(1, s.n_obj, (batch_size,), generator=gen)) % s.n_obj
        attr2 = (attr1 + torch.randint(1, s.n_attr, (batch_size,), generator=gen)) % s.n_attr
        style = torch.randint(0, s.n_style, (batch_size,), generator=gen)
        hidden = torch.randint(0, s.n_hidden, (batch_size,), generator=gen)
        patches = self.render_patches(obj1, attr1, obj2, attr2, style, hidden, gen=gen)

        u = torch.rand(batch_size, generator=gen)
        seqs: list[list[int]] = []
        for i in range(batch_size):
            o1, a1, o2, a2, st = int(obj1[i]), int(attr1[i]), int(obj2[i]), int(attr2[i]), int(style[i])
            p = float(u[i].item())
            if p < 0.45:
                seqs.append(self.format_specific_caption(o1, a1, o2, a2, st, gen=gen))
            elif p < 0.65:
                # Single entity (either left or right) -> matches many styles & second entities
                if torch.rand(1, generator=gen).item() < 0.5:
                    seqs.append(self.format_single_entity_caption(o1, a1, gen=gen))
                else:
                    seqs.append(self.format_single_entity_caption(o2, a2, gen=gen))
            elif p < 0.80:
                # Broad multi-mode super-category query -> matches 2x2 = 4 DISJOINT visual prototype modes!
                if torch.rand(1, generator=gen).item() < 0.5:
                    seqs.append(self.format_broad_caption(o1 // 2, a1 // 2, gen=gen))
                else:
                    seqs.append(self.format_broad_caption(o2 // 2, a2 // 2, gen=gen))
            else:
                # Single atomic concept (enables zero-shot AND / NOT / OR / Edit algebra without ever training on logic ops!)
                r = float(torch.rand(1, generator=gen).item())
                if r < 0.35:
                    seqs.append(self.format_single_concept_query("obj", o1 if r < 0.175 else o2))
                elif r < 0.70:
                    seqs.append(self.format_single_concept_query("attr", a1 if r < 0.525 else a2))
                else:
                    seqs.append(self.format_single_concept_query("style", st))

        text_ids, text_mask = self._pad_seqs(seqs)
        return {
            "patches": patches,
            "text_ids": text_ids,
            "text_mask": text_mask,
            "obj1": obj1,
            "attr1": attr1,
            "obj2": obj2,
            "attr2": attr2,
            "style": style,
            "hidden": hidden,
        }

    def build_eval_suite(self, n_catalogue: int = 1024, seed: int = 999) -> dict[str, object]:
        """Build deterministic held-out benchmark covering all 6 retrieval & expressivity axes."""
        g = torch.Generator().manual_seed(seed)
        cat = self.sample_items(n_catalogue, seed=seed)
        s = self.spec

        # 1. 1-to-1 Specific Retrieval (first 256 items with unique deterministic specific captions)
        n_spec = min(256, n_catalogue)
        spec_seqs = [
            self.format_specific_caption(
                int(cat["obj1"][i]), int(cat["attr1"][i]), int(cat["obj2"][i]), int(cat["attr2"][i]), int(cat["style"][i]), gen=g
            )
            for i in range(n_spec)
        ]
        spec_ids, spec_mask = self._pad_seqs(spec_seqs)

        # 2. Natural Multi-Mode Retrieval: all 16 broad queries (super_attr in 0..3, super_obj in 0..3)
        # Each broad query has 4 disjoint visual modes: (2*sa + da, 2*so + do) for da, do in {0, 1}
        mm_seqs = []
        mm_valid_mask = []   # (16, N_cat) bool: item contains ANY of the 4 valid (attr, obj) modes
        mm_mode_ids = []     # (16, N_cat) long: which mode in {0,1,2,3} the item belongs to (-1 if invalid)
        for sa in range(s.n_attr // 2):
            for so in range(s.n_obj // 2):
                mm_seqs.append(self.format_broad_caption(so, sa, gen=g))
                m1 = (cat["attr1"] // 2 == sa) & (cat["obj1"] // 2 == so)
                m2 = (cat["attr2"] // 2 == sa) & (cat["obj2"] // 2 == so)
                valid = m1 | m2
                mode_id = torch.full((n_catalogue,), -1, dtype=torch.long)
                # Assign mode id in 0..3 based on (attr % 2) * 2 + (obj % 2)
                mode_id[m2] = (cat["attr2"][m2] % 2) * 2 + (cat["obj2"][m2] % 2)
                mode_id[m1] = (cat["attr1"][m1] % 2) * 2 + (cat["obj1"][m1] % 2)
                mm_valid_mask.append(valid)
                mm_mode_ids.append(mode_id)
        mm_ids, mm_mask = self._pad_seqs(mm_seqs)

        # 3. Zero-Shot Disjunction ("A OR B"): 32 pairs of distinct single-entity modes (oA, aA) OR (oB, aB)
        or_q1, or_q2, or_m1, or_m2 = [], [], [], []
        for _ in range(32):
            oA, aA = int(torch.randint(0, s.n_obj, (1,), generator=g)), int(torch.randint(0, s.n_attr, (1,), generator=g))
            oB = (oA + int(torch.randint(1, s.n_obj, (1,), generator=g))) % s.n_obj
            aB = (aA + int(torch.randint(1, s.n_attr, (1,), generator=g))) % s.n_attr
            mA = ((cat["obj1"] == oA) & (cat["attr1"] == aA)) | ((cat["obj2"] == oA) & (cat["attr2"] == aA))
            mB = ((cat["obj1"] == oB) & (cat["attr1"] == aB)) | ((cat["obj2"] == oB) & (cat["attr2"] == aB))
            if int(mA.sum()) < 2 or int(mB.sum()) < 2:
                continue
            or_q1.append(self.format_single_entity_caption(oA, aA, gen=g))
            or_q2.append(self.format_single_entity_caption(oB, aB, gen=g))
            or_m1.append(mA)
            or_m2.append(mB)
        or_q1_ids, or_q1_mask = self._pad_seqs(or_q1)
        or_q2_ids, or_q2_mask = self._pad_seqs(or_q2)

        # 4. Zero-Shot Conjunction ("A AND B") & Negation ("A NOT B") over atomic concepts (obj & attr)
        and_q1, and_q2, and_valid = [], [], []
        not_q1, not_q2, not_valid, not_viol = [], [], [], []
        for o in range(s.n_obj):
            has_o = (cat["obj1"] == o) | (cat["obj2"] == o)
            for a in range(s.n_attr):
                has_a = (cat["attr1"] == a) | (cat["attr2"] == a)
                both = has_o & has_a
                o_not_a = has_o & (~has_a)
                if int(both.sum()) >= 3 and len(and_q1) < 32:
                    and_q1.append(self.format_single_concept_query("obj", o))
                    and_q2.append(self.format_single_concept_query("attr", a))
                    and_valid.append(both)
                if int(o_not_a.sum()) >= 3 and int(both.sum()) >= 3 and len(not_q1) < 32:
                    not_q1.append(self.format_single_concept_query("obj", o))
                    not_q2.append(self.format_single_concept_query("attr", a))
                    not_valid.append(o_not_a)
                    not_viol.append(has_a)
        and_q1_ids, and_q1_mask = self._pad_seqs(and_q1)
        and_q2_ids, and_q2_mask = self._pad_seqs(and_q2)
        not_q1_ids, not_q1_mask = self._pad_seqs(not_q1)
        not_q2_ids, not_q2_mask = self._pad_seqs(not_q2)

        # 5. SwapAttr Binding: 256 pairs of (img, pos_cap, swapped_cap) where attr1 & attr2 are swapped between obj1 & obj2!
        n_swap = 256
        sw_items = self.sample_items(n_swap, seed=seed + 101)
        sw_pos_seqs = [
            self.format_specific_caption(
                int(sw_items["obj1"][i]), int(sw_items["attr1"][i]), int(sw_items["obj2"][i]), int(sw_items["attr2"][i]), int(sw_items["style"][i]), gen=g
            )
            for i in range(n_swap)
        ]
        sw_neg_seqs = [
            self.format_specific_caption(
                int(sw_items["obj1"][i]), int(sw_items["attr2"][i]), int(sw_items["obj2"][i]), int(sw_items["attr1"][i]), int(sw_items["style"][i]), gen=g
            )
            for i in range(n_swap)
        ]
        sw_pos_ids, sw_pos_mask = self._pad_seqs(sw_pos_seqs)
        sw_neg_ids, sw_neg_mask = self._pad_seqs(sw_neg_seqs)

        # 6. Warm-Start Local Editing: start from item x0 in catalogue, swap style -> style_new while preserving (obj1, obj2)
        edit_src_idx, edit_old_q, edit_new_q, edit_target_mask, edit_preserve_mask = [], [], [], [], []
        for idx in range(min(64, n_catalogue)):
            o1, o2, st_old = int(cat["obj1"][idx]), int(cat["obj2"][idx]), int(cat["style"][idx])
            st_new = (st_old + 1 + (idx % (s.n_style - 1))) % s.n_style
            same_objs = ((cat["obj1"] == o1) | (cat["obj2"] == o1)) & (cat["style"] == st_new)
            preserve_o = (cat["obj1"] == o1) | (cat["obj2"] == o1)
            if int(same_objs.sum()) < 2:
                continue
            edit_src_idx.append(idx)
            edit_old_q.append(self.format_single_concept_query("style", st_old))
            edit_new_q.append(self.format_single_concept_query("style", st_new))
            edit_target_mask.append(same_objs)
            edit_preserve_mask.append(preserve_o)
            if len(edit_src_idx) >= 32:
                break
        edit_old_ids, edit_old_mask = self._pad_seqs(edit_old_q)
        edit_new_ids, edit_new_mask = self._pad_seqs(edit_new_q)

        # 7. Feature Suppression Probe split (train/test items for linear probing uncaptioned hidden_factor)
        probe_train = self.sample_items(1024, seed=seed + 202)
        probe_test = self.sample_items(512, seed=seed + 303)

        return {
            "catalogue": cat,
            "specific": {"ids": spec_ids, "mask": spec_mask, "owner": torch.arange(n_spec, dtype=torch.long)},
            "multimode": {
                "ids": mm_ids,
                "mask": mm_mask,
                "valid": torch.stack(mm_valid_mask, dim=0),
                "mode_ids": torch.stack(mm_mode_ids, dim=0),
            },
            "or_disj": {
                "q1_ids": or_q1_ids,
                "q1_mask": or_q1_mask,
                "q2_ids": or_q2_ids,
                "q2_mask": or_q2_mask,
                "m1": torch.stack(or_m1, dim=0),
                "m2": torch.stack(or_m2, dim=0),
            },
            "and_conj": {
                "q1_ids": and_q1_ids,
                "q1_mask": and_q1_mask,
                "q2_ids": and_q2_ids,
                "q2_mask": and_q2_mask,
                "valid": torch.stack(and_valid, dim=0),
            },
            "not_neg": {
                "q1_ids": not_q1_ids,
                "q1_mask": not_q1_mask,
                "q2_ids": not_q2_ids,
                "q2_mask": not_q2_mask,
                "valid": torch.stack(not_valid, dim=0),
                "violation": torch.stack(not_viol, dim=0),
            },
            "swap_attr": {
                "patches": sw_items["patches"],
                "pos_ids": sw_pos_ids,
                "pos_mask": sw_pos_mask,
                "neg_ids": sw_neg_ids,
                "neg_mask": sw_neg_mask,
            },
            "edit": {
                "src_idx": torch.tensor(edit_src_idx, dtype=torch.long),
                "old_ids": edit_old_ids,
                "old_mask": edit_old_mask,
                "new_ids": edit_new_ids,
                "new_mask": edit_new_mask,
                "target": torch.stack(edit_target_mask, dim=0),
                "preserve": torch.stack(edit_preserve_mask, dim=0),
            },
            "probe_train": probe_train,
            "probe_test": probe_test,
        }
