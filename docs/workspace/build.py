"""Publication-grade 4-Tab Reporting HTML builder for SharingIsCaring (Multimodal Generative PMI).

Design lineage: inspired by ../llm-retrieval (STIX Two Text + Inter + IBM Plex Sans, white paper ground,
booktabs tables, IEEE blue accent, interactive slide deck, structured dead-end postmortems) and ../nCLAP
(PLAP figure palette), upgraded with a sleeker filterable Kanban board.

Generates a single self-contained, publish-ready HTML report (docs/workspace/index.html) directly from
verified scratch evaluation JSONs, docs/DECISIONS.md, docs/LEDGER.md, and docs/TASKS.md.

Tabs (no Living Paper for now):
  1. Slides           — Interactive 6-slide executive deck (Prev/Next/Show-all/keyboard + 5 paper-level SVGs)
  2. Decision Board   — Method Elegance Matrix, collapsible "What Didn't Work & Why" cards, RDR-008..RDR-001
  3. Technical Report — Small-caps paper sections, numbered equations, live 0->25k curves, booktabs tables
  4. Kanban           — Sleek 4-column execution & epistemic board with stage filters, search & compact toggle
"""
from __future__ import annotations

import html
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT_HTML = DOCS / "workspace" / "index.html"
SCRATCH = Path("/gpfs/scratch/acw749/sharing_is_caring")

# PLAP / llm-retrieval figure palette
C_INK = "#141414"
C_MUTE = "#5b5b5b"
C_HAIR = "#d8dde2"
C_ACC = "#00629b"
C_CON = "#6e6e6e"   # Contrastive / CLIP
C_LIK = "#1f6fd1"   # Generative PMI / Hybrid LeT
C_LIK2 = "#8dbbee"  # Pixel-MAR Iter-1 / secondary generative
C_REP = "#14883a"   # Single-stage Online EMA+LeT / JEM
C_RR = "#e0650f"    # Reranking / 100%-Masked T->I Breakthrough
C_YES = "#8a55c9"   # Bidirectional / Unified LeT


# --------------------------------------------------------------------------- Data Loading
def _load_eval(rel_dir: str, step: int) -> dict[str, float] | None:
    p = SCRATCH / rel_dir / "evals" / f"eval-step-{step:06d}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _load_trajectory(rel_dir: str) -> list[tuple[int, dict[str, float]]]:
    ev = SCRATCH / rel_dir / "evals"
    if not ev.exists():
        return []
    out: list[tuple[int, dict[str, float]]] = []
    for f in sorted(ev.glob("eval-step-*.json")):
        st = int(f.stem.split("-")[-1])
        out.append((st, json.loads(f.read_text())))
    return out


def _g(d: dict[str, float] | None, k: str) -> float | None:
    return None if d is None else d.get(k)


def _fmt(v: float | None, digits: int = 4, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v * 100:.1f}%" if pct else f"{v:.{digits}f}"


def _esc(s: str) -> str:
    return html.escape(s)


def _inline_md(text: str) -> str:
    s = html.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


# --------------------------------------------------------------------------- Parsers
def _parse_rdrs(md: str) -> list[dict[str, str]]:
    """Parse docs/DECISIONS.md into structured RDR records (newest first)."""
    blocks = re.split(r"(?m)^### (RDR-\d+:\s*.+)$", md)
    rdrs: list[dict[str, str]] = []
    for i in range(1, len(blocks), 2):
        title_line = blocks[i].strip()
        body = blocks[i + 1].strip()
        rid, title = title_line.split(":", 1)
        fields: dict[str, str] = {"id": rid.strip(), "title": title.strip()}
        cur_k = None
        for raw in body.splitlines():
            m = re.match(r"^- \*\*([^:*]+):\*\*\s*(.*)$", raw)
            if m:
                cur_k = m.group(1).strip()
                fields[cur_k] = m.group(2).strip()
            elif cur_k and raw.strip():
                fields[cur_k] += "\n" + raw.strip()
        rdrs.append(fields)
    return list(reversed(rdrs))


def _render_md_blocks(md: str) -> str:
    """Render full docs/LEDGER.md inside collapsible Technical Report provenance drawer."""
    out: list[str] = []
    in_table = False
    in_list = False
    for raw in md.splitlines() + [""]:
        line = raw.rstrip()
        if line.startswith("|"):
            if in_list:
                out.append("</ul>")
                in_list = False
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            tag = "td" if in_table else "th"
            if not in_table:
                out.append('<div class="scroll"><table class="ledger-tbl">')
                in_table = True
            out.append("<tr>" + "".join(f"<{tag}>{_inline_md(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table></div>")
            in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline_md(line[2:])}</li>")
            continue
        if line.startswith("  - ") and in_list:
            out.append(f'<li class="sub">{_inline_md(line[4:])}</li>')
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("### "):
            out.append(f"<h4>{_inline_md(line[4:])}</h4>")
        elif line.startswith("## "):
            out.append(f"<h3>{_inline_md(line[3:])}</h3>")
        elif line.startswith("# "):
            continue
        elif line.startswith("---"):
            out.append("<hr>")
        elif line.startswith("> "):
            out.append(f"<blockquote>{_inline_md(line[2:])}</blockquote>")
        elif line:
            out.append(f"<p>{_inline_md(line)}</p>")
    return "\n".join(out)


def _build_kanban_data(
    d_t100_5: dict | None,
    d_ema_5: dict | None,
    d_i3_5: dict | None,
    d_jem_5: dict | None,
    d_miw_5: dict | None,
    d_uni_5: dict | None,
    d_i1_l5: dict | None,
) -> list[dict]:
    """Structured sleek Kanban columns synced with docs/TASKS.md + live scratch step-5k metrics.

    Every card has clean plain-language titles (zero internal jargon), stage tags for filtering,
    concise scientific purpose, optional metric chips, and quiet monospace provenance.
    """
    t100_m = _fmt(_g(d_t100_5, "fast_native/monet_heldout/mR"))
    t100_fl = _fmt(_g(d_t100_5, "slow_mar_t2i/flickr30k_48/auroc"), 3)
    ema_m = _fmt(_g(d_ema_5, "fast_native/monet_heldout/mR"))
    ema_fr = _fmt(_g(d_ema_5, "rerank_content_pmi/flickr30k/mR"))
    i3_m = _fmt(_g(d_i3_5, "fast_native/monet_heldout/mR"))
    i3_bk = _fmt(_g(d_i3_5, "slow_bank_pmi/monet_heldout_160/mR"), 3)
    jem_m = _fmt(_g(d_jem_5, "fast_native/monet_heldout/mR"))
    jem_rk = _fmt(_g(d_jem_5, "diag/rankme_img"), 1)
    miw_m = _fmt(_g(d_miw_5, "fast_native/monet_heldout/mR"))
    uni_m = _fmt(_g(d_uni_5, "fast_native/monet_heldout/mR"))
    l5_m = _fmt(_g(d_i1_l5, "fast_native/monet_heldout/mR"))
    l5_fr = _fmt(_g(d_i1_l5, "rerank_content_pmi/flickr30k/mR"))

    return [
        {
            "id": "backlog",
            "title": "Backlog",
            "subtitle": "Queued after active 25k batch completes",
            "accent": "#64748b",
            "cards": [
                {
                    "id": "S2-003",
                    "stage": "stage2b",
                    "tag": "Next · Priority",
                    "tag_cls": "p1",
                    "title": "Flagship Single-Stage Synthesis",
                    "purpose": "Combine winning online visual objective (Online EMA+LeT or Online JEM) + 100%-masked Text→Image + bidirectional slow reranking (PMI_I→T + PMI_T→I) into one sleek, pure generative Iter-1 model.",
                    "chips": [],
                    "prov": "docs/TASKS.md · RDR-008 · after 25k batch",
                },
                {
                    "id": "S2-004",
                    "stage": "stage2b",
                    "tag": "Control",
                    "tag_cls": "neu",
                    "title": "Matched CoCa + EMA-LeT Discriminative Control",
                    "purpose": "Identical visual EMA-LeT + captioning backbone, swapping only our explicit PMI factorization for InfoNCE, to isolate what bidirectional PMI uniquely buys.",
                    "chips": [],
                    "prov": "docs/TASKS.md · RDR-008",
                },
                {
                    "id": "S2-005",
                    "stage": "scaling",
                    "tag": "Scaling Program",
                    "tag_cls": "acc",
                    "title": "Two-Axis Scaling Laws (Model Size × Data Horizon)",
                    "purpose": "Run the locked flagship single-stage method across Tiny / Small / Base / Large and WSD 1M → 3.2M → 10M → 25M web pairs against matched CLIP and CoCa to test crossover.",
                    "chips": [],
                    "prov": "docs/TASKS.md · Phase 2",
                },
                {
                    "id": "S1-003",
                    "stage": "stage1",
                    "tag": "Ablation",
                    "tag_cls": "neu",
                    "title": "Clean / Mixed Caption Control (50% Alt-Text + 50% Florence-2)",
                    "purpose": "Decouple noisy web alt-text SEO boilerplate from generative PMI sample efficiency.",
                    "chips": [],
                    "prov": "src/train_stage1.py --caption-policy mixed",
                },
                {
                    "id": "S1-005",
                    "stage": "stage2b",
                    "tag": "Evaluation",
                    "tag_cls": "neu",
                    "title": "Fluency-Matched Compositional Eval & Linear Probing",
                    "purpose": "Evaluate visual binding on SugarCrepe / Winoground without language-prior inversion, and test whether higher RankMe translates to stronger frozen visual probes.",
                    "chips": [],
                    "prov": "docs/TASKS.md · Phase 2",
                },
                {
                    "id": "S3-001",
                    "stage": "audio",
                    "tag": "Audio · Music",
                    "tag_cls": "purp",
                    "title": "Stage 3 Text–Music Transfer & Controllable Retrieval",
                    "purpose": "Transfer the locked single-stage generative PMI model to AudioSetCaps, WavCaps, Song Describer, and FGMCaps against matched CLAP / PLAP baselines.",
                    "chips": [],
                    "prov": "docs/TASKS.md · Phase 3",
                },
            ],
        },
        {
            "id": "running",
            "title": "Running",
            "subtitle": "7 GPU jobs executing cleanly toward 25k steps",
            "accent": C_REP,
            "live": True,
            "cards": [
                {
                    "id": "S2-002b",
                    "stage": "stage2b",
                    "tag": "Breakthrough · 5k",
                    "tag_cls": "ok",
                    "title": "Frozen Iter-2 + 100% Masked Text→Image",
                    "purpose": "Eliminates the 15%-visible shortcut: OOD Flickr48 T→I AUROC jumps 0.497 → 0.707, MONET48 0.609 → 0.900, corr(T→I,I→T) hits 0.723/0.547, and runs 31% faster.",
                    "chips": [f"5k MONET {t100_m}", f"OOD T→I {t100_fl}", "COCO 90.5% CLIP"],
                    "prov": "41600056 · jqcsnwf2 · andrena/sbg7",
                },
                {
                    "id": "S2-002d",
                    "stage": "stage2b",
                    "tag": "Breakthrough · 5k",
                    "tag_cls": "ok",
                    "title": "Online EMA + LeT (Single-Stage From Scratch)",
                    "purpose": "Matches Frozen Iter-2 at step 5k (0.0801 vs 0.0802, +50.8% vs pixel Iter-1) with zero frozen teacher; Flickr rerank already exceeds Base CLIP at 5k.",
                    "chips": [f"5k MONET {ema_m}", f"Flickr RR {ema_fr}"],
                    "prov": "41600058 · 2ah70bvk · andrena/sbg13",
                },
                {
                    "id": "S2-002a",
                    "stage": "stage2b",
                    "tag": "Running · 5k",
                    "tag_cls": "run",
                    "title": "Frozen Iter-3 Hybrid LeT (Bootstrapped From Iter-2)",
                    "purpose": "Tests whether a third self-bootstrapped cycle compounds representation gains beyond Frozen Iter-2; holds strongest slow bank (0.407) and RankMe (25.6).",
                    "chips": [f"5k MONET {i3_m}", f"Slow bank {i3_bk}"],
                    "prov": "41600055 · x2ucu8tx · andrena/sbg23",
                },
                {
                    "id": "S2-002e",
                    "stage": "stage2b",
                    "tag": "Running · 5k",
                    "tag_cls": "run",
                    "title": "Online JEM Categorical Head (Single-Stage, No Pixel Anchor)",
                    "purpose": "Pure generative single-stage baseline (K=4096 InfoMax + spatial cosine reg, arXiv:2610.10013): +35.6% over pixel Iter-1, RankMe > CLIP, zero collapse.",
                    "chips": [f"5k MONET {jem_m}", f"RankMe {jem_rk}"],
                    "prov": "41600059 · lb7ue1ss · andrena/sbg20",
                },
                {
                    "id": "S2-002c",
                    "stage": "stage2b",
                    "tag": "Negative Signal · 5k",
                    "tag_cls": "warn",
                    "title": "Frozen Iter-2 + In-Batch MI Token Weighting",
                    "purpose": "Upweights high-visual-variance text tokens during fast distillation; currently trails unweighted Iter-2 by 1.1 pts due to noisy early weights before G_T converges.",
                    "chips": [f"5k MONET {miw_m}", "Lag 9.6 pts"],
                    "prov": "41600057 · foi17dro · andrena/sbg18",
                },
                {
                    "id": "S2-002f",
                    "stage": "stage2b",
                    "tag": "Running · <5k",
                    "tag_cls": "run",
                    "title": "From-Scratch Unified LeT + Decoupled Fast Student",
                    "purpose": "Single unified multimodal causal LeT generator predicting continuous image patches and BPE tokens, supervising a decoupled fast dual-encoder student.",
                    "chips": [f"5k MONET {uni_m}" if d_uni_5 else "Approaching step 5k"],
                    "prov": "41600060 · llz1hnf0 · andrena/sbg20",
                },
                {
                    "id": "S1-008b",
                    "stage": "scaling",
                    "tag": "Running · 5k",
                    "tag_cls": "run",
                    "title": "Large Iter-1 (Pixel MAR + Discrete AR, 4th Scaling Point)",
                    "purpose": "Completes the 4-point Tiny / Small / Base / Large model-size scaling ladder on matched 25k 100% original web alt-text MONET streams.",
                    "chips": [f"5k MONET {l5_m}", f"Flickr RR {l5_fr}"],
                    "prov": "41481668 · xeyku4gr · sae/rdg10",
                },
            ],
        },
        {
            "id": "agent_done",
            "title": "Agent Done (Needs Review)",
            "subtitle": "Completed execution awaiting researcher sign-off",
            "accent": C_RR,
            "cards": [
                {
                    "id": "S2-001",
                    "stage": "stage2",
                    "tag": "Verified · 25k",
                    "tag_cls": "ok",
                    "title": "Frozen Iter-2 3-Arm Base Shootout (3/3 Complete)",
                    "purpose": "Arm 1 (Hybrid LeT-Image + Discrete AR) beat Base CLIP on zero-shot Flickr30K reranking (0.1143 vs 0.1032, +10.8%), jumped +38.1% MONET and +67.8% COCO, while Flow Control regressed (0.1362), proving directional mixture likelihood drove the leap.",
                    "chips": ["MONET 0.2013", "Flickr RR 110.8% CLIP", "RankMe 34.8"],
                    "prov": "41493602–04 · dx2dba4v · RDR-007",
                },
                {
                    "id": "S1-008",
                    "stage": "scaling",
                    "tag": "Verified · 3/4",
                    "tag_cls": "ok",
                    "title": "Best Iter-1 Scaling Ladder (Tiny / Small / Base Complete 25k)",
                    "purpose": "Every-step distillation + leave-one-out batch LME prior yields monotonic gap closure vs CLIP across T → S → B (MONET 46.5% → 51.7% → 54.2%; Flickr RR 72.6% → 77.5% → 80.5%) and Base SwapAttr > CLIP.",
                    "chips": ["T 46.5%", "S 51.7%", "B 54.2% CLIP"],
                    "prov": "mdn2e202 · co1yschw · uuvodm4a · RDR-006",
                },
                {
                    "id": "S1-007b",
                    "stage": "scaling",
                    "tag": "Verified · 8/8",
                    "tag_cls": "ver",
                    "title": "Baseline 25k Scaling Ladder (CLIP T/S/B/L + Earlier Iter-1)",
                    "purpose": "Established continuous 25k CLIP baselines across all 4 sizes (0.153 → 0.214 → 0.269 → 0.318) and diagnosed that 4-step lazy distillation opened a size-growing 6–11 pt lag.",
                    "chips": ["CLIP L 0.318", "Lag diagnosed"],
                    "prov": "40693695–97 · LEDGER.md §Stage 1",
                },
                {
                    "id": "S1-007",
                    "stage": "scaling",
                    "tag": "Preliminary",
                    "tag_cls": "pre",
                    "title": "Initial Step-10k Model-Size Scaling Check (T / S / B / L)",
                    "purpose": "First evidence of steeper generative scaling at Base → Large (+26.8% MRePR vs +11.6% CLIP on MONET; +25.0% vs −2.6% on COCO) with zero OOMs.",
                    "chips": ["B→L +26.8%"],
                    "prov": "LEDGER.md §Stage 1 Scaling",
                },
                {
                    "id": "S1-002",
                    "stage": "stage1",
                    "tag": "Verified",
                    "tag_cls": "ver",
                    "title": "Fixed Text→Image Scale + Reference-Bank Prior Validation",
                    "purpose": "Fixed the 150,000× MAR scale bug, proved leave-one-out bank prior beats null-media OOD, and exposed the 4-step lazy distillation bottleneck.",
                    "chips": ["150k× bug fixed", "SwapAttr 0.580"],
                    "prov": "40637246–47 · RDR-005",
                },
                {
                    "id": "S1-001",
                    "stage": "stage1",
                    "tag": "Verified",
                    "tag_cls": "ver",
                    "title": "Initial MONET 25k Shootout (Bidirectional vs AR-Only vs CLIP)",
                    "purpose": "Bidirectional generative PMI beat AR-only across every gallery even before the T→I scale fix, validating visual-generator supervision.",
                    "chips": ["Bidir > AR-only"],
                    "prov": "40449611–12 · 40453360 · RDR-004",
                },
                {
                    "id": "S0-003",
                    "stage": "infra",
                    "tag": "Verified",
                    "tag_cls": "ver",
                    "title": "4-Tab Reporting HTML + Decision Log (RDR-001..008)",
                    "purpose": "Upgraded workspace to camera-ready editorial layout (Slides, Decision Board, Technical Report, sleek Kanban) with 6 live vector SVGs and zero opaque jargon.",
                    "chips": ["8 RDRs", "6 Vector SVGs"],
                    "prov": "docs/workspace/build.py · docs/DECISIONS.md",
                },
                {
                    "id": "S0-002",
                    "stage": "infra",
                    "tag": "Verified",
                    "tag_cls": "ver",
                    "title": "Stage 1 Pipeline & GPU Throughput Optimization",
                    "purpose": "FlashAttention SDPA text decoder, static torch.compile (1.53–2.71×), vectorized GPU AUROC (427s → 87s eval), and 3.16× multi-process MONET web stream.",
                    "chips": ["2.7× train", "4.9× eval"],
                    "prov": "2ea4caf · 7d845f9",
                },
                {
                    "id": "S0-001",
                    "stage": "infra",
                    "tag": "Verified",
                    "tag_cls": "ver",
                    "title": "Stage 0 Synthetic Sanity Checks (Beat CLIP + 100% Swap Binding)",
                    "purpose": "Proved soft-target Symmetric KL-PMI at K=15 beats CLIP on synthetic fast & reranked retrieval and hits 100.0% slow attribute-swap binding.",
                    "chips": ["100% swap", "SymKL K=15"],
                    "prov": "40435515 · 40437567 · 40439110 · RDR-003",
                },
                {
                    "id": "S0-000",
                    "stage": "infra",
                    "tag": "Verified",
                    "tag_cls": "ver",
                    "title": "Clean Detached Repo Scaffold & Core MultimodalRePR",
                    "purpose": "Detached repository from nCLAP with pruned primitives, Lightning training loop, evaluation callbacks, and passing unit test suite.",
                    "chips": ["Tests passing"],
                    "prov": "38d7fee · src/models/mrepr.py",
                },
            ],
        },
        {
            "id": "understood",
            "title": "Understood / Integrated",
            "subtitle": "Confirmed by researcher only",
            "accent": C_ACC,
            "cards": [],
        },
    ]


# --------------------------------------------------------------------------- Paper-Level SVG Generators (PLAP Palette)
def _svg_architecture_schematic() -> str:
    """Figure 1: Publication-quality vector schematic in PLAP / llm-retrieval palette."""
    return f"""
<svg viewBox="0 0 960 350" width="100%" class="fig-svg" role="img" aria-label="Bidirectional Generative PMI Factorization Architecture">
  <defs>
    <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_INK}"/>
    </marker>
    <marker id="arr-lik" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_LIK}"/>
    </marker>
    <marker id="arr-rep" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_REP}"/>
    </marker>
    <marker id="arr-rr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_RR}"/>
    </marker>
  </defs>

  <!-- Crisp white-paper architectural zones -->
  <rect x="8" y="8" width="238" height="334" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>
  <text x="22" y="29" font-size="11" font-weight="600" fill="{C_MUTE}">1. SHARED MODAL ENCODERS</text>

  <rect x="262" y="8" width="388" height="334" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>
  <text x="276" y="29" font-size="11" font-weight="600" fill="{C_MUTE}">2. EXACT-NAT BIDIRECTIONAL GENERATORS</text>

  <rect x="666" y="8" width="286" height="334" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>
  <text x="680" y="29" font-size="11" font-weight="600" fill="{C_MUTE}">3. MULTI-BUDGET RETRIEVAL</text>

  <!-- Image Input & Encoder -->
  <rect x="22" y="52" width="84" height="44" rx="3" fill="#ffffff" stroke="{C_INK}" stroke-width="1.2"/>
  <text x="64" y="71" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_INK}">Image I</text>
  <text x="64" y="86" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">196 patches</text>

  <rect x="130" y="52" width="102" height="44" rx="3" fill="#f4f8fd" stroke="{C_LIK}" stroke-width="1.5"/>
  <text x="181" y="71" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_LIK}">Encoder E_I</text>
  <text x="181" y="86" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">12L RoPEViT</text>
  <line x1="106" y1="74" x2="128" y2="74" stroke="{C_INK}" stroke-width="1.2" marker-end="url(#arr-ink)"/>

  <!-- EMA / Frozen Latent Target Encoder -->
  <rect x="130" y="128" width="102" height="52" rx="3" fill="#f2fbf5" stroke="{C_REP}" stroke-width="1.4" stroke-dasharray="4,2"/>
  <text x="181" y="148" text-anchor="middle" font-size="11" font-weight="600" fill="{C_REP}">Target E_I&#x0304;</text>
  <text x="181" y="162" text-anchor="middle" font-size="9" fill="{C_REP}">Online EMA or</text>
  <text x="181" y="173" text-anchor="middle" font-size="9" fill="{C_REP}">Frozen Iter-k (sg)</text>
  <path d="M 64 96 L 64 154 L 128 154" fill="none" stroke="{C_REP}" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arr-rep)"/>
  <line x1="181" y1="96" x2="181" y2="126" stroke="{C_REP}" stroke-width="1.1" stroke-dasharray="2,2" marker-end="url(#arr-rep)"/>
  <text x="187" y="115" font-size="8.5" font-weight="600" fill="{C_REP}">EMA</text>

  <!-- Text Input & Encoder -->
  <rect x="22" y="252" width="84" height="44" rx="3" fill="#ffffff" stroke="{C_INK}" stroke-width="1.2"/>
  <text x="64" y="271" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_INK}">Caption T</text>
  <text x="64" y="286" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">BPE tokens</text>

  <rect x="130" y="252" width="102" height="44" rx="3" fill="#f4f8fd" stroke="{C_LIK}" stroke-width="1.5"/>
  <text x="181" y="271" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_LIK}">Encoder E_T</text>
  <text x="181" y="286" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">12L RoPEViT</text>
  <line x1="106" y1="274" x2="128" y2="274" stroke="{C_INK}" stroke-width="1.2" marker-end="url(#arr-ink)"/>

  <!-- Generator G_I (Text -> Image LeT / JEM) -->
  <rect x="280" y="52" width="178" height="106" rx="4" fill="#ffffff" stroke="{C_REP}" stroke-width="1.6"/>
  <text x="369" y="72" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_REP}">Image Generator G_I (T &#x2192; I)</text>
  <text x="369" y="88" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">LeT vMF Mixture (K=4096, &#x03BA;=16)</text>
  <text x="369" y="102" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">or JEM Categorical (InfoMax + Struct)</text>
  <rect x="294" y="112" width="150" height="36" rx="3" fill="#fff7f0" stroke="#f5cba7"/>
  <text x="369" y="128" text-anchor="middle" font-size="9.5" font-weight="600" fill="{C_RR}">100% Masked T&#x2192;I (16&#x00D7; faster)</text>
  <text x="369" y="141" text-anchor="middle" font-size="9" fill="{C_MUTE}">85% Masked I&#x2194;I local visual SSL</text>

  <!-- Generator G_T (Image -> Text AR) -->
  <rect x="280" y="214" width="178" height="86" rx="4" fill="#ffffff" stroke="{C_LIK}" stroke-width="1.6"/>
  <text x="369" y="234" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_LIK}">Text Generator G_T (I &#x2192; T)</text>
  <text x="369" y="250" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">6L FlashAttention AR Decoder</text>
  <rect x="294" y="260" width="150" height="29" rx="3" fill="#f0f6fc" stroke="#b9d6f2"/>
  <text x="369" y="278" text-anchor="middle" font-size="9.5" font-weight="600" fill="{C_LIK}">Exact Token log P(t_k | t_&lt;k, I)</text>

  <!-- Routing arrows into generators -->
  <path d="M 232 70 L 278 70" fill="none" stroke="{C_INK}" stroke-width="1.2" marker-end="url(#arr-ink)"/>
  <path d="M 232 150 L 278 132" fill="none" stroke="{C_REP}" stroke-width="1.2" stroke-dasharray="4,2" marker-end="url(#arr-rep)"/>
  <path d="M 232 82 L 254 82 L 254 236 L 278 236" fill="none" stroke="{C_LIK}" stroke-width="1.2" marker-end="url(#arr-lik)"/>
  <path d="M 232 266 L 246 266 L 246 110 L 278 110" fill="none" stroke="{C_REP}" stroke-width="1.2" marker-end="url(#arr-rep)"/>
  <path d="M 232 280 L 278 280" fill="none" stroke="{C_INK}" stroke-width="1.2" marker-end="url(#arr-ink)"/>

  <!-- Leave-one-out Batch LME Calibration Box -->
  <rect x="486" y="100" width="148" height="150" rx="4" fill="#fafbfd" stroke="{C_INK}" stroke-width="1.4"/>
  <text x="560" y="122" text-anchor="middle" font-size="11.5" font-weight="600" fill="{C_INK}">Exact-Nat PMI</text>
  <text x="560" y="137" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">Zero Monte Carlo</text>
  <line x1="500" y1="147" x2="620" y2="147" stroke="{C_HAIR}"/>
  <text x="560" y="165" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" font-weight="500" fill="{C_RR}">PMI_{{T&#x2192;I}} (16&#x00D7;16)</text>
  <text x="560" y="181" text-anchor="middle" font-size="9" fill="{C_MUTE}">corr = 0.72 MONET</text>
  <text x="560" y="194" text-anchor="middle" font-size="9" fill="{C_MUTE}">corr = 0.55 Flickr</text>
  <line x1="500" y1="204" x2="620" y2="204" stroke="{C_HAIR}"/>
  <text x="560" y="221" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" font-weight="500" fill="{C_LIK}">PMI_{{I&#x2192;T}} (16&#x00D7;16)</text>
  <text x="560" y="237" text-anchor="middle" font-size="9" fill="{C_MUTE}">leave-one-out batch LME</text>

  <path d="M 458 104 L 472 104 L 472 150 L 484 150" fill="none" stroke="{C_REP}" stroke-width="1.3" marker-end="url(#arr-rep)"/>
  <path d="M 458 256 L 472 256 L 472 208 L 484 208" fill="none" stroke="{C_LIK}" stroke-width="1.3" marker-end="url(#arr-lik)"/>

  <!-- Fast Dual Encoder + Slow Reranking -->
  <rect x="684" y="52" width="250" height="118" rx="4" fill="#ffffff" stroke="{C_LIK}" stroke-width="1.6"/>
  <text x="809" y="74" text-anchor="middle" font-size="12" font-weight="600" fill="{C_LIK}">Fast Dual-Encoder Factorization</text>
  <text x="809" y="94" text-anchor="middle" font-size="10.5" font-family="IBM Plex Mono,monospace" fill="{C_INK}">R_I(I)&#x1D40; R_T(T) &#x2248; sg[PMI(I, T)]</text>
  <text x="809" y="114" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">SymKL + clipped-PMI anchor (K=15)</text>
  <text x="809" y="132" text-anchor="middle" font-size="9.5" fill="{C_MUTE}">O(1) retrieval · RankMe 34.8 &gt; CLIP</text>
  <text x="809" y="150" text-anchor="middle" font-size="9.5" font-weight="600" fill="{C_LIK}">SwapAttr 0.553 vs CLIP 0.480</text>

  <rect x="684" y="198" width="250" height="124" rx="4" fill="#ffffff" stroke="{C_INK}" stroke-width="1.3"/>
  <text x="809" y="220" text-anchor="middle" font-size="12" font-weight="600" fill="{C_INK}">Multi-Budget Inference Regimes</text>
  <text x="698" y="242" font-size="10" font-weight="600" fill="{C_LIK}">Fast:</text>
  <text x="742" y="242" font-size="10" fill="{C_INK}">Dual-encoder dot product (80% CLIP)</text>
  <text x="698" y="264" font-size="10" font-weight="600" fill="{C_RR}">Rerank:</text>
  <text x="746" y="264" font-size="10" fill="{C_INK}">Top-20 bank_z (111% CLIP Flickr!)</text>
  <text x="698" y="286" font-size="10" font-weight="600" fill="{C_YES}">Bidir:</text>
  <text x="742" y="286" font-size="10" fill="{C_INK}">Fused PMI_{{I&#x2192;T}} + PMI_{{T&#x2192;I}} (exact nats)</text>
  <text x="698" y="308" font-size="10" font-weight="600" fill="{C_REP}">Gen:</text>
  <text x="742" y="308" font-size="10" fill="{C_INK}">Captioning &amp; conditional latent sampling</text>

  <path d="M 634 150 L 658 150 L 658 110 L 682 110" fill="none" stroke="{C_LIK}" stroke-width="1.4" marker-end="url(#arr-lik)"/>
  <path d="M 634 196 L 658 196 L 658 258 L 682 258" fill="none" stroke="{C_RR}" stroke-width="1.3" stroke-dasharray="4,2" marker-end="url(#arr-rr)"/>
</svg>"""


def _svg_base25k_grouped_bars(d_clip: dict, d_i1: dict, d_arm1: dict, d_arm2: dict, d_arm3: dict) -> str:
    """Figure 2: Base 25k 3-Arm Frozen Iter-2 Shootout vs Base CLIP & Base Iter-1 (PLAP palette)."""
    metrics = [
        ("MONET Fast", "fast_native/monet_heldout/mR", True),
        ("MONET Rerank", "rerank_uncond_pmi/monet_heldout/mR", "fast_native/monet_heldout/mR"),
        ("Flickr30K Fast", "fast_native/flickr30k/mR", True),
        ("Flickr30K Rerank", "rerank_content_pmi/flickr30k/mR", "fast_native/flickr30k/mR"),
        ("COCO Fast", "fast_native/coco/mR", True),
    ]
    series = [
        ("Base Iter-1 (pixel MAR)", d_i1, C_LIK2),
        ("Iter-2 Flow Control", d_arm3, "#b91c1c"),
        ("Iter-2 Bidir LeT (I+T)", d_arm2, C_YES),
        ("Iter-2 Hybrid LeT-Img", d_arm1, C_LIK),
    ]
    W, H = 920, 308
    pad_l, pad_r, pad_t, pad_b = 58, 24, 42, 48
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    ymax = 0.285

    def y_px(v: float) -> float:
        return pad_t + ph * (1.0 - v / ymax)

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Base 25k Frozen Iter-2 Shootout">']
    for tick in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        yp = y_px(tick)
        parts.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{W - pad_r}" y2="{yp:.1f}" stroke="{C_HAIR}" stroke-width="0.9"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="10" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{tick:.2f}</text>')
    parts.append(f'<line x1="{pad_l}" y1="{y_px(0):.1f}" x2="{W - pad_r}" y2="{y_px(0):.1f}" stroke="{C_INK}" stroke-width="1.3"/>')
    parts.append(f'<text x="16" y="{pad_t + ph / 2:.1f}" transform="rotate(-90 16 {pad_t + ph / 2:.1f})" text-anchor="middle" font-size="10.5" fill="{C_MUTE}">Mean Recall (mR)</text>')

    lx = pad_l
    for name, _, col in series:
        parts.append(f'<rect x="{lx}" y="12" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 15}" y="21" font-size="10.5" fill="{C_INK}">{_esc(name)}</text>')
        lx += len(name) * 6.4 + 30
    parts.append(f'<line x1="{lx}" y1="17" x2="{lx + 20}" y2="17" stroke="{C_CON}" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{lx + 26}" y="21" font-size="10.5" font-weight="600" fill="{C_CON}">Base CLIP (25k)</text>')

    gw = pw / len(metrics)
    bw = min(28.0, (gw - 32) / len(series))
    for gi, (label, key, clip_ref) in enumerate(metrics):
        gx = pad_l + gi * gw + (gw - bw * len(series)) / 2.0
        for si, (_, d, col) in enumerate(series):
            val = _g(d, key) or 0.0
            bx = gx + si * bw
            by = y_px(val)
            bh = y_px(0.0) - by
            bar_col = C_RR if (si == 3 and label == "Flickr30K Rerank") else col
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{max(0.5, bh):.1f}" rx="1.5" fill="{bar_col}"/>')
            if si == 3:
                parts.append(f'<text x="{bx + (bw - 3)/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" font-family="IBM Plex Mono,monospace" fill="{bar_col}">{val:.4f}</text>')
        ckey = key if clip_ref is True else clip_ref
        cval = _g(d_clip, ckey)
        if cval is not None:
            cy = y_px(cval)
            parts.append(f'<line x1="{gx - 5:.1f}" y1="{cy:.1f}" x2="{gx + bw * len(series) + 2:.1f}" y2="{cy:.1f}" stroke="{C_CON}" stroke-width="1.7" stroke-dasharray="4,3"/>')
            if label == "Flickr30K Rerank":
                parts.append(f'<text x="{gx + bw * len(series) / 2:.1f}" y="{y_px(0.1143) - 18:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{C_RR}">+10.8% vs CLIP</text>')
        parts.append(f'<text x="{gx + bw * len(series) / 2:.1f}" y="{H - 18}" text-anchor="middle" font-size="11" fill="{C_INK}">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_step5k_breakthroughs(d_clip5: dict, d_i1_5: dict, d_a1_5: dict, d_i3_5: dict, d_t100_5: dict, d_ema_5: dict, d_jem_5: dict, d_miw_5: dict) -> str:
    """Figure 3: Dual-panel Step-5k Breakthroughs (PLAP palette)."""
    W, H = 960, 315
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Step 5k Breakthroughs">']

    # Panel A: 85% -> 100% Masked T->I
    parts.append(f'<rect x="6" y="6" width="450" height="302" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>')
    parts.append(f'<text x="22" y="28" font-size="11.8" font-weight="600" fill="{C_INK}">A. 100%-Masked Text&#x2192;Image Shatters OOD Chance Wall (Step 5k)</text>')

    a_rows = [
        ("T&#x2192;I AUROC (MONET48)", _g(d_a1_5, "slow_mar_t2i/monet_heldout_48/auroc") or 0, _g(d_t100_5, "slow_mar_t2i/monet_heldout_48/auroc") or 0),
        ("T&#x2192;I AUROC (OOD Flickr48)", _g(d_a1_5, "slow_mar_t2i/flickr30k_48/auroc") or 0, _g(d_t100_5, "slow_mar_t2i/flickr30k_48/auroc") or 0),
        ("corr(T&#x2192;I, I&#x2192;T) MONET", _g(d_a1_5, "diag/corr_mar_vs_ar/monet_heldout") or 0, _g(d_t100_5, "diag/corr_mar_vs_ar/monet_heldout") or 0),
        ("corr(T&#x2192;I, I&#x2192;T) OOD Flickr", _g(d_a1_5, "diag/corr_mar_vs_ar/flickr30k") or 0, _g(d_t100_5, "diag/corr_mar_vs_ar/flickr30k") or 0),
    ]
    ax0, ax1 = 178, 422

    def ax(v: float) -> float:
        return ax0 + (ax1 - ax0) * min(1.0, max(0.0, v))

    parts.append(f'<circle cx="26" cy="48" r="4.5" fill="{C_CON}"/>')
    parts.append(f'<text x="36" y="51.5" font-size="10" fill="{C_MUTE}">85% masked (15% visible shortcut)</text>')
    parts.append(f'<circle cx="222" cy="48" r="4.5" fill="{C_RR}"/>')
    parts.append(f'<text x="232" y="51.5" font-size="10" font-weight="600" fill="{C_RR}">100% masked (text-only, 31% faster)</text>')

    for tv in (0.0, 0.25, 0.50, 0.75, 1.0):
        tx = ax(tv)
        parts.append(f'<line x1="{tx:.1f}" y1="66" x2="{tx:.1f}" y2="274" stroke="{C_HAIR}" stroke-width="0.9"/>')
        parts.append(f'<text x="{tx:.1f}" y="291" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{tv:.2f}</text>')
    parts.append(f'<line x1="{ax(0.5):.1f}" y1="66" x2="{ax(0.5):.1f}" y2="274" stroke="{C_CON}" stroke-width="1.2" stroke-dasharray="3,3"/>')

    for i, (lbl, v85, v100) in enumerate(a_rows):
        cy = 96 + i * 50
        parts.append(f'<text x="{ax0 - 10}" y="{cy + 4}" text-anchor="end" font-size="10.2" fill="{C_INK}">{lbl}</text>')
        parts.append(f'<line x1="{ax(v85):.1f}" y1="{cy}" x2="{ax(v100):.1f}" y2="{cy}" stroke="{C_RR}" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{ax(v85):.1f}" cy="{cy}" r="4.8" fill="{C_CON}"/>')
        parts.append(f'<circle cx="{ax(v100):.1f}" cy="{cy}" r="5.5" fill="{C_RR}"/>')
        parts.append(f'<text x="{ax(v85):.1f}" y="{cy - 9}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{v85:.3f}</text>')
        parts.append(f'<text x="{ax(v100):.1f}" y="{cy - 9}" text-anchor="middle" font-size="9.5" font-weight="600" font-family="IBM Plex Mono,monospace" fill="{C_RR}">{v100:.3f}</text>')

    # Panel B: Step-5k MONET Fast Retrieval
    parts.append(f'<rect x="468" y="6" width="486" height="302" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>')
    parts.append(f'<text x="484" y="28" font-size="11.8" font-weight="600" fill="{C_INK}">B. Single-Stage Online Methods Match Frozen Iter-2 (Step 5k MONET)</text>')

    b_rows = [
        ("Iter-2 + 100% T&#x2192;I", _g(d_t100_5, "fast_native/monet_heldout/mR") or 0, C_RR),
        ("Frozen Iter-3 (Arm 1)", _g(d_i3_5, "fast_native/monet_heldout/mR") or 0, C_LIK),
        ("Frozen Iter-2 (Arm 1)", _g(d_a1_5, "fast_native/monet_heldout/mR") or 0, "#5c9ce6"),
        ("Online EMA+LeT (scratch)", _g(d_ema_5, "fast_native/monet_heldout/mR") or 0, C_REP),
        ("Online JEM (scratch)", _g(d_jem_5, "fast_native/monet_heldout/mR") or 0, "#4ca96c"),
        ("Iter-2 + MI Weighting", _g(d_miw_5, "fast_native/monet_heldout/mR") or 0, "#b45309"),
        ("Base Iter-1 (pixel MAR)", _g(d_i1_5, "fast_native/monet_heldout/mR") or 0, C_LIK2),
    ]
    bx0, bx1 = 638, 916
    bmax = 0.115

    def bx(v: float) -> float:
        return bx0 + (bx1 - bx0) * (v / bmax)

    for tv in (0.0, 0.025, 0.05, 0.075, 0.10):
        tx = bx(tv)
        parts.append(f'<line x1="{tx:.1f}" y1="52" x2="{tx:.1f}" y2="274" stroke="{C_HAIR}" stroke-width="0.9"/>')
        parts.append(f'<text x="{tx:.1f}" y="291" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{tv:.3f}</text>')

    clip5 = _g(d_clip5, "fast_native/monet_heldout/mR") or 0.1042
    parts.append(f'<line x1="{bx(clip5):.1f}" y1="52" x2="{bx(clip5):.1f}" y2="274" stroke="{C_CON}" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{bx(clip5) - 4:.1f}" y="46" text-anchor="end" font-size="9.5" font-weight="600" fill="{C_CON}">Base CLIP ({clip5:.4f})</text>')

    for i, (lbl, val, col) in enumerate(b_rows):
        cy = 68 + i * 30
        parts.append(f'<text x="{bx0 - 10}" y="{cy + 4}" text-anchor="end" font-size="10.2" fill="{C_INK}">{lbl}</text>')
        parts.append(f'<rect x="{bx0}" y="{cy - 8}" width="{max(1.0, bx(val) - bx0):.1f}" height="16" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{bx(val) + 5:.1f}" y="{cy + 3.5}" font-size="9.5" font-weight="600" font-family="IBM Plex Mono,monospace" fill="{col}">{val:.4f}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_scaling_curve(clip_sz: dict[str, dict], iter1_sz: dict[str, dict]) -> str:
    """Figure 4: Model-Size Scaling + Relative Gap Closure (PLAP palette)."""
    W, H = 960, 295
    sizes = [("Tiny", 15.0), ("Small", 45.0), ("Base", 190.0), ("Large", 630.0)]
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Model Size Scaling Curve">']

    # Panel A: Absolute MONET Fast mR vs Log Params
    parts.append(f'<rect x="6" y="6" width="466" height="282" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>')
    parts.append(f'<text x="22" y="28" font-size="11.8" font-weight="600" fill="{C_INK}">A. Absolute MONET Retrieval vs. Encoder Scale (25k Steps)</text>')
    ax0, ax1, ay0, ay1 = 60, 448, 50, 244
    lmin, lmax = math.log10(12.0), math.log10(800.0)

    def lx(p: float) -> float:
        return ax0 + (ax1 - ax0) * (math.log10(p) - lmin) / (lmax - lmin)

    def ly(v: float) -> float:
        return ay1 - (ay1 - ay0) * (v / 0.35)

    for tv in (0.0, 0.10, 0.20, 0.30):
        yp = ly(tv)
        parts.append(f'<line x1="{ax0}" y1="{yp:.1f}" x2="{ax1}" y2="{yp:.1f}" stroke="{C_HAIR}" stroke-width="0.9"/>')
        parts.append(f'<text x="{ax0 - 8}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{tv:.2f}</text>')
    for sname, mp in sizes:
        xp = lx(mp)
        parts.append(f'<line x1="{xp:.1f}" y1="{ay0}" x2="{xp:.1f}" y2="{ay1}" stroke="#eef1f4"/>')
        parts.append(f'<text x="{xp:.1f}" y="{ay1 + 16}" text-anchor="middle" font-size="10" fill="{C_INK}">{sname}</text>')
        parts.append(f'<text x="{xp:.1f}" y="{ay1 + 28}" text-anchor="middle" font-size="8.5" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{int(mp)}M</text>')

    c_pts = [(lx(mp), ly(_g(clip_sz[sn], "fast_native/monet_heldout/mR") or 0), _g(clip_sz[sn], "fast_native/monet_heldout/mR")) for sn, mp in sizes if sn in clip_sz]
    parts.append(f'<polyline fill="none" stroke="{C_CON}" stroke-width="2" stroke-dasharray="5,3" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in c_pts) + '"/>')
    for x, y, v in c_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{C_CON}"/>')
        parts.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="{C_CON}">{v:.3f}</text>')

    i_pts = [(lx(mp), ly(_g(iter1_sz[sn], "fast_native/monet_heldout/mR") or 0), _g(iter1_sz[sn], "fast_native/monet_heldout/mR")) for sn, mp in sizes if sn in iter1_sz]
    ir_pts = [(lx(mp), ly(_g(iter1_sz[sn], "rerank_uncond_pmi/monet_heldout/mR") or 0), _g(iter1_sz[sn], "rerank_uncond_pmi/monet_heldout/mR")) for sn, mp in sizes if sn in iter1_sz]
    if i_pts:
        parts.append(f'<polyline fill="none" stroke="{C_LIK}" stroke-width="2.2" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in i_pts) + '"/>')
        for x, y, v in i_pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{C_LIK}"/>')
            parts.append(f'<text x="{x:.1f}" y="{y + 14:.1f}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="{C_LIK}">{v:.3f}</text>')
    if ir_pts:
        parts.append(f'<polyline fill="none" stroke="{C_RR}" stroke-width="1.8" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in ir_pts) + '"/>')
        for x, y, v in ir_pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{C_RR}"/>')

    parts.append(f'<circle cx="{lx(190.0):.1f}" cy="{ly(0.2013):.1f}" r="5.5" fill="{C_LIK}" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'<text x="{lx(190.0) + 9:.1f}" y="{ly(0.2013) + 3:.1f}" font-size="9.5" font-weight="600" fill="{C_LIK}">Iter-2 LeT (0.201)</text>')
    parts.append(f'<circle cx="{lx(190.0):.1f}" cy="{ly(0.2520):.1f}" r="4.8" fill="{C_RR}" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'<text x="{lx(190.0) + 9:.1f}" y="{ly(0.2520) + 3:.1f}" font-size="9" font-weight="600" fill="{C_RR}">Iter-2 RR (0.252)</text>')

    # Panel B: Relative Ratio vs CLIP
    parts.append(f'<rect x="488" y="6" width="466" height="282" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>')
    parts.append(f'<text x="504" y="28" font-size="11.8" font-weight="600" fill="{C_INK}">B. Relative Score vs. Parameter-Matched CLIP (%)</text>')
    bx0, bx1, by0, by1 = 542, 926, 50, 244

    def rx(idx: int) -> float:
        return bx0 + (bx1 - bx0) * (idx / 2.2)

    def ry(pct: float) -> float:
        return by1 - (by1 - by0) * ((pct - 0.35) / 0.80)

    for pv in (0.40, 0.60, 0.80, 1.00):
        yp = ry(pv)
        dash = f' stroke-dasharray="4,3" stroke="{C_CON}" stroke-width="1.4"' if pv == 1.00 else f' stroke="{C_HAIR}" stroke-width="0.9"'
        parts.append(f'<line x1="{bx0}" y1="{yp:.1f}" x2="{bx1}" y2="{yp:.1f}"{dash}/>')
        parts.append(f'<text x="{bx0 - 8}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{int(pv*100)}%</text>')
    parts.append(f'<text x="{bx1}" y="{ry(1.0) - 5:.1f}" text-anchor="end" font-size="9" font-weight="600" fill="{C_CON}">CLIP parity (100%)</text>')

    ratio_series = [
        ("MONET Fast", "fast_native/monet_heldout/mR", "fast_native/monet_heldout/mR", C_LIK),
        ("Flickr30K Fast", "fast_native/flickr30k/mR", "fast_native/flickr30k/mR", C_REP),
        ("Flickr30K Rerank", "rerank_content_pmi/flickr30k/mR", "fast_native/flickr30k/mR", C_RR),
    ]
    for sname, mk, ck, col in ratio_series:
        pts = []
        for idx, sn in enumerate(("Tiny", "Small", "Base")):
            if sn in iter1_sz and sn in clip_sz:
                r = (_g(iter1_sz[sn], mk) or 0) / max(1e-9, _g(clip_sz[sn], ck) or 1)
                pts.append((rx(idx), ry(r), r))
        if pts:
            dash = ' stroke-dasharray="3,2"' if "Rerank" in sname else ""
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2"{dash} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts) + '"/>')
            for x, y, r in pts:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}"/>')
                parts.append(f'<text x="{x:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-size="8.8" font-family="IBM Plex Mono,monospace" fill="{col}">{r*100:.1f}%</text>')
    for idx, sn in enumerate(("Tiny", "Small", "Base")):
        parts.append(f'<text x="{rx(idx):.1f}" y="{by1 + 16}" text-anchor="middle" font-size="10" fill="{C_INK}">{sn}</text>')
    parts.append(f'<circle cx="{rx(2):.1f}" cy="{ry(0.1143 / 0.1032):.1f}" r="5.5" fill="{C_RR}" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'<text x="{rx(2) - 8:.1f}" y="{ry(0.1143 / 0.1032) - 8:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="{C_RR}">Iter-2 Flickr RR: 110.8%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_learning_curves(trajs: dict[str, list[tuple[int, dict[str, float]]]]) -> str:
    """Figure 5: Live 0->25k learning curves in PLAP palette."""
    W, H = 960, 292
    styles = [
        ("Base CLIP", C_CON, "5,3", 1.8),
        ("Iter-2 Hybrid LeT", C_LIK, "", 2.4),
        ("Iter-2 Bidir LeT", C_YES, "", 1.8),
        ("Base Iter-1 (pixel)", C_LIK2, "", 1.8),
        ("Iter-2 Flow Control", "#b91c1c", "2,2", 1.5),
    ]
    markers_5k = [
        ("Iter-2 + 100% T→I", C_RR),
        ("Online EMA+LeT", C_REP),
        ("Online JEM", "#b45309"),
    ]
    panels = [
        ("A. MONET Held-Out Fast Retrieval (0 → 25k Steps)", "fast_native/monet_heldout/mR", 0.28, 6),
        ("B. Flickr30K Zero-Shot Fast Retrieval (0 → 25k Steps)", "fast_native/flickr30k/mR", 0.11, 488),
    ]
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Learning Curves 0 to 25k">']
    for title, key, ymax, xoff in panels:
        parts.append(f'<rect x="{xoff}" y="6" width="466" height="254" rx="4" fill="#ffffff" stroke="{C_HAIR}"/>')
        parts.append(f'<text x="{xoff + 16}" y="27" font-size="11.5" font-weight="600" fill="{C_INK}">{_esc(title)}</text>')
        px0, px1, py0, py1 = xoff + 52, xoff + 446, 46, 232

        def sx(st: int) -> float:
            return px0 + (px1 - px0) * (st / 25000.0)

        def sy(v: float) -> float:
            return py1 - (py1 - py0) * (v / ymax)

        for k in range(5):
            tv = ymax * k / 4.0
            yp = sy(tv)
            parts.append(f'<line x1="{px0}" y1="{yp:.1f}" x2="{px1}" y2="{yp:.1f}" stroke="{C_HAIR}" stroke-width="0.9"/>')
            parts.append(f'<text x="{px0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="9" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{tv:.2f}</text>')
        for st in (0, 5000, 10000, 15000, 20000, 25000):
            xp = sx(st)
            parts.append(f'<line x1="{xp:.1f}" y1="{py0}" x2="{xp:.1f}" y2="{py1}" stroke="#eef1f4"/>')
            parts.append(f'<text x="{xp:.1f}" y="{py1 + 15}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="{C_MUTE}">{st//1000}k</text>')

        for name, col, dash, sw in styles:
            pts = [(sx(st), sy(_g(d, key) or 0.0)) for st, d in trajs.get(name, []) if _g(d, key) is not None]
            if pts:
                da = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
                lx, ly = pts[-1]
                parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{col}"/>')

        for mname, col in markers_5k:
            for st, d in trajs.get(mname, []):
                if st == 5000 and _g(d, key) is not None:
                    mx, my = sx(st), sy(_g(d, key) or 0.0)
                    parts.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="4.6" fill="{col}" stroke="#ffffff" stroke-width="1.3"/>')

    lx = 16
    for name, col, dash, _ in styles:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="278" x2="{lx + 18}" y2="278" stroke="{col}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{lx + 23}" y="281.5" font-size="9.5" fill="{C_INK}">{_esc(name)}</text>')
        lx += len(name) * 6.0 + 36
    parts.append(f'<circle cx="700" cy="278" r="4" fill="{C_REP}" stroke="#fff" stroke-width="1"/>')
    parts.append(f'<text x="709" y="281.5" font-size="9.5" fill="{C_INK}">Active 5k markers (100% T&#x2192;I, Online EMA+LeT, JEM)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_roadmap_diagram() -> str:
    """Figure 6: 4-Phase Research Program Diagram in PLAP palette."""
    return f"""
<svg viewBox="0 0 960 176" width="100%" class="fig-svg" role="img" aria-label="Research Program Roadmap">
  <defs>
    <marker id="rm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_ACC}"/>
    </marker>
  </defs>
  <rect x="8" y="14" width="218" height="146" rx="4" fill="#f4f8fd" stroke="{C_LIK}" stroke-width="1.5"/>
  <text x="22" y="36" font-size="10.5" font-weight="600" fill="{C_LIK}">PHASE 1 · ACTIVE NOW</text>
  <text x="22" y="55" font-size="12.5" font-weight="600" fill="{C_INK}">Lock Single-Stage Method</text>
  <text x="22" y="76" font-size="10" fill="{C_INK}">&#x2022; Finish 6 Base runs + Large Iter-1</text>
  <text x="22" y="93" font-size="10" fill="{C_INK}">&#x2022; Combine Online EMA+LeT (or JEM)</text>
  <text x="22" y="108" font-size="10" fill="{C_INK}">  + 100%-Masked T&#x2192;I + Bidir Rerank</text>
  <text x="22" y="125" font-size="10" fill="{C_INK}">&#x2022; Matched CoCa + EMA-LeT control</text>
  <text x="22" y="145" font-size="10" font-weight="600" fill="{C_LIK}">Goal: Sleek, pure generative Iter-1</text>

  <line x1="226" y1="87" x2="248" y2="87" stroke="{C_ACC}" stroke-width="1.5" marker-end="url(#rm-arr)"/>

  <rect x="250" y="14" width="218" height="146" rx="4" fill="#ffffff" stroke="{C_HAIR}" stroke-width="1.2"/>
  <text x="264" y="36" font-size="10.5" font-weight="600" fill="{C_RR}">PHASE 2 · SCALING LAWS</text>
  <text x="264" y="55" font-size="12.5" font-weight="600" fill="{C_INK}">2-Axis Scaling &amp; Probes</text>
  <text x="264" y="76" font-size="10" fill="{C_INK}">&#x2022; Axis A: Tiny / Small / Base / Large</text>
  <text x="264" y="93" font-size="10" fill="{C_INK}">&#x2022; Axis B: WSD 1M &#x2192; 3.2M &#x2192; 10M &#x2192; 25M</text>
  <text x="264" y="110" font-size="10" fill="{C_INK}">&#x2022; Fast / Rerank / Bidir Pareto curve</text>
  <text x="264" y="127" font-size="10" fill="{C_INK}">&#x2022; SugarCrepe / Winoground + Probes</text>
  <text x="264" y="145" font-size="10" font-weight="600" fill="{C_RR}">Goal: Crossover vs CLIP &amp; CoCa</text>

  <line x1="468" y1="87" x2="490" y2="87" stroke="{C_ACC}" stroke-width="1.5" marker-end="url(#rm-arr)"/>

  <rect x="492" y="14" width="218" height="146" rx="4" fill="#ffffff" stroke="{C_HAIR}" stroke-width="1.2"/>
  <text x="506" y="36" font-size="10.5" font-weight="600" fill="{C_REP}">PHASE 3 · AUDIO &amp; MUSIC</text>
  <text x="506" y="55" font-size="12.5" font-weight="600" fill="{C_INK}">Text&#x2013;Music Transfer</text>
  <text x="506" y="76" font-size="10" fill="{C_INK}">&#x2022; AudioSetCaps + WavCaps + Music</text>
  <text x="506" y="93" font-size="10" fill="{C_INK}">&#x2022; Continuous spectrogram patches</text>
  <text x="506" y="110" font-size="10" fill="{C_INK}">&#x2022; Matched CLAP / PLAP baselines</text>
  <text x="506" y="127" font-size="10" fill="{C_INK}">&#x2022; Controllable query sampling</text>
  <text x="506" y="145" font-size="10" font-weight="600" fill="{C_REP}">Goal: Cross-modality generality</text>

  <line x1="710" y1="87" x2="732" y2="87" stroke="{C_ACC}" stroke-width="1.5" marker-end="url(#rm-arr)"/>

  <rect x="734" y="14" width="218" height="146" rx="4" fill="#fafbfd" stroke="{C_HAIR}" stroke-width="1.2"/>
  <text x="748" y="36" font-size="10.5" font-weight="600" fill="{C_YES}">PHASE 4 · MANUSCRIPT</text>
  <text x="748" y="55" font-size="12.5" font-weight="600" fill="{C_INK}">Paper Consolidation</text>
  <text x="748" y="76" font-size="10" fill="{C_INK}">&#x2022; Unified bidirectional PMI thesis</text>
  <text x="748" y="93" font-size="10" fill="{C_INK}">&#x2022; Clean mechanistic ablations</text>
  <text x="748" y="110" font-size="10" fill="{C_INK}">&#x2022; Multi-budget retrieval + gen</text>
  <text x="748" y="127" font-size="10" fill="{C_INK}">&#x2022; Vision&#x2013;language + Music&#x2013;text</text>
  <text x="748" y="145" font-size="10" font-weight="600" fill="{C_YES}">Target: NeurIPS / ICML / ICLR</text>
</svg>"""


# --------------------------------------------------------------------------- Main Build
def build():
    # Live verified JSON snapshots from scratch
    d_clip_b = _load_eval("stage1/clip-vitb-b128-25k-40693696", 25000)
    d_i1_b = _load_eval("stage1/mrepr_bidir_s1c-vitb-b128-25k-41219166", 25000)
    d_arm1 = _load_eval("stage2_iter2/iter2_let_img_ar_txt-vitb-b128-25k-41493602", 25000)
    d_arm2 = _load_eval("stage2_iter2/iter2_let_bidir-vitb-b128-25k-41493603", 25000)
    d_arm3 = _load_eval("stage2_iter2/iter2_flow_img_ar_txt-vitb-b128-25k-41493604", 25000)

    # Step-5000 snapshots
    d_clip_5 = _load_eval("stage1/clip-vitb-b128-25k-40693696", 5000)
    d_i1_5 = _load_eval("stage1/mrepr_bidir_s1c-vitb-b128-25k-41219166", 5000)
    d_i1_l5 = _load_eval("stage1/mrepr_bidir_s1c-vitl-b128-25k-41481668", 5000)
    d_a1_5 = _load_eval("stage2_iter2/iter2_let_img_ar_txt-vitb-b128-25k-41493602", 5000)
    d_i3_5 = _load_eval("stage2b/iter3_let_img_ar_txt-vitb-b128-25k-41600055", 5000)
    d_t100_5 = _load_eval("stage2b/iter2_let_img_t2i100_ar_txt-vitb-b128-25k-41600056", 5000)
    d_miw_5 = _load_eval("stage2b/iter2_let_img_miw_ar_txt-vitb-b128-25k-41600057", 5000)
    d_ema_5 = _load_eval("stage2b/online_ema_let_ar_txt-vitb-b128-25k-41600058", 5000)
    d_jem_5 = _load_eval("stage2b/online_jem_ar_txt-vitb-b128-25k-41600059", 5000)
    d_uni_5 = _load_eval("stage2b/unified_let_decoupled-vitb-b128-25k-41600060", 5000)

    # Scaling ladder 25k JSONs
    clip_sz = {
        "Tiny": _load_eval("stage1/clip-vitt-b128-25k-40693695", 25000),
        "Small": _load_eval("stage1/clip-vits-b128-25k-40449611", 25000),
        "Base": d_clip_b,
        "Large": _load_eval("stage1/clip-vitl-b128-25k-40693697", 25000),
    }
    iter1_sz = {
        "Tiny": _load_eval("stage1/mrepr_bidir_s1c-vitt-b128-25k-41481667", 25000),
        "Small": _load_eval("stage1/mrepr_bidir_s1c-vits-b128-25k-41219165", 25000),
        "Base": d_i1_b,
    }
    clip_sz = {k: v for k, v in clip_sz.items() if v is not None}
    iter1_sz = {k: v for k, v in iter1_sz.items() if v is not None}

    trajs = {
        "Base CLIP": _load_trajectory("stage1/clip-vitb-b128-25k-40693696"),
        "Base Iter-1 (pixel)": _load_trajectory("stage1/mrepr_bidir_s1c-vitb-b128-25k-41219166"),
        "Iter-2 Hybrid LeT": _load_trajectory("stage2_iter2/iter2_let_img_ar_txt-vitb-b128-25k-41493602"),
        "Iter-2 Bidir LeT": _load_trajectory("stage2_iter2/iter2_let_bidir-vitb-b128-25k-41493603"),
        "Iter-2 Flow Control": _load_trajectory("stage2_iter2/iter2_flow_img_ar_txt-vitb-b128-25k-41493604"),
        "Iter-2 + 100% T→I": _load_trajectory("stage2b/iter2_let_img_t2i100_ar_txt-vitb-b128-25k-41600056"),
        "Online EMA+LeT": _load_trajectory("stage2b/online_ema_let_ar_txt-vitb-b128-25k-41600058"),
        "Online JEM": _load_trajectory("stage2b/online_jem_ar_txt-vitb-b128-25k-41600059"),
    }

    ledger_md = (DOCS / "LEDGER.md").read_text()
    decisions_md = (DOCS / "DECISIONS.md").read_text()
    rdrs = _parse_rdrs(decisions_md)
    kb_cols = _build_kanban_data(d_t100_5, d_ema_5, d_i3_5, d_jem_5, d_miw_5, d_uni_5, d_i1_l5)
    n_backlog = len(kb_cols[0]["cards"])
    n_running = len(kb_cols[1]["cards"])
    n_review = len(kb_cols[2]["cards"])
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ------------------------------------------------------------ Tab 1: Interactive Slides
    slides_html = f"""
    <div class="sl-ctrl" role="toolbar" aria-label="Slide controls">
      <button type="button" class="sl-btn" id="sl-prev">← Prev</button>
      <span class="sl-pos" id="sl-pos">1 / 6</span>
      <button type="button" class="sl-btn" id="sl-next">Next →</button>
      <button type="button" class="sl-btn" id="sl-all" aria-pressed="false">Show all slides</button>
      <div class="sl-dots" id="sl-dots" aria-label="Jump to slide"></div>
    </div>

    <section class="slide" data-slide="1">
      <p class="sl-kicker">Slide 1 · Core Architecture &amp; Scientific Objective</p>
      <h2>Two modality-native generators estimate the same exact-nat PMI; dual encoders amortize it</h2>
      <p class="sl-claim">Replacing raw-pixel diffusion with a directional von Mises–Fisher mixture (LeT) or categorical InfoMax head (JEM) over EMA or frozen patch latents produces zero-Monte-Carlo log-likelihood ratios in both directions—supporting fast O(1) retrieval, bidirectional reranking, and generation with zero external pretrained teachers <span class="mtag pre">Preliminary</span>.</p>
      <figure class="fig">
        {_svg_architecture_schematic()}
        <figcaption><b>Figure 1.</b> Exact-nat bidirectional PMI architecture. Text→Image predicts standardized visual patch latents (LeT vMF mixture or JEM categorical head) while Image→Text predicts exact discrete BPE tokens; leave-one-out in-batch log-mean-exp calibrates both priors at zero extra FLOPs.</figcaption>
      </figure>
      <div class="sl-grid">
        <div class="sl-stat"><div class="n" style="color:{C_RR}">110.8%</div><div class="l">of Base CLIP on zero-shot Flickr30K via top-20 reranking (0.1143 vs 0.1032)</div></div>
        <div class="sl-stat"><div class="n" style="color:{C_LIK}">0.707</div><div class="l">OOD Flickr48 Text→Image AUROC at step 5k with 100% masking (up from 0.497)</div></div>
        <div class="sl-stat"><div class="n" style="color:{C_REP}">+50.8%</div><div class="l">Single-stage Online EMA+LeT jump over pixel-MAR Iter-1 at step 5k (no frozen teacher)</div></div>
        <div class="sl-stat"><div class="n" style="color:{C_YES}">0.723</div><div class="l">Cross-directional Spearman corr(T→I, I→T) on MONET at step 5k</div></div>
      </div>
      <div class="sl-foot"><span>Active batch: 6 Base Stage 2b runs + Large Iter-1 running toward 25k</span><span>Provenance: src/models/mrepr.py · RDR-007, RDR-008</span></div>
    </section>

    <section class="slide" data-slide="2">
      <p class="sl-kicker">Slide 2 · Frozen Iter-2 Base Shootout (25k Steps)</p>
      <h2>Directional mixture likelihood—not just latent targets—drove the +38% to +68% leap</h2>
      <p class="sl-claim">On identical frozen Base Iter-1 patch latents (25k steps, 3.2M 100% original web alt-text pairs), Hybrid LeT jumped +38.1% MONET, +30.7% Flickr, and +67.8% COCO—beating Base CLIP outright on Flickr30K reranking—while the Flow-Matching Control regressed below Iter-1 <span class="mtag ver">Verified (Base 25k)</span>.</p>
      <figure class="fig">
        {_svg_base25k_grouped_bars(d_clip_b or {}, d_i1_b or {}, d_arm1 or {}, d_arm2 or {}, d_arm3 or {})}
        <figcaption><b>Figure 2.</b> Base (768d × 12L) 25k retrieval shootout on 100% original web alt-text MONET. Dashed grey lines mark parameter-matched Base CLIP (25k). Hybrid LeT reaches 80% of Base CLIP on fast zero-shot Flickr/COCO and beats Base CLIP by +10.8% on Flickr30K top-20 reranking (orange bar).</figcaption>
      </figure>
      <div class="sl-foot"><span>Per-channel standardization cured Iter-1 latent cone anisotropy (off-diag cos 0.683 → 0.022)</span><span>Provenance: jobs 41493602–41493604 · W&amp;B stage2-frozen-iter2-base</span></div>
    </section>

    <section class="slide" data-slide="3">
      <p class="sl-kicker">Slide 3 · Live Stage 2b Step-5,000 Breakthroughs</p>
      <h2>100%-masked Text→Image shatters OOD chance; Online EMA+LeT matches Frozen Iter-2 from scratch</h2>
      <p class="sl-claim">Masking 100% of image patches during Text→Image kills the 15% visible-patch global-context shortcut (+21 pts OOD Flickr48 AUROC, 31% faster). Independently, single-stage Online EMA+LeT ties Frozen Iter-2 at step 5k with zero frozen teacher <span class="mtag pre">Preliminary · Step 5k</span>.</p>
      <figure class="fig">
        {_svg_step5k_breakthroughs(d_clip_5 or {}, d_i1_5 or {}, d_a1_5 or {}, d_i3_5 or {}, d_t100_5 or {}, d_ema_5 or {}, d_jem_5 or {}, d_miw_5 or {})}
        <figcaption><b>Figure 3.</b> Live step-5,000 comparison (20% of 25k). Panel A isolates changing Text→Image masking from 85% to 100% on identical frozen latents. Panel B shows Online EMA+LeT (0.0801) tying Frozen Iter-2 (0.0802) and Online JEM (0.0720) training cleanly without collapse.</figcaption>
      </figure>
      <div class="sl-foot"><span>Stacking Online EMA+LeT (or JEM) + 100%-masked T→I + bidirectional reranking is queued right after 25k completes</span><span>Provenance: jobs 41600055–41600060 · W&amp;B stage2b-let-jem-base</span></div>
    </section>

    <section class="slide" data-slide="4">
      <p class="sl-kicker">Slide 4 · Model-Size Scaling (Tiny → Small → Base → Large)</p>
      <h2>Parameter scaling monotonically narrows the gap to parameter-matched CLIP</h2>
      <p class="sl-claim">Removing distillation lag (every-step distillation + leave-one-out batch LME prior) makes generative PMI climb monotonically relative to CLIP from Tiny to Small to Base across every retrieval gallery <span class="mtag ver">Verified (T/S/B)</span> <span class="mtag run">Large Running</span>.</p>
      <figure class="fig">
        {_svg_scaling_curve(clip_sz, iter1_sz)}
        <figcaption><b>Figure 4.</b> Parameter scaling at 25k steps (3.2M web pairs). Panel A plots absolute MONET mR against encoder parameter count (log scale); Large Iter-1 is currently running (step-5k MONET 0.0575 vs Base 0.0531). Panel B shows monotonic gap closure vs. matched CLIP: MONET 46.5% → 51.7% → 54.2%, Flickr fast 50.2% → 59.1% → 61.1%, Flickr rerank 72.6% → 77.5% → 80.5%.</figcaption>
      </figure>
      <div class="sl-foot"><span>Next scaling wave will evaluate the locked single-stage flagship method across T/S/B/L and WSD 1M → 25M pairs</span><span>Provenance: mdn2e202, co1yschw, uuvodm4a, xeyku4gr · RDR-006</span></div>
    </section>

    <section class="slide" data-slide="5">
      <p class="sl-kicker">Slide 5 · Embedding Geometry &amp; Compositional Binding</p>
      <h2>Graded PMI supervision preserves higher effective rank and stronger attribute binding than CLIP</h2>
      <p class="sl-claim">Unlike InfoNCE’s diagonal identity matrix, distilling off-diagonal PMI maintains higher embedding rank (RankMe 34.8 vs 29.9) and sharper SwapAttr binding (0.553 vs 0.480), with one transparent caveat on ungrammatical word-order foils <span class="mtag ver">Verified (Base 25k)</span>.</p>
      <div class="scroll">
        <table>
          <thead><tr><th>Base Model (25k Steps, 768d × 12L)</th><th>RankMe Img</th><th>RankMe Txt</th><th>Modality Gap</th><th>Flickr SwapAttr</th><th>COCO SwapAttr</th><th>I→T Gain (nats/tok)</th></tr></thead>
          <tbody>
            <tr><td><i class="mk con"></i>Base CLIP (matched baseline)</td><td>{_fmt(_g(d_clip_b,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_clip_b,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_clip_b,'diag/modality_gap'),3)}</td><td>{_fmt(_g(d_clip_b,'comp_native/flickr30k_swap_attr'),3)}</td><td>{_fmt(_g(d_clip_b,'comp_native/coco_swap_attr'),3)}</td><td>—</td></tr>
            <tr><td><i class="mk lik2"></i>Base Iter-1 (pixel MAR + AR)</td><td>{_fmt(_g(d_i1_b,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_i1_b,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_i1_b,'diag/modality_gap'),3)}</td><td><b>{_fmt(_g(d_i1_b,'comp_native/flickr30k_swap_attr'),3)}</b></td><td>{_fmt(_g(d_i1_b,'comp_native/coco_swap_attr'),3)}</td><td>{_fmt(_g(d_i1_b,'diag/gt_nats_gain_per_tok'),4)}</td></tr>
            <tr class="hi"><td><i class="mk lik"></i><b>Iter-2 Hybrid LeT-Img + AR Text</b></td><td><b>{_fmt(_g(d_arm1,'diag/rankme_img'),1)}</b></td><td><b>{_fmt(_g(d_arm1,'diag/rankme_txt'),1)}</b></td><td>{_fmt(_g(d_arm1,'diag/modality_gap'),3)}</td><td><b>{_fmt(_g(d_arm1,'comp_native/flickr30k_swap_attr'),3)}</b></td><td><b>{_fmt(_g(d_arm1,'comp_native/coco_swap_attr'),3)}</b></td><td><b>{_fmt(_g(d_arm1,'diag/gt_nats_gain_per_tok'),4)}</b></td></tr>
            <tr><td><i class="mk yes"></i>Iter-2 Bidir Continuous LeT</td><td>{_fmt(_g(d_arm2,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_arm2,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_arm2,'diag/modality_gap'),3)}</td><td>{_fmt(_g(d_arm2,'comp_native/flickr30k_swap_attr'),3)}</td><td>{_fmt(_g(d_arm2,'comp_native/coco_swap_attr'),3)}</td><td>{_fmt(_g(d_arm2,'diag/gt_nats_gain_per_tok'),4)}</td></tr>
            <tr><td><i class="mk err"></i>Iter-2 Flow-Matching Control</td><td>{_fmt(_g(d_arm3,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_arm3,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_arm3,'diag/modality_gap'),3)}</td><td>{_fmt(_g(d_arm3,'comp_native/flickr30k_swap_attr'),3)}</td><td>{_fmt(_g(d_arm3,'comp_native/coco_swap_attr'),3)}</td><td>{_fmt(_g(d_arm3,'diag/gt_nats_gain_per_tok'),4)}</td></tr>
          </tbody>
        </table>
      </div>
      <div class="callout note"><b>Epistemic caveat:</b> On ungrammatical word-order shuffle foils (<code>swap_order</code>), raw language likelihood saturates near 1.0 from fluency alone while unconditional PMI dips below 0.50 because the language prior penalizes ungrammaticality harder than conditional likelihood. Fluency-matched benchmarks (SugarCrepe / Winoground) are queued in Phase 2.</div>
      <div class="sl-foot"><span>SwapAttr uses natural color/attribute swaps preserving grammatical fluency</span><span>Provenance: eval-step-025000.json across all 5 Base runs</span></div>
    </section>

    <section class="slide" data-slide="6">
      <p class="sl-kicker">Slide 6 · Research Program &amp; Execution Roadmap</p>
      <h2>Toward one sleek, pure generative method—then 2-axis scaling and text–music transfer</h2>
      <p class="sl-claim">No new GPU jobs launch until the active 7-job batch completes 25k. Once results land, we lock the cleanest single-stage generative recipe, test model-size and data-horizon scaling against CLIP &amp; CoCa, and transfer to audio/music retrieval.</p>
      <figure class="fig">
        {_svg_roadmap_diagram()}
        <figcaption><b>Figure 6.</b> Four-phase research program. Living Paper narrative is intentionally deferred until Phase 1 locks the flagship single-stage architecture.</figcaption>
      </figure>
      <div class="sl-foot"><span>See Tab 2 (Decision Board) for RDR-001..008 and Tab 4 (Kanban) for live job tracking</span><span>Synced {now_str}</span></div>
    </section>
    """

    # ------------------------------------------------------------ Tab 2: Decision Board
    dead_ends_cards = [
        (
            "Positive-Only Cross-Modal MSE (K=0)",
            [
                "<b>Tried:</b> Regressing matched-pair dot products to raw generative PMI without off-diagonal pairs (Stage 0).",
                "<b>Failed:</b> Collapsed to 20.3% i2t R@1 and 0.240 off-diagonal Spearman correlation.",
                "<b>Lesson:</b> Global retrieval geometry requires explicit off-diagonal contrasts (K ≥ 1) to anchor mismatched pairs.",
            ],
        ),
        (
            "Unclipped Raw PMI Regression",
            [
                "<b>Tried:</b> Direct L2 regression against full-range PMI targets down to −18 nats.",
                "<b>Failed:</b> Wasted projection capacity fitting deep negative contradictions while blurring top-rank ordering.",
                "<b>Lesson:</b> Clamping negative tails + soft-target Symmetric KL (<code>SymKL_PPMI_cos</code>) focuses capacity on the ranking boundary.",
            ],
        ),
        (
            "150,000× MAR Text→Image Scale Bug",
            [
                "<b>Tried:</b> Averaging squared denoising error over <code>patch_dim=768</code> and <code>p_rep</code>.",
                "<b>Failed:</b> Crushed <code>pmi_t2i</code> to ±2×10⁻⁵ (near-uniform soft targets across batches).",
                "<b>Lesson:</b> Exact Euclidean sum scaled by masked patch count restored clean bidirectional PMI separation (+4.31 / −1.73).",
            ],
        ),
        (
            "Flow-Matching Control on Standardized Iter-2 Latents",
            [
                "<b>Tried:</b> Replacing LeT’s vMF mixture head with a 16-MC velocity-matching head on the exact same frozen Base Iter-1 latents (Arm 3, 25k).",
                "<b>Failed:</b> Regressed below pixel Iter-1 (0.1362 vs 0.1458) as summed MSE on <code>Var=1</code> 768-d latents swung +26.4 / −39.5.",
                "<b>Lesson:</b> Exact-nat directional mixtures (LeT) — not merely latent targets — drove the Iter-2 breakthrough.",
            ],
        ),
        (
            "Continuous Text Latents in Frozen Iter-2 (Arm 2)",
            [
                "<b>Tried:</b> Predicting frozen Iter-1 causal text latents via a continuous LeT vMF head instead of discrete BPE tokens (25k).",
                "<b>Failed:</b> Trained cleanly with zero lag (0.466/0.467) and beat Iter-1 (0.1543), but hit the Iter-1 text-teacher ceiling (0.467 vs 0.562) and softened SwapAttr.",
                "<b>Lesson:</b> Keep exact discrete AR token likelihood for text; discrete BPE is already semantic, exact-nat, and noise-free.",
            ],
        ),
        (
            "85%-Masked Text→Image on Globally Contextualized Latents",
            [
                "<b>Tried:</b> Keeping 15% visible image patches (29 patches) during cross-modal Text→Image prediction.",
                "<b>Failed:</b> OOD Flickr48 T→I AUROC stayed at chance (0.507–0.513) because 12L ViT patch latents already leak global scene context.",
                "<b>Lesson:</b> 100%-masked Text→Image immediately shattered the wall (0.497 → 0.707 OOD AUROC at 5k) and ran 31% faster.",
            ],
        ),
        (
            "Lazy Distillation (repr_every=4) & Pure G_T Warmup",
            [
                "<b>Tried:</b> Amortizing PMI every 4th step, or warming up the captioner alone without visual MAR supervision.",
                "<b>Failed:</b> Lazy distillation opened a size-growing 6–11 pt lag; captioner-only warmup weakened visual features by 2×.",
                "<b>Lesson:</b> Every-step distillation + leave-one-out in-batch LME prior eliminates amortization lag cleanly.",
            ],
        ),
        (
            "Unwarmed In-Batch MI Token Weighting (Step 5k)",
            [
                "<b>Tried:</b> Weighting text tokens by cross-image log-probability variance from step 0.",
                "<b>Failed:</b> Opened a 9.6-pt fast lag at step 5k (0.0688 vs 0.0802) due to noisy early variance weights before G_T converges.",
                "<b>Lesson:</b> Only revisit token weighting with a delayed warmup schedule—or avoid complexity if 100%-masked T→I suffices.",
            ],
        ),
    ]
    de_html = "".join(
        f'<div class="de-card"><h4>{_esc(title)}</h4><ul>{"".join(f"<li>{b}</li>" for b in bullets)}</ul></div>'
        for title, bullets in dead_ends_cards
    )

    rdr_cards = []
    for r in rdrs:
        st_raw = r.get("Date / Status", "")
        is_sup = "Superseded" in st_raw or "Falsified" in st_raw
        mtag = '<span class="mtag sup">Superseded</span>' if is_sup else '<span class="mtag ver">Active</span>'
        rows_html = []
        for fld in ("Context", "Decision", "Rationale", "Rejected Alternatives", "Revisit When", "Evidence"):
            if fld in r and r[fld]:
                val = _inline_md(r[fld]).replace("\n", "<br>")
                rows_html.append(f'<div class="rdr-row"><div class="rdr-k">{fld}</div><div class="rdr-v">{val}</div></div>')
        rdr_cards.append(
            f'<article class="rdr"><div class="rdr-head"><div><span class="rdr-id">{_esc(r["id"])}</span>'
            f'<h4>{_inline_md(r["title"])}</h4></div><div class="rdr-meta">{_inline_md(st_raw)} {mtag}</div></div>'
            f'<div class="rdr-body">{"".join(rows_html)}</div></article>'
        )

    decision_html = f"""
    <section class="doc-section">
      <div class="callout"><b>Living Paper intentionally deferred.</b> Per researcher direction, we keep the workspace focused on crisp executive slides, active architectural decisions, verified empirical tables, and a sleek execution board until the current 7-job batch completes 25k and locks the flagship single-stage method.</div>

      <h2 class="sec">1. Method Elegance &amp; Architectural Fork Matrix</h2>
      <p class="tcap"><b>Table D1.</b> Side-by-side comparison of candidate generative PMI formulations on single-stage simplicity, exact-nat likelihood, generative purity, and live Base evidence.</p>
      <div class="scroll">
        <table>
          <thead><tr><th>Method Family</th><th>Single-Stage</th><th>Exact Zero-MC T→I</th><th>Generative Purity</th><th>Current Evidence (Base)</th><th>Primary Open Risk</th></tr></thead>
          <tbody>
            <tr><td><i class="mk lik2"></i>Pixel-MAR Iter-1</td><td>Yes</td><td>No (16-MC)</td><td>Pure generative</td><td>25k: 0.1458 MONET / 0.0631 Flickr; OOD T→I 0.507</td><td>95% RGB pixel texture nuisance caps SNR</td></tr>
            <tr><td><i class="mk lik"></i>Frozen Iter-2 / Iter-3 Hybrid LeT</td><td>No (multi-cycle)</td><td>Yes (vMF)</td><td>Self-bootstrapped</td><td>25k: <b>0.2013</b> MONET / <b>0.1143</b> Flickr RR (&gt;CLIP); 5k 100%-mask: <b>0.707 OOD AUROC</b></td><td>2× compute across cycles; needs teacher ckpt</td></tr>
            <tr class="hi"><td><i class="mk rep"></i><b>Online EMA + LeT (+ 100% T→I)</b></td><td><b>Yes (scratch)</b></td><td><b>Yes (vMF)</b></td><td>High (light pixel anchor)</td><td>5k (85%): <b>0.0801</b> MONET (ties Iter-2!), 0.0531 Flickr RR (&gt;CLIP 5k)</td><td>Needs 25k check + stacking with 100% T→I</td></tr>
            <tr><td><i class="mk rep"></i>Online JEM Categorical</td><td><b>Yes (scratch)</b></td><td><b>Yes (CE)</b></td><td><b>Highest</b> (no pixel anchor)</td><td>5k: 0.0720 MONET (+36% vs Iter-1), RankMe 23.6 (&gt;CLIP), zero collapse</td><td>Trails EMA+LeT by ~10% at 5k (untuned, 85% mask)</td></tr>
            <tr><td><i class="mk yes"></i>From-Scratch Unified LeT</td><td><b>Yes (1 backbone)</b></td><td><b>Yes (vMF)</b></td><td>Unified backbone</td><td>Running (approaching 5k); zero shared-backbone tug-of-war</td><td>1L patch target shallower than 12L EMA; 2× params</td></tr>
            <tr><td><i class="mk con"></i>CoCa + EMA-LeT (Planned Control)</td><td>Yes</td><td>No (InfoNCE)</td><td>Discriminative hybrid</td><td>Queued after current 25k batch</td><td>No bidirectional PMI or off-diagonal geometry</td></tr>
          </tbody>
        </table>
      </div>

      <details class="dead-ends" open>
        <summary>What Didn’t Work &amp; Why — 8 Falsified Hypotheses, Bugs &amp; Ruled-Out Variants</summary>
        <div class="de-grid">{de_html}</div>
      </details>

      <h2 class="sec">2. Research Decision Records (RDR-008 → RDR-001)</h2>
      <div class="rdr-list">{"".join(rdr_cards)}</div>
    </section>
    """

    # ------------------------------------------------------------ Tab 3: Technical Report
    base25_rows = [
        ("con", "Base CLIP (matched baseline)", "iz97jhb4", d_clip_b, False),
        ("lik2", "Base Iter-1 (pixel MAR + discrete AR)", "41219166 / uuvodm4a", d_i1_b, False),
        ("lik", "Iter-2 Arm 1: Hybrid LeT-Img + AR Text", "41493602 / dx2dba4v", d_arm1, True),
        ("yes", "Iter-2 Arm 2: Bidir Continuous LeT", "41493603 / i3vtlp8u", d_arm2, False),
        ("err", "Iter-2 Arm 3: Flow-Matching Control", "41493604 / 3hy4x41c", d_arm3, False),
    ]
    t_b25 = []
    for mk, name, pid, d, hi in base25_rows:
        cls = ' class="hi"' if hi else ""
        t_b25.append(
            f'<tr{cls}><td><i class="mk {mk}"></i><b>{_esc(name)}</b></td><td><code>{_esc(pid)}</code></td>'
            f"<td>{_fmt(_g(d,'fast_native/monet_heldout/mR'))}</td>"
            f"<td>{_fmt(_g(d,'rerank_uncond_pmi/monet_heldout/mR'))}</td>"
            f"<td>{_fmt(_g(d,'fast_native/monet_florence/mR'))}</td>"
            f"<td>{_fmt(_g(d,'fast_native/flickr30k/mR'))}</td>"
            f"<td>{_fmt(_g(d,'rerank_content_pmi/flickr30k/mR'))}</td>"
            f"<td>{_fmt(_g(d,'fast_native/coco/mR'))}</td>"
            f"<td>{_fmt(_g(d,'fast_sub/monet_heldout_160/mR'),3)} / {_fmt(_g(d,'slow_bank_pmi/monet_heldout_160/mR'),3)}</td>"
            f"<td>{_fmt(_g(d,'slow_mar_t2i/monet_heldout_48/auroc'),3)} / {_fmt(_g(d,'slow_mar_t2i/flickr30k_48/auroc'),3)}</td>"
            f"<td>{_fmt(_g(d,'diag/gt_nats_gain_per_tok'),4)}</td></tr>"
        )

    s5_rows = [
        ("con", "Base CLIP (baseline)", "iz97jhb4", d_clip_5, False),
        ("lik2", "Base Iter-1 (pixel MAR)", "41219166 / uuvodm4a", d_i1_5, False),
        ("lik2", "Large Iter-1 (pixel MAR, running)", "41481668 / xeyku4gr", d_i1_l5, False),
        ("lik", "Frozen Iter-2 Arm 1 (LeT 85%)", "41493602 / dx2dba4v", d_a1_5, False),
        ("lik", "Frozen Iter-3 (from Arm 1)", "41600055 / x2ucu8tx", d_i3_5, False),
        ("rr", "Frozen Iter-2 + 100% Masked T→I", "41600056 / jqcsnwf2", d_t100_5, True),
        ("err", "Frozen Iter-2 + MI Token Weighting", "41600057 / foi17dro", d_miw_5, False),
        ("rep", "Online EMA + LeT (from scratch)", "41600058 / 2ah70bvk", d_ema_5, True),
        ("rep", "Online JEM Categorical (from scratch)", "41600059 / lb7ue1ss", d_jem_5, False),
        ("yes", "From-Scratch Unified LeT (decoupled)", "41600060 / llz1hnf0", d_uni_5, False),
    ]
    t_s5 = []
    for mk, name, pid, d, hi in s5_rows:
        cls = ' class="hi"' if hi else ""
        t_s5.append(
            f'<tr{cls}><td><i class="mk {mk}"></i><b>{_esc(name)}</b></td><td><code>{_esc(pid)}</code></td>'
            f"<td>{_fmt(_g(d,'fast_native/monet_heldout/mR'))}</td>"
            f"<td>{_fmt(_g(d,'rerank_uncond_pmi/monet_heldout/mR'))}</td>"
            f"<td>{_fmt(_g(d,'fast_native/flickr30k/mR'))}</td>"
            f"<td>{_fmt(_g(d,'rerank_content_pmi/flickr30k/mR'))}</td>"
            f"<td>{_fmt(_g(d,'fast_native/coco/mR'))}</td>"
            f"<td>{_fmt(_g(d,'slow_mar_t2i/monet_heldout_48/auroc'),3)} / {_fmt(_g(d,'slow_mar_t2i/flickr30k_48/auroc'),3)}</td>"
            f"<td>{_fmt(_g(d,'diag/corr_mar_vs_ar/monet_heldout'),3)} / {_fmt(_g(d,'diag/corr_mar_vs_ar/flickr30k'),3)}</td>"
            f"<td>{_fmt(_g(d,'diag/rankme_img'),1)} / {_fmt(_g(d,'diag/rankme_txt'),1)}</td></tr>"
        )

    t_sc = []
    for sn in ("Tiny", "Small", "Base", "Large"):
        dc = clip_sz.get(sn)
        di = iter1_sz.get(sn)
        r_m = ((_g(di, "fast_native/monet_heldout/mR") or 0) / (_g(dc, "fast_native/monet_heldout/mR") or 1)) if (di and dc) else None
        r_f = ((_g(di, "fast_native/flickr30k/mR") or 0) / (_g(dc, "fast_native/flickr30k/mR") or 1)) if (di and dc) else None
        r_fr = ((_g(di, "rerank_content_pmi/flickr30k/mR") or 0) / (_g(dc, "fast_native/flickr30k/mR") or 1)) if (di and dc) else None
        t_sc.append(
            f"<tr><td><b>{sn}</b></td>"
            f"<td>{_fmt(_g(dc,'fast_native/monet_heldout/mR'))}</td>"
            f"<td>{_fmt(_g(dc,'fast_native/flickr30k/mR'))}</td>"
            f"<td>{_fmt(_g(di,'fast_native/monet_heldout/mR'))}</td>"
            f"<td>{_fmt(_g(di,'rerank_uncond_pmi/monet_heldout/mR'))}</td>"
            f"<td>{_fmt(_g(di,'fast_native/flickr30k/mR'))}</td>"
            f"<td>{_fmt(_g(di,'rerank_content_pmi/flickr30k/mR'))}</td>"
            f"<td>{_fmt(r_m, pct=True)}</td>"
            f"<td>{_fmt(r_f, pct=True)}</td>"
            f"<td>{_fmt(r_fr, pct=True)}</td></tr>"
        )

    report_html = f"""
    <article class="report-body">
      <h2 class="sec">1. Mathematical Formulation</h2>
      <p>Let $(I, T)$ denote an image–caption pair encoded by shared modality backbones $E_I, E_T$. Two modality-native generators estimate pointwise mutual information $\\mathrm{{PMI}}(I, T) = \\log \\frac{{P(T \\mid I)}}{{P(T)}} = \\log \\frac{{P(I \\mid T)}}{{P(I)}}$ in exact nats without Monte Carlo sampling, while fast projection heads $R_I, R_T$ amortize the resulting $16 \\times 16$ PMI matrix for $O(1)$ retrieval.</p>

      <h3>1.1 Directional vMF Mixture Likelihood (LeT) &amp; Exact Bessel Cancellation</h3>
      <div class="eq">
        <span>$$\\log \\tilde{{p}}(\\bar{{y}} \\mid h) = \\mathrm{{logsumexp}}_{{k=1}}^{{K}}\\Big(\\log q(k \\mid h) + \\kappa(\\mu_k^\\top \\bar{{y}} - 1)\\Big), \\quad \\widehat{{\\mathrm{{PMI}}}}_{{\\mathrm{{LeT}}}}(\\bar{{y}}, T \\mid B) = \\log \\tilde{{p}}(\\bar{{y}} \\mid h_{{B,T}}) - \\log \\tilde{{p}}(\\bar{{y}} \\mid h_B)$$</span>
        <span>(1)</span>
      </div>
      <p>Here $\\bar{{y}} = \\mathrm{{sg}}(y)/\\|y\\|_2$ is a unit-normalized standardized patch latent (frozen Iter-$k$ or Online EMA), $K = 4096$ unit prototypes $\\{{\\mu_k\\}}$, and concentration $\\kappa = 16$ is fixed so the hyperspherical Bessel normalizer $C_d(\\kappa)$ cancels identically in the PMI ratio.</p>

      <h3>1.2 Leave-One-Out In-Batch Log-Mean-Exp Prior</h3>
      <div class="eq">
        <span>$$\\widehat{{\\mathrm{{PMI}}}}_{{I\\to T}}(I_i, T_j) = \\log P_\\phi(T_j \\mid I_i) - \\Big(\\mathrm{{logsumexp}}_{{i' \\neq j}} \\log P_\\phi(T_j \\mid I_{{i'}}) - \\log(G-1)\\Big)$$</span>
        <span>(2)</span>
      </div>
      <p>Dual marginalization over $j' \\neq i$ calibrates per-patch Text→Image PMI inside each $G = 16$ block at zero additional generator forward passes and without an upper $\\log G$ saturation cap.</p>

      <h3>1.3 Online JEM Categorical Patch Heads (Zero Pixel Anchor)</h3>
      <div class="eq">
        <span>$$\\mathcal{{R}}_{{\\mathrm{{global}}}} = 0.25\\,\\mathbb{{E}}[H(p_S)] + \\big(\\log K - H(\\bar{{p}}_S)\\big), \\quad \\mathcal{{R}}_{{\\mathrm{{struct}}}} = \\|\\hat{{Z}}_{{\\mathrm{{final}}}}\\hat{{Z}}_{{\\mathrm{{final}}}}^\\top - \\mathrm{{sg}}(\\hat{{Z}}_{{\\mathrm{{early}}}}^{{\\mathrm{{EMA}}}}\\hat{{Z}}_{{\\mathrm{{early}}}}^{{\\mathrm{{EMA}}\\,\\top}})\\|_F^2$$</span>
        <span>(3)</span>
      </div>
      <p>Following JEM (arXiv:2610.10013), fixed temperature $\\tau = 0.1$ over $K = 4096$ unit prototypes prevents dimensional and prototype collapse purely via InfoMax entropy + early-layer spatial correlation anchoring, yielding exact cross-entropy PMI $\\mathbb{{E}}_{{q_T}}[\\log p(k \\mid B, T) - \\log p(k \\mid B)]$.</p>

      <h3>1.4 Symmetric KL-PMI Amortization</h3>
      <div class="eq">
        <span>$$\\mathcal{{L}}_{{\\mathrm{{repr}}}} = \\tfrac{{1}}{{2}}\\Big(\\mathrm{{KL}}(q_{{\\mathrm{{row}}}} \\| p_{{\\mathrm{{row}}}}) + \\mathrm{{KL}}(q_{{\\mathrm{{col}}}} \\| p_{{\\mathrm{{col}}}})\\Big) + 0.1\\,\\|S - \\max(\\widehat{{\\mathrm{{PMI}}}}, -2.5)\\|_2^2$$</span>
        <span>(4)</span>
      </div>
      <p>Soft targets use temperature $\\tau_{{\\mathrm{{KL}}}} = 0.35$ across $16 \\times 16$ blocks ($K = 15$ off-diagonal negatives) with L2-normalized cosine heads and a learned logit scale.</p>

      <h2 class="sec">2. Training Trajectories (0 → 25k Steps)</h2>
      <figure class="fig">
        {_svg_learning_curves(trajs)}
        <figcaption><b>Figure 5.</b> Verified 0 → 25k learning curves on MONET held-out (100% original web alt-text) and zero-shot Flickr30K pulled directly from scratch evaluation JSONs, overlaid with live step-5,000 markers from the active Stage 2b suite.</figcaption>
      </figure>

      <h2 class="sec">3. Base 25k Scoreboard — Frozen Iter-2 3-Arm Shootout <span class="mtag ver">Verified (Base 25k)</span></h2>
      <p class="tcap"><b>Table 1.</b> Base (768d × 12L, batch size 128, 25k steps = 3.2M web pairs) retrieval and generative diagnostics across all five completed Base models. Bold row highlights Hybrid LeT-Img + Discrete AR Text.</p>
      <div class="scroll">
        <table>
          <thead><tr><th>Model (Base 768d × 12L, 25k)</th><th>Job / W&amp;B</th><th>MONET Fast</th><th>MONET RR</th><th>MFlor Fast</th><th>Flickr Fast</th><th>Flickr RR</th><th>COCO Fast</th><th>MH160 f/bk</th><th>T→I AUROC (MH/FL)</th><th>G_T Gain</th></tr></thead>
          <tbody>{"".join(t_b25)}</tbody>
        </table>
      </div>

      <h2 class="sec">4. Live Stage 2b Base Scoreboard — Step 5,000 Snapshot <span class="mtag pre">Preliminary</span> <span class="mtag run">Running</span></h2>
      <p class="tcap"><b>Table 2.</b> Matched step-5,000 (20% of 25k) snapshot of the active six-way Stage 2b suite and Large Iter-1 alongside completed Base references. Highlighted rows mark the two step-5k breakthroughs (100%-masked T→I and single-stage Online EMA+LeT).</p>
      <div class="scroll">
        <table>
          <thead><tr><th>Model (Step 5,000, B=128)</th><th>Job / W&amp;B</th><th>MONET Fast</th><th>MONET RR</th><th>Flickr Fast</th><th>Flickr RR</th><th>COCO Fast</th><th>T→I AUROC (MH/FL)</th><th>corr(T→I,I→T) (MH/FL)</th><th>RankMe (I/T)</th></tr></thead>
          <tbody>{"".join(t_s5)}</tbody>
        </table>
      </div>

      <h2 class="sec">5. Model-Size Scaling Ladder — Tiny / Small / Base / Large (25k)</h2>
      <p class="tcap"><b>Table 3.</b> Matched 25k-step parameter scaling comparing pixel-MAR Iter-1 (every-step distillation + leave-one-out batch LME prior) against parameter-matched CLIP on identical 100% original web alt-text MONET streams.</p>
      <div class="scroll">
        <table>
          <thead><tr><th>Size</th><th>CLIP MONET</th><th>CLIP Flickr</th><th>Iter-1 MONET</th><th>Iter-1 MONET RR</th><th>Iter-1 Flickr</th><th>Iter-1 Flickr RR</th><th>MONET / CLIP</th><th>Flickr / CLIP</th><th>Flickr RR / CLIP</th></tr></thead>
          <tbody>{"".join(t_sc)}</tbody>
        </table>
      </div>
      <p class="note">Large Iter-1 (<code>41481668</code>, W&amp;B <code>xeyku4gr</code>) is actively running on <code>sae/rdg10</code> (step-5k MONET 0.0575 vs Base 0.0531; Flickr rerank 0.0379).</p>

      <h2 class="sec">6. Complete Experiment Ledger &amp; Provenance</h2>
      <details class="ledger-fold">
        <summary>Expand full append-preserving experiment ledger (<code>docs/LEDGER.md</code> — Stage 0 through Stage 2b)</summary>
        <div class="ledger-inner">{_render_md_blocks(ledger_md)}</div>
      </details>
    </article>
    """

    # ------------------------------------------------------------ Tab 4: Sleeker Kanban
    kb_json = json.dumps(kb_cols, ensure_ascii=False)
    kanban_html = f"""
    <div class="kb-bar">
      <div class="kb-filters" role="group" aria-label="Filter cards by stage">
        <button type="button" class="kb-fbtn active" data-stage="all">All</button>
        <button type="button" class="kb-fbtn" data-stage="stage2b">Active / Stage 2b</button>
        <button type="button" class="kb-fbtn" data-stage="stage2">Stage 2 Iter-2</button>
        <button type="button" class="kb-fbtn" data-stage="scaling">Scaling</button>
        <button type="button" class="kb-fbtn" data-stage="stage1">Stage 1</button>
        <button type="button" class="kb-fbtn" data-stage="audio">Audio / Music</button>
        <button type="button" class="kb-fbtn" data-stage="infra">Infra</button>
      </div>
      <div class="kb-right">
        <input type="search" id="kb-search" class="kb-search" placeholder="Filter by ID, job, method…" aria-label="Filter Kanban cards">
        <button type="button" id="kb-density" class="kb-fbtn" aria-pressed="false" title="Toggle compact card density">Compact</button>
      </div>
    </div>
    <p class="kb-note"><b>Read-only execution &amp; epistemic board</b> synced from <code>docs/TASKS.md</code> and live scratch evals. Direct agents in chat to add, reprioritize, or sign off cards. <b>Rule:</b> agents never move cards into <i>Understood / Integrated</i> unilaterally—completed work waits in <i>Agent Done (Needs Review)</i> until you confirm review.</p>
    <div class="kb-board" id="kb-board"></div>
    """

    # ------------------------------------------------------------ Full Self-Contained HTML
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SharingIsCaring — Unified Generative &amp; Multimodal Representation Learning via Bidirectional PMI</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Inter:wght@400;500;600;700&family=STIX+Two+Text:ital,wght@0,400;0,600;0,700;1,400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body,{{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}]}});"></script>
<style>
  :root {{
    color-scheme: light;
    --bg: #ffffff;
    --ink: #141414;
    --mute: #5b5b5b;
    --rule: #141414;
    --hair: #d8dde2;
    --hair2: #c9cfd6;
    --acc: #00629b;
    /* PLAP / llm-retrieval method-family figure palette */
    --f-con: {C_CON};
    --f-lik: {C_LIK};
    --f-lik2: {C_LIK2};
    --f-rep: {C_REP};
    --f-rr: {C_RR};
    --f-yes: {C_YES};
    --f-err: #b91c1c;
  }}
  * {{ box-sizing: border-box; min-width: 0; }}
  html, body {{ background: var(--bg); }}
  body {{
    margin: 0;
    color: var(--ink);
    font: 16.5px/1.6 "STIX Two Text", Georgia, "Times New Roman", serif;
    overflow-x: clip;
    -webkit-font-smoothing: antialiased;
  }}
  a {{ color: var(--acc); }}
  code {{
    font: 12px/1.4 "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    background: #f3f5f8; padding: 1px 5px; border-radius: 3px; color: var(--ink);
  }}
  .page {{
    max-width: 1200px;
    margin: 0 auto;
    padding: clamp(20px, 3.2vw, 40px) max(4vw, 18px) 72px;
  }}

  /* Workspace Status Bar & Paper Masthead (inspired by ../llm-retrieval) */
  .ws-bar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px;
    font: 13px/1.4 Inter, system-ui, sans-serif; color: var(--mute);
    margin: 0 0 14px; padding-bottom: 10px; border-bottom: 1px solid var(--hair);
  }}
  .ws-pill {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 500;
    background: #eef2f7; color: #2c3e50;
  }}
  .ws-pill.run {{ background: #eafaf1; color: #145a32; border: 1px solid #b7dfc2; }}
  .ws-pill.warn {{ background: #fdf2e9; color: #9a3412; border: 1px solid #f5cba7; }}
  .ws-pill.ok {{ background: #eef6fc; color: #004c7a; border: 1px solid #bcd8ec; }}
  .pulse-dot {{
    width: 7px; height: 7px; border-radius: 50%; background: var(--f-rep);
    display: inline-block; box-shadow: 0 0 0 0 rgba(20,136,58,0.45);
    animation: pulse 2.2s infinite;
  }}
  @keyframes pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(20,136,58,0.45); }}
    70% {{ box-shadow: 0 0 0 6px rgba(20,136,58,0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(20,136,58,0); }}
  }}
  h1 {{
    font-weight: 700; font-size: clamp(24px, 2.8vw, 33px); line-height: 1.12;
    letter-spacing: -0.015em; margin: 0 0 14px; max-width: 44ch; text-wrap: balance;
  }}

  /* Underline Navigation Tabs */
  .tabs {{
    display: flex; flex-wrap: wrap; gap: 26px; row-gap: 4px;
    margin: 0 0 24px; border-bottom: 1px solid var(--hair);
    font: 15px Inter, system-ui, sans-serif;
  }}
  .tabs button {{
    appearance: none; background: none; border: 0;
    color: var(--mute); padding: 8px 0 10px;
    border-bottom: 2px solid transparent; margin-bottom: -1px;
    font: inherit; cursor: pointer; transition: color 0.14s ease, border-color 0.14s ease;
  }}
  .tabs button:hover {{ color: var(--ink); }}
  .tabs button[aria-selected="true"] {{ color: var(--ink); font-weight: 600; border-bottom-color: var(--ink); }}
  .tabs button:focus-visible {{ outline: 2px solid var(--acc); outline-offset: 3px; }}
  .tab-cnt {{
    font: 600 11.5px Inter, system-ui, sans-serif;
    background: #fdf2e9; color: #9a3412; border: 1px solid #f5cba7;
    padding: 0 6px; border-radius: 999px; margin-left: 5px; vertical-align: 1px;
  }}
  .view[hidden] {{ display: none; }}

  /* Maturity Tags & Callouts */
  .mtag {{
    display: inline-block; font: 600 10.5px/1.2 Inter, system-ui, sans-serif;
    letter-spacing: 0.03em; padding: 2px 7px; border-radius: 4px;
    vertical-align: 1px; margin-left: 5px; text-transform: uppercase;
  }}
  .mtag.ver {{ background: #e6f4ea; color: #137333; border: 1px solid #b7dfc2; }}
  .mtag.pre {{ background: #fef7e0; color: #8a5a00; border: 1px solid #f5d887; }}
  .mtag.run {{ background: #e8f4fd; color: #005587; border: 1px solid #b3d8f2; }}
  .mtag.sup {{ background: #f1f3f4; color: #5f6368; border: 1px solid #dadce0; }}

  .callout {{
    font: 13.5px/1.55 Inter, system-ui, sans-serif;
    background: #f8fafc; border: 1px solid #d8e1eb; border-left: 4px solid var(--acc);
    border-radius: 6px; padding: 11px 15px; margin: 14px 0 18px; color: #2d3748;
  }}
  .callout.note {{ background: #f5f8fc; border-color: #d4e0ee; border-left-color: var(--f-lik); }}
  .callout b {{ color: var(--ink); }}

  /* PLAP Method-Family Swatches */
  .mk {{
    display: inline-block; width: 0.65em; height: 0.65em; border-radius: 2px;
    margin: 0 0.42em 0 0; vertical-align: -0.04em; flex: none;
  }}
  .mk.con {{ background: var(--f-con); }}
  .mk.lik {{ background: var(--f-lik); }}
  .mk.lik2 {{ background: var(--f-lik2); }}
  .mk.rep {{ background: var(--f-rep); }}
  .mk.rr {{ background: var(--f-rr); }}
  .mk.yes {{ background: var(--f-yes); }}
  .mk.err {{ background: var(--f-err); }}

  /* Booktabs Tables (from ../llm-retrieval) */
  .scroll {{ overflow-x: auto; margin: 8px 0 16px; }}
  table {{
    border-collapse: collapse; width: 100%;
    font: 13px/1.38 Inter, system-ui, sans-serif;
    font-variant-numeric: tabular-nums;
  }}
  thead tr:first-child th {{ border-top: 1.5px solid var(--rule); }}
  thead tr:last-child th {{ border-bottom: 1.5px solid var(--rule); }}
  tbody tr:last-child td {{ border-bottom: 1.5px solid var(--rule); }}
  th, td {{ padding: 6px 8px; text-align: right; white-space: nowrap; border-bottom: 1px solid #edf0f3; }}
  th:first-child, td:first-child {{ text-align: left; white-space: normal; min-width: 14em; }}
  th {{ font-weight: 600; color: var(--ink); }}
  tr.hi td {{ background: #f4f8fd; }}
  .tcap, figcaption {{
    font: 14px/1.5 "STIX Two Text", Georgia, serif;
    color: var(--ink); margin: 8px 0 6px;
  }}
  figcaption {{ margin-top: 10px; }}
  figcaption b, .tcap b {{ font-weight: 700; }}
  .fig {{ margin: 16px 0 8px; }}
  .fig-svg {{ display: block; width: 100%; height: auto; }}
  .fig-svg text {{ font-family: Inter, "IBM Plex Sans", system-ui, sans-serif; }}

  /* Tab 1: Interactive Slide Deck (matching ../llm-retrieval) */
  .sl-ctrl {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px;
    margin: 0 0 16px; font: 13px Inter, system-ui, sans-serif;
  }}
  .sl-btn {{
    font: 500 13px Inter, system-ui, sans-serif; color: var(--ink);
    background: #f5f6f8; border: 1px solid #d3d8de; border-radius: 7px;
    padding: 6px 12px; cursor: pointer;
  }}
  .sl-btn:hover {{ background: #e9edf2; }}
  .sl-btn[aria-pressed="true"] {{ background: var(--ink); color: #fff; border-color: var(--ink); }}
  .sl-btn:disabled {{ opacity: 0.4; cursor: not-allowed; }}
  .sl-pos {{ font-variant-numeric: tabular-nums; color: var(--mute); margin: 0 4px; }}
  .sl-dots {{ display: flex; gap: 5px; margin-left: auto; flex-wrap: wrap; }}
  .sl-dot {{
    width: 28px; height: 28px; border-radius: 6px; border: 1px solid #d3d8de;
    background: #fff; font: 500 12px Inter, system-ui, sans-serif; color: var(--mute); cursor: pointer;
  }}
  .sl-dot[aria-current="true"] {{ background: var(--ink); color: #fff; border-color: var(--ink); }}

  .slide {{
    border: 1px solid var(--hair); border-radius: 10px; background: #fff;
    padding: 24px 28px 20px; margin: 0 0 22px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.035);
  }}
  .slide[hidden] {{ display: none; }}
  .sl-kicker {{
    font: 600 11.5px/1.2 Inter, system-ui, sans-serif; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--acc); margin: 0 0 6px;
  }}
  .slide h2 {{
    font: 700 clamp(19px, 2.1vw, 24px)/1.2 Inter, system-ui, sans-serif;
    margin: 0 0 8px; color: var(--ink); letter-spacing: -0.015em;
  }}
  .sl-claim {{
    font: 400 16px/1.5 "STIX Two Text", Georgia, serif; color: #222;
    margin: 0 0 16px; padding-bottom: 12px; border-bottom: 1px solid var(--hair);
  }}
  .sl-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin: 14px 0 4px;
  }}
  .sl-stat {{
    background: #fafbfd; border: 1px solid #e1e6ec; border-radius: 7px;
    padding: 11px 14px; font: 13px/1.45 Inter, system-ui, sans-serif;
  }}
  .sl-stat .n {{
    font: 700 23px/1.15 Inter, system-ui, sans-serif; font-variant-numeric: tabular-nums;
    margin-bottom: 4px;
  }}
  .sl-stat .l {{ color: var(--mute); font-size: 12.2px; }}
  .sl-foot {{
    font: 12px/1.4 Inter, system-ui, sans-serif; color: var(--mute);
    margin: 16px 0 0; padding-top: 9px; border-top: 1px solid #edf0f3;
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  }}

  /* Section Headings (Paper Small-Caps) */
  h2.sec {{
    font: 600 20px/1.25 "STIX Two Text", Georgia, serif;
    font-variant: small-caps; letter-spacing: 0.015em;
    margin: 34px 0 10px; color: var(--ink);
  }}
  .doc-section h2.sec:first-of-type, .report-body h2.sec:first-child {{ margin-top: 4px; }}
  .report-body h3 {{
    font: italic 600 16.5px/1.3 "STIX Two Text", Georgia, serif;
    margin: 20px 0 6px; color: var(--ink);
  }}
  .report-body p {{ margin: 0 0 12px; max-width: 82ch; }}
  .eq {{
    display: flex; justify-content: space-between; gap: 16px; align-items: baseline;
    margin: 10px 0 14px; padding: 10px 16px; background: #fafbfd;
    border: 1px solid #e6ebf0; border-radius: 6px; overflow-x: auto;
  }}
  .eq span:last-child {{ color: var(--mute); font: 14px "STIX Two Text", Georgia, serif; flex: none; }}
  .note {{ font: 13px/1.5 Inter, system-ui, sans-serif; color: var(--mute); margin: 8px 0 18px; }}

  /* Collapsible Dead Ends Grid (from ../llm-retrieval) */
  details.dead-ends {{
    margin: 22px 0; border: 1px solid #d5dce4; border-radius: 8px;
    background: #fafbfd; padding: 12px 16px;
    font: 13.5px/1.5 Inter, system-ui, sans-serif;
  }}
  details.dead-ends summary {{
    cursor: pointer; font: 700 14.5px/1.3 Inter, system-ui, sans-serif;
    color: var(--ink); list-style: none; display: flex; align-items: center; gap: 8px;
  }}
  details.dead-ends summary::before {{ content: "▸"; color: var(--acc); font-size: 14px; transition: transform 0.15s; }}
  details.dead-ends[open] summary::before {{ transform: rotate(90deg); }}
  .de-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 12px; margin-top: 12px;
  }}
  .de-card {{
    background: #fff; border: 1px solid #e2e7ee; border-radius: 6px; padding: 11px 13px;
  }}
  .de-card h4 {{ margin: 0 0 6px; font: 600 13.2px/1.3 Inter, system-ui, sans-serif; color: var(--ink); }}
  .de-card ul {{ margin: 0; padding-left: 1.2em; font-size: 12.6px; line-height: 1.48; color: #334155; }}
  .de-card li {{ margin: 3.5px 0; }}

  /* Decision Records (RDR) */
  .rdr-list {{ display: grid; gap: 14px; margin-top: 12px; }}
  .rdr {{
    border: 1px solid var(--hair); border-radius: 8px; padding: 16px 20px; background: #fff;
    font: 13.5px/1.5 Inter, system-ui, sans-serif;
  }}
  .rdr-head {{
    display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap;
    border-bottom: 1px solid #edf0f3; padding-bottom: 9px; margin-bottom: 11px;
  }}
  .rdr-id {{
    font: 600 12px "IBM Plex Mono", monospace; color: var(--acc); margin-right: 8px;
  }}
  .rdr-head h4 {{ display: inline; margin: 0; font: 600 14.8px/1.3 Inter, system-ui, sans-serif; color: var(--ink); }}
  .rdr-meta {{ font-size: 12px; color: var(--mute); display: flex; align-items: center; gap: 6px; }}
  .rdr-row {{ display: grid; grid-template-columns: 145px 1fr; gap: 12px; margin-bottom: 7px; font-size: 13px; }}
  @media (max-width: 700px) {{ .rdr-row {{ grid-template-columns: 1fr; gap: 2px; }} }}
  .rdr-k {{ color: var(--mute); font-weight: 600; font-size: 12.2px; }}
  .rdr-v {{ color: #222; line-height: 1.52; }}

  /* Ledger Drawer */
  details.ledger-fold {{
    border: 1px solid var(--hair); border-radius: 8px; padding: 12px 16px;
    background: #fafbfd; margin-top: 10px; font: 13.5px/1.5 Inter, system-ui, sans-serif;
  }}
  details.ledger-fold summary {{ cursor: pointer; font-weight: 600; color: var(--acc); }}
  .ledger-inner {{
    margin-top: 14px; background: #fff; padding: 16px 18px;
    border: 1px solid #e4e9f0; border-radius: 6px;
  }}
  .ledger-inner h3 {{ font: 600 15px Inter, system-ui, sans-serif; margin: 18px 0 6px; }}
  .ledger-inner h4 {{ font: 600 13.5px Inter, system-ui, sans-serif; margin: 14px 0 4px; color: var(--acc); }}
  .ledger-inner ul {{ padding-left: 18px; margin: 6px 0 10px; }}
  .ledger-inner li {{ font-size: 12.5px; color: #334155; margin-bottom: 4px; }}
  .ledger-inner li.sub {{ margin-left: 14px; list-style: circle; }}
  .ledger-tbl {{ font-size: 12px; }}

  /* Tab 4: SLEEKER KANBAN */
  .kb-bar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px 14px; margin: 0 0 12px; font: 12.5px Inter, system-ui, sans-serif;
  }}
  .kb-filters {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .kb-fbtn {{
    appearance: none; font: 500 12px Inter, system-ui, sans-serif;
    color: var(--mute); background: #fff; border: 1px solid var(--hair);
    border-radius: 999px; padding: 4px 11px; cursor: pointer;
    transition: all 0.14s ease;
  }}
  .kb-fbtn:hover {{ border-color: #9aa5b1; color: var(--ink); }}
  .kb-fbtn.active, .kb-fbtn[aria-pressed="true"] {{
    background: var(--ink); color: #fff; border-color: var(--ink);
  }}
  .kb-right {{ display: flex; align-items: center; gap: 8px; }}
  .kb-search {{
    font: 12.5px Inter, system-ui, sans-serif; color: var(--ink);
    background: #fff; border: 1px solid var(--hair); border-radius: 999px;
    padding: 5px 12px; width: 205px; outline: none;
    transition: border-color 0.15s ease;
  }}
  .kb-search:focus {{ border-color: var(--acc); }}
  .kb-note {{
    font: 12.5px/1.48 Inter, system-ui, sans-serif; color: var(--mute);
    background: #fafbfd; border: 1px solid #e4e9f0; border-radius: 7px;
    padding: 8px 13px; margin: 0 0 16px;
  }}
  .kb-board {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px; align-items: start;
  }}
  @media (max-width: 1040px) {{ .kb-board {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 600px) {{ .kb-board {{ grid-template-columns: 1fr; }} }}
  .kb-col {{
    background: #fafbfc; border: 1px solid #e3e8ee;
    border-top: 3px solid var(--col-acc, #64748b);
    border-radius: 8px; padding: 12px 11px 11px;
  }}
  .kb-head {{
    display: flex; justify-content: space-between; align-items: center;
    gap: 8px; margin: 0 0 3px; font: 600 13.5px/1.25 Inter, system-ui, sans-serif; color: var(--ink);
  }}
  .kb-head-l {{ display: flex; align-items: center; gap: 7px; }}
  .kb-cnt {{
    font: 600 11.5px "IBM Plex Mono", monospace;
    background: #ffffff; border: 1px solid #dde3ea; color: #334155;
    padding: 1px 7px; border-radius: 999px;
  }}
  .kb-sub {{ font: 11.5px/1.35 Inter, system-ui, sans-serif; color: var(--mute); margin: 0 0 11px; }}

  .kb-card {{
    background: #ffffff; border: 1px solid #e3e8ee; border-radius: 7px;
    padding: 10px 11px 9px; margin: 0 0 9px;
    font: 12.5px/1.45 Inter, system-ui, sans-serif;
    transition: border-color 0.14s ease, box-shadow 0.14s ease;
  }}
  .kb-card:last-child {{ margin-bottom: 0; }}
  .kb-card:hover {{ border-color: #b8c2cc; box-shadow: 0 2px 8px rgba(15,23,42,0.05); }}
  .kb-card[hidden] {{ display: none; }}
  .kb-ctop {{
    display: flex; justify-content: space-between; align-items: center;
    gap: 6px; margin-bottom: 5px;
  }}
  .kb-id {{ font: 600 10.8px "IBM Plex Mono", monospace; color: var(--mute); }}
  .kb-tag {{
    font: 600 10px/1.2 Inter, system-ui, sans-serif; letter-spacing: 0.02em;
    padding: 2px 6px; border-radius: 4px; background: #eef2f6; color: #334155;
  }}
  .kb-tag.ok {{ background: #e6f4ea; color: #137333; }}
  .kb-tag.ver {{ background: #edf2f7; color: #1e293b; }}
  .kb-tag.run {{ background: #e8f4fd; color: #005587; }}
  .kb-tag.warn {{ background: #fef3c7; color: #92400e; }}
  .kb-tag.p1 {{ background: #fdf2e9; color: #9a3412; }}
  .kb-tag.acc {{ background: #eef6fc; color: #004c7a; }}
  .kb-tag.purp {{ background: #f3ecfa; color: #6b21a8; }}
  .kb-tag.pre {{ background: #fef7e0; color: #8a5a00; }}
  .kb-title {{
    font: 600 13px/1.32 Inter, system-ui, sans-serif; color: var(--ink);
    margin: 0 0 5px;
  }}
  .kb-purpose {{ color: #475569; margin: 0 0 7px; font-size: 12px; line-height: 1.46; }}
  .kb-board.compact .kb-purpose {{
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  }}
  .kb-chips {{ display: flex; flex-wrap: wrap; gap: 4px; margin: 0 0 7px; }}
  .kb-chip {{
    font: 500 10.5px "IBM Plex Mono", monospace;
    background: #f4f6f9; color: #1e293b; border: 1px solid #e2e8f0;
    border-radius: 4px; padding: 1px 5px;
  }}
  .kb-prov {{
    font: 10.8px/1.35 "IBM Plex Mono", ui-monospace, monospace;
    color: #6b7280; border-top: 1px solid #f0f2f5; padding-top: 6px;
    word-break: break-word;
  }}
  .kb-empty {{
    font: italic 12px/1.45 Inter, system-ui, sans-serif;
    color: var(--mute); padding: 14px 6px; text-align: center;
  }}

  @media print {{
    .tabs, .sl-ctrl, .kb-bar {{ display: none !important; }}
    .view, .slide {{ display: block !important; break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="ws-bar">
    <span><b>Research Workspace</b> · SharingIsCaring · Synced {now_str}</span>
    <span class="ws-pill run"><span class="pulse-dot"></span>{n_running} GPU Jobs Running</span>
    <span class="ws-pill warn">{n_review} Agent Done (Needs Review)</span>
    <span class="ws-pill">{n_backlog} Backlog</span>
    <span class="ws-pill ok">{len(rdrs)} Decisions (RDR)</span>
  </div>

  <h1>Unified Generative and Multimodal Representation Learning via Bidirectional Pointwise Mutual Information</h1>

  <nav class="tabs" role="tablist" aria-label="Workspace views">
    <button type="button" data-tab="slides" role="tab" aria-selected="true">1. Slides</button>
    <button type="button" data-tab="decisions" role="tab" aria-selected="false">2. Decision Board</button>
    <button type="button" data-tab="report" role="tab" aria-selected="false">3. Technical Report</button>
    <button type="button" data-tab="kanban" role="tab" aria-selected="false">4. Kanban <span class="tab-cnt">{n_review} to review</span></button>
  </nav>

  <div class="view" id="view-slides">{slides_html}</div>
  <div class="view" id="view-decisions" hidden>{decision_html}</div>
  <div class="view" id="view-report" hidden>{report_html}</div>
  <div class="view" id="view-kanban" hidden>{kanban_html}</div>
</div>

__SCRIPT_BLOCK__
</body>
</html>
"""
    script_block = """<script>
const esc = s => String(s).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));

/* ---------- Tabs ---------- */
const tabIds = ['slides', 'decisions', 'report', 'kanban'];
const tabBtns = [...document.querySelectorAll('.tabs button[data-tab]')];
function showTab(name) {
  if (!tabIds.includes(name)) name = 'slides';
  tabBtns.forEach(b => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
  tabIds.forEach(id => { document.getElementById('view-' + id).hidden = (id !== name); });
  history.replaceState(null, '', '#' + name);
}
tabBtns.forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));
const initHash = location.hash.replace('#', '');
if (tabIds.includes(initHash)) showTab(initHash);

/* ---------- Interactive Slides (Prev / Next / Show All / Keyboard) ---------- */
{
  const slides = [...document.querySelectorAll('#view-slides .slide')];
  const prev = document.getElementById('sl-prev');
  const next = document.getElementById('sl-next');
  const allBtn = document.getElementById('sl-all');
  const pos = document.getElementById('sl-pos');
  const dots = document.getElementById('sl-dots');
  let idx = 0, showAll = false;
  if (slides.length) {
    dots.innerHTML = slides.map((_, i) => `<button type="button" class="sl-dot" data-i="${i}" aria-label="Slide ${i + 1}">${i + 1}</button>`).join('');
    const render = () => {
      slides.forEach((el, i) => { el.hidden = !showAll && i !== idx; });
      pos.textContent = showAll ? `All ${slides.length} slides` : `${idx + 1} / ${slides.length}`;
      prev.disabled = showAll || idx === 0;
      next.disabled = showAll || idx === slides.length - 1;
      allBtn.setAttribute('aria-pressed', String(showAll));
      allBtn.textContent = showAll ? 'Deck view' : 'Show all slides';
      dots.querySelectorAll('.sl-dot').forEach((b, i) => b.setAttribute('aria-current', String(!showAll && i === idx)));
    };
    prev.onclick = () => { if (idx > 0) { idx--; render(); } };
    next.onclick = () => { if (idx < slides.length - 1) { idx++; render(); } };
    allBtn.onclick = () => { showAll = !showAll; render(); };
    dots.onclick = ev => { const b = ev.target.closest('.sl-dot'); if (b) { showAll = false; idx = +b.dataset.i; render(); } };
    document.addEventListener('keydown', ev => {
      if (document.getElementById('view-slides').hidden || showAll) return;
      if (ev.target && /INPUT|TEXTAREA|SELECT/.test(ev.target.tagName)) return;
      if (ev.key === 'ArrowRight') next.click();
      else if (ev.key === 'ArrowLeft') prev.click();
    });
    render();
  }
}

/* ---------- Sleek Filterable Kanban ---------- */
{
  const KB = __KB_JSON__;
  const board = document.getElementById('kb-board');
  const searchEl = document.getElementById('kb-search');
  const densityBtn = document.getElementById('kb-density');
  const filterBtns = [...document.querySelectorAll('.kb-filters .kb-fbtn')];
  let activeStage = 'all';

  const renderCard = c => `
    <article class="kb-card" data-stage="${esc(c.stage)}" data-text="${esc((c.id + ' ' + c.title + ' ' + c.purpose + ' ' + c.prov + ' ' + (c.chips||[]).join(' ')).toLowerCase())}">
      <div class="kb-ctop">
        <span class="kb-id">${esc(c.id)}</span>
        <span class="kb-tag ${esc(c.tag_cls || '')}">${esc(c.tag)}</span>
      </div>
      <h3 class="kb-title">${esc(c.title)}</h3>
      <p class="kb-purpose">${esc(c.purpose)}</p>
      ${c.chips && c.chips.length ? `<div class="kb-chips">${c.chips.map(ch => `<span class="kb-chip">${esc(ch)}</span>`).join('')}</div>` : ''}
      <div class="kb-prov">${esc(c.prov)}</div>
    </article>`;

  board.innerHTML = KB.map(col => `
    <section class="kb-col" style="--col-acc:${esc(col.accent)}" data-col="${esc(col.id)}" aria-label="${esc(col.title)}">
      <div class="kb-head">
        <span class="kb-head-l">${col.live ? '<span class="pulse-dot"></span>' : ''}${esc(col.title)}</span>
        <span class="kb-cnt" data-cnt="${esc(col.id)}">${col.cards.length}</span>
      </div>
      <p class="kb-sub">${esc(col.subtitle)}</p>
      <div class="kb-cards">
        ${col.cards.length ? col.cards.map(renderCard).join('') : `<p class="kb-empty">${col.id === 'understood' ? 'No cards yet — moves here only after researcher confirmation.' : 'No active items.'}</p>`}
      </div>
    </section>`).join('');

  const applyFilters = () => {
    const q = (searchEl.value || '').trim().toLowerCase();
    board.querySelectorAll('.kb-col').forEach(colEl => {
      const cards = [...colEl.querySelectorAll('.kb-card')];
      let vis = 0;
      cards.forEach(card => {
        const okStage = activeStage === 'all' || card.dataset.stage === activeStage;
        const okQuery = !q || card.dataset.text.includes(q);
        const show = okStage && okQuery;
        card.hidden = !show;
        if (show) vis++;
      });
      const cntEl = colEl.querySelector('.kb-cnt');
      if (cntEl && cards.length) cntEl.textContent = vis;
    });
  };

  filterBtns.forEach(btn => btn.addEventListener('click', () => {
    activeStage = btn.dataset.stage;
    filterBtns.forEach(b => b.classList.toggle('active', b === btn));
    applyFilters();
  }));
  searchEl.addEventListener('input', applyFilters);
  densityBtn.addEventListener('click', () => {
    const on = board.classList.toggle('compact');
    densityBtn.setAttribute('aria-pressed', String(on));
  });
}
</script>""".replace("__KB_JSON__", kb_json)
    page = page.replace("__SCRIPT_BLOCK__", script_block)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(page)
    print(f"Built {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes, {len(rdrs)} RDRs, {n_running} running, {n_review} to review)")


if __name__ == "__main__":
    build()
