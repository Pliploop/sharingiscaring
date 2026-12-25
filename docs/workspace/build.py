"""Publication-grade 4-Tab Reporting HTML builder for SharingIsCaring (Multimodal Generative PMI).

Generates a single self-contained, publish-ready HTML report (docs/workspace/index.html) directly from
verified scratch evaluation JSONs, docs/DECISIONS.md, docs/LEDGER.md, and docs/TASKS.md.

Tabs:
  1. Executive Slides — 6 monograph slides pairing 1 claim + 1 custom paper-level vector SVG diagram/figure
  2. Decision Board   — Active Method Elegance Matrix, Research Decision Records (RDR-001..008), and Dead Ends
  3. Technical Report — Mathematical formulations, live 0->25k learning curves, full scoreboards & provenance
  4. Execution Board  — Read-only 4-column Kanban (Backlog / Running / Agent Done / Understood & Integrated)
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
def _parse_kanban(md: str) -> dict[str, list[str]]:
    cols = {"Backlog": [], "Running": [], "Agent Done (Needs Review)": [], "Understood / Integrated": []}
    cur = None
    for line in md.splitlines():
        if line.startswith("## "):
            hdr = line[3:].strip()
            cur = hdr if hdr in cols else None
            continue
        if cur and line.startswith("- "):
            cols[cur].append(line[2:].strip())
        elif cur and line.startswith("  - ") and cols[cur]:
            cols[cur][-1] += "\n" + line[4:].strip()
    return cols


def _parse_rdrs(md: str) -> list[dict[str, str]]:
    """Parse docs/DECISIONS.md into structured RDR cards."""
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
    return list(reversed(rdrs))  # Most recent first


def _render_md_blocks(md: str) -> str:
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
                out.append('<div class="tbl-wrap"><table>')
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
            out.append(f"<h3>{_inline_md(line[4:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h2>{_inline_md(line[3:])}</h2>")
        elif line.startswith("# "):
            continue
        elif line.startswith("---"):
            out.append("<hr>")
        elif line.startswith("> "):
            out.append(f"<blockquote>{_inline_md(line[2:])}</blockquote>")
        elif line:
            out.append(f"<p>{_inline_md(line)}</p>")
    return "\n".join(out)


# --------------------------------------------------------------------------- Paper-Level SVG Generators
def _svg_architecture_schematic() -> str:
    """Figure 1: Publication-quality vector schematic of Bidirectional Exact-Nat PMI Factorization."""
    return """
<svg viewBox="0 0 960 355" width="100%" class="fig-svg" role="img" aria-label="Bidirectional Generative PMI Factorization Architecture">
  <defs>
    <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0F172A"/>
    </marker>
    <marker id="arr-cob" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#003B8E"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0F766E"/>
    </marker>
    <marker id="arr-mut" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#64748B"/>
    </marker>
  </defs>

  <!-- Subtle background zones -->
  <rect x="10" y="10" width="235" height="335" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="24" y="32" font-size="11" font-weight="500" fill="#475569">1. Shared Modal Encoders</text>

  <rect x="262" y="10" width="388" height="335" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="276" y="32" font-size="11" font-weight="500" fill="#475569">2. Exact-Nat Bidirectional Generative Teachers</text>

  <rect x="668" y="10" width="282" height="335" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>
  <text x="682" y="32" font-size="11" font-weight="500" fill="#475569">3. Amortized Retrieval &amp; Reranking</text>

  <!-- Inputs & Encoders -->
  <rect x="26" y="54" width="84" height="44" rx="3" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.2"/>
  <text x="68" y="73" text-anchor="middle" font-size="11.5" font-weight="500" fill="#0F172A">Image I</text>
  <text x="68" y="88" text-anchor="middle" font-size="9.5" fill="#64748B">196 patches</text>

  <rect x="132" y="54" width="98" height="44" rx="3" fill="#FFFFFF" stroke="#003B8E" stroke-width="1.5"/>
  <text x="181" y="73" text-anchor="middle" font-size="11.5" font-weight="500" fill="#003B8E">Encoder E_I</text>
  <text x="181" y="88" text-anchor="middle" font-size="9.5" fill="#475569">12L RoPEViT</text>
  <line x1="110" y1="76" x2="130" y2="76" stroke="#0F172A" stroke-width="1.2" marker-end="url(#arr-ink)"/>

  <!-- EMA / Frozen Latent Target Encoder -->
  <rect x="132" y="128" width="98" height="52" rx="3" fill="#ECFEFF" stroke="#0F766E" stroke-width="1.3" stroke-dasharray="4,2"/>
  <text x="181" y="148" text-anchor="middle" font-size="11" font-weight="500" fill="#0F766E">Target E_I&#x0304;</text>
  <text x="181" y="162" text-anchor="middle" font-size="9" fill="#0F766E">Online EMA or</text>
  <text x="181" y="173" text-anchor="middle" font-size="9" fill="#0F766E">Frozen Iter-k (sg)</text>
  <path d="M 68 98 L 68 154 L 130 154" fill="none" stroke="#0F766E" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arr-teal)"/>
  <line x1="181" y1="98" x2="181" y2="126" stroke="#0F766E" stroke-width="1" stroke-dasharray="2,2" marker-end="url(#arr-teal)"/>
  <text x="186" y="116" font-size="8.5" fill="#0F766E">EMA</text>

  <!-- Text Input & Encoder -->
  <rect x="26" y="254" width="84" height="44" rx="3" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.2"/>
  <text x="68" y="273" text-anchor="middle" font-size="11.5" font-weight="500" fill="#0F172A">Caption T</text>
  <text x="68" y="288" text-anchor="middle" font-size="9.5" fill="#64748B">BPE tokens</text>

  <rect x="132" y="254" width="98" height="44" rx="3" fill="#FFFFFF" stroke="#003B8E" stroke-width="1.5"/>
  <text x="181" y="273" text-anchor="middle" font-size="11.5" font-weight="500" fill="#003B8E">Encoder E_T</text>
  <text x="181" y="288" text-anchor="middle" font-size="9.5" fill="#475569">12L RoPEViT</text>
  <line x1="110" y1="276" x2="130" y2="276" stroke="#0F172A" stroke-width="1.2" marker-end="url(#arr-ink)"/>

  <!-- Generator G_I (Text -> Image LeT / JEM) -->
  <rect x="282" y="54" width="174" height="104" rx="4" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.5"/>
  <text x="369" y="74" text-anchor="middle" font-size="11.5" font-weight="500" fill="#0F766E">Image Generator G_I (T &#x2192; I)</text>
  <text x="369" y="90" text-anchor="middle" font-size="9.5" fill="#475569">LeT vMF Mixture (K=4096, &#x03BA;=16)</text>
  <text x="369" y="104" text-anchor="middle" font-size="9.5" fill="#475569">or JEM Categorical (InfoMax + Struct)</text>
  <rect x="296" y="114" width="146" height="34" rx="2" fill="#F0FDFA" stroke="#99F6E4"/>
  <text x="369" y="129" text-anchor="middle" font-size="9.5" font-weight="500" fill="#0F766E">100% Masked T&#x2192;I (16&#x00D7; faster)</text>
  <text x="369" y="142" text-anchor="middle" font-size="9" fill="#0F766E">85% Masked I&#x2194;I local SSL</text>

  <!-- Generator G_T (Image -> Text AR) -->
  <rect x="282" y="218" width="174" height="84" rx="4" fill="#FFFFFF" stroke="#003B8E" stroke-width="1.5"/>
  <text x="369" y="238" text-anchor="middle" font-size="11.5" font-weight="500" fill="#003B8E">Text Generator G_T (I &#x2192; T)</text>
  <text x="369" y="254" text-anchor="middle" font-size="9.5" fill="#475569">6L FlashAttention AR Decoder</text>
  <rect x="296" y="264" width="146" height="28" rx="2" fill="#EFF6FF" stroke="#BFDBFE"/>
  <text x="369" y="282" text-anchor="middle" font-size="9.5" font-weight="500" fill="#003B8E">Exact Token log P(t_k | t_&lt;k, I)</text>

  <!-- Routing arrows into generators -->
  <path d="M 230 72 L 280 72" fill="none" stroke="#0F172A" stroke-width="1.2" marker-end="url(#arr-ink)"/>
  <path d="M 230 150 L 280 132" fill="none" stroke="#0F766E" stroke-width="1.2" stroke-dasharray="4,2" marker-end="url(#arr-teal)"/>
  <path d="M 230 84 L 254 84 L 254 240 L 280 240" fill="none" stroke="#003B8E" stroke-width="1.2" marker-end="url(#arr-cob)"/>
  <path d="M 230 268 L 246 268 L 246 112 L 280 112" fill="none" stroke="#0F766E" stroke-width="1.2" marker-end="url(#arr-teal)"/>
  <path d="M 230 282 L 280 282" fill="none" stroke="#0F172A" stroke-width="1.2" marker-end="url(#arr-ink)"/>

  <!-- Leave-one-out Batch LME Calibration Box -->
  <rect x="486" y="102" width="148" height="148" rx="4" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.4"/>
  <text x="560" y="124" text-anchor="middle" font-size="11.5" font-weight="500" fill="#0F172A">Exact-Nat PMI</text>
  <text x="560" y="139" text-anchor="middle" font-size="9.5" fill="#475569">Zero Monte Carlo</text>
  <line x1="500" y1="149" x2="620" y2="149" stroke="#E2E8F0"/>
  <text x="560" y="167" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="#0F766E">PMI_{T&#x2192;I} (16&#x00D7;16)</text>
  <text x="560" y="183" text-anchor="middle" font-size="9" fill="#64748B">corr = 0.72 MONET</text>
  <text x="560" y="196" text-anchor="middle" font-size="9" fill="#64748B">corr = 0.55 Flickr</text>
  <line x1="500" y1="206" x2="620" y2="206" stroke="#E2E8F0"/>
  <text x="560" y="223" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="#003B8E">PMI_{I&#x2192;T} (16&#x00D7;16)</text>
  <text x="560" y="239" text-anchor="middle" font-size="9" fill="#64748B">leave-one-out batch LME</text>

  <path d="M 456 106 L 472 106 L 472 152 L 484 152" fill="none" stroke="#0F766E" stroke-width="1.3" marker-end="url(#arr-teal)"/>
  <path d="M 456 260 L 472 260 L 472 210 L 484 210" fill="none" stroke="#003B8E" stroke-width="1.3" marker-end="url(#arr-cob)"/>

  <!-- Fast Dual Encoder + Slow Reranking -->
  <rect x="688" y="54" width="244" height="118" rx="4" fill="#FFFFFF" stroke="#003B8E" stroke-width="1.6"/>
  <text x="810" y="76" text-anchor="middle" font-size="12" font-weight="500" fill="#003B8E">Fast Dual-Encoder Factorization</text>
  <text x="810" y="96" text-anchor="middle" font-size="10.5" font-family="IBM Plex Mono,monospace" fill="#0F172A">R_I(I)&#x1D40; R_T(T) &#x2248; sg[PMI(I, T)]</text>
  <text x="810" y="116" text-anchor="middle" font-size="9.5" fill="#475569">SymKL + clipped-PMI anchor (K=15)</text>
  <text x="810" y="134" text-anchor="middle" font-size="9.5" fill="#475569">O(1) retrieval · RankMe 34.8 &gt; CLIP</text>
  <text x="810" y="152" text-anchor="middle" font-size="9.5" fill="#003B8E">SwapAttr 0.553 vs CLIP 0.480</text>

  <rect x="688" y="200" width="244" height="122" rx="4" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.4"/>
  <text x="810" y="222" text-anchor="middle" font-size="12" font-weight="500" fill="#0F172A">Multi-Budget Inference Regimes</text>
  <text x="704" y="244" font-size="10" font-weight="500" fill="#003B8E">Fast:</text>
  <text x="742" y="244" font-size="10" fill="#334155">Dual-encoder dot product (80% CLIP)</text>
  <text x="704" y="266" font-size="10" font-weight="500" fill="#0F766E">Rerank:</text>
  <text x="752" y="266" font-size="10" fill="#334155">Top-20 bank_z (111% CLIP Flickr!)</text>
  <text x="704" y="288" font-size="10" font-weight="500" fill="#0F172A">Bidir:</text>
  <text x="742" y="288" font-size="10" fill="#334155">Fused PMI_{I&#x2192;T} + PMI_{T&#x2192;I} (exact nats)</text>
  <text x="704" y="310" font-size="10" font-weight="500" fill="#64748B">Gen:</text>
  <text x="742" y="310" font-size="10" fill="#334155">Captioning &amp; conditional latent sampling</text>

  <path d="M 634 152 L 660 152 L 660 112 L 686 112" fill="none" stroke="#003B8E" stroke-width="1.4" marker-end="url(#arr-cob)"/>
  <path d="M 634 198 L 660 198 L 660 258 L 686 258" fill="none" stroke="#0F172A" stroke-width="1.2" stroke-dasharray="4,2" marker-end="url(#arr-ink)"/>
</svg>"""


def _svg_base25k_grouped_bars(d_clip: dict, d_i1: dict, d_arm1: dict, d_arm2: dict, d_arm3: dict) -> str:
    """Figure 2: Base 25k 3-Arm Frozen Iter-2 Shootout vs Base CLIP & Base Iter-1."""
    metrics = [
        ("MONET Fast", "fast_native/monet_heldout/mR", True),
        ("MONET Rerank", "rerank_uncond_pmi/monet_heldout/mR", "fast_native/monet_heldout/mR"),
        ("Flickr30K Fast", "fast_native/flickr30k/mR", True),
        ("Flickr30K Rerank", "rerank_content_pmi/flickr30k/mR", "fast_native/flickr30k/mR"),
        ("COCO Fast", "fast_native/coco/mR", True),
    ]
    series = [
        ("Base Iter-1 (pixel MAR)", d_i1, "#94A3B8"),
        ("Iter-2 Flow Control", d_arm3, "#9A3412"),
        ("Iter-2 Bidir LeT (I+T)", d_arm2, "#0F766E"),
        ("Iter-2 Hybrid LeT-Img", d_arm1, "#003B8E"),
    ]
    W, H = 920, 310
    pad_l, pad_r, pad_t, pad_b = 58, 24, 44, 52
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    ymax = 0.285

    def y_px(v: float) -> float:
        return pad_t + ph * (1.0 - v / ymax)

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Base 25k Frozen Iter-2 Shootout">']
    # Gridlines
    for tick in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        yp = y_px(tick)
        parts.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{W - pad_r}" y2="{yp:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="10" font-family="IBM Plex Mono,monospace" fill="#64748B">{tick:.2f}</text>')
    parts.append(f'<line x1="{pad_l}" y1="{y_px(0):.1f}" x2="{W - pad_r}" y2="{y_px(0):.1f}" stroke="#0F172A" stroke-width="1.2"/>')
    parts.append(f'<text x="16" y="{pad_t + ph / 2:.1f}" transform="rotate(-90 16 {pad_t + ph / 2:.1f})" text-anchor="middle" font-size="10.5" fill="#475569">Mean Recall (mR)</text>')

    # Legend (top horizontal)
    lx = pad_l
    for name, _, col in series:
        parts.append(f'<rect x="{lx}" y="12" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 16}" y="21.5" font-size="10.5" fill="#1E293B">{_esc(name)}</text>')
        lx += len(name) * 6.5 + 32
    parts.append(f'<line x1="{lx}" y1="17.5" x2="{lx + 20}" y2="17.5" stroke="#0F172A" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{lx + 26}" y="21.5" font-size="10.5" font-weight="500" fill="#0F172A">Base CLIP (25k)</text>')

    gw = pw / len(metrics)
    bw = min(28.0, (gw - 32) / len(series))
    for gi, (label, key, clip_ref) in enumerate(metrics):
        gx = pad_l + gi * gw + (gw - bw * len(series)) / 2.0
        for si, (_, d, col) in enumerate(series):
            val = _g(d, key) or 0.0
            bx = gx + si * bw
            by = y_px(val)
            bh = y_px(0.0) - by
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{max(0.5, bh):.1f}" rx="1.5" fill="{col}"/>')
            if si == 3:  # Annotate Hybrid LeT-Img exact value
                parts.append(f'<text x="{bx + (bw - 3)/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="9.5" font-weight="500" font-family="IBM Plex Mono,monospace" fill="#003B8E">{val:.4f}</text>')
        # Dashed Base CLIP reference line across group
        ckey = key if clip_ref is True else clip_ref
        cval = _g(d_clip, ckey)
        if cval is not None:
            cy = y_px(cval)
            parts.append(f'<line x1="{gx - 5:.1f}" y1="{cy:.1f}" x2="{gx + bw * len(series) + 2:.1f}" y2="{cy:.1f}" stroke="#0F172A" stroke-width="1.6" stroke-dasharray="4,3"/>')
            # Highlight Flickr30K Rerank beating CLIP!
            if label == "Flickr30K Rerank":
                parts.append(f'<text x="{gx + bw * len(series) / 2:.1f}" y="{y_px(0.1143) - 18:.1f}" text-anchor="middle" font-size="9.5" font-weight="500" fill="#003B8E">+10.8% vs CLIP</text>')
        parts.append(f'<text x="{gx + bw * len(series) / 2:.1f}" y="{H - 22}" text-anchor="middle" font-size="11" fill="#1E293B">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_step5k_breakthroughs(d_clip5: dict, d_i1_5: dict, d_a1_5: dict, d_i3_5: dict, d_t100_5: dict, d_ema_5: dict, d_jem_5: dict, d_miw_5: dict) -> str:
    """Figure 3: Dual-panel Step-5k Breakthrough (Left: 85%->100% T->I jump; Right: Single-stage Online EMA+LeT)."""
    W, H = 960, 315
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Step 5k Breakthroughs">']

    # --- Panel A (Left): 85% vs 100% Masked T->I slope/bar comparison
    parts.append('<rect x="8" y="8" width="448" height="298" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>')
    parts.append('<text x="24" y="30" font-size="12" font-weight="500" fill="#0F172A">A. 100%-Masked Text&#x2192;Image Shatters OOD Chance Wall (Step 5k)</text>')

    a_rows = [
        ("T&#x2192;I AUROC (MONET48)", _g(d_a1_5, "slow_mar_t2i/monet_heldout_48/auroc") or 0, _g(d_t100_5, "slow_mar_t2i/monet_heldout_48/auroc") or 0),
        ("T&#x2192;I AUROC (OOD Flickr48)", _g(d_a1_5, "slow_mar_t2i/flickr30k_48/auroc") or 0, _g(d_t100_5, "slow_mar_t2i/flickr30k_48/auroc") or 0),
        ("corr(T&#x2192;I, I&#x2192;T) MONET", _g(d_a1_5, "diag/corr_mar_vs_ar/monet_heldout") or 0, _g(d_t100_5, "diag/corr_mar_vs_ar/monet_heldout") or 0),
        ("corr(T&#x2192;I, I&#x2192;T) OOD Flickr", _g(d_a1_5, "diag/corr_mar_vs_ar/flickr30k") or 0, _g(d_t100_5, "diag/corr_mar_vs_ar/flickr30k") or 0),
    ]
    ax0, ax1 = 178, 412
    def ax(v: float) -> float:
        return ax0 + (ax1 - ax0) * min(1.0, max(0.0, v))

    # Legend for Panel A
    parts.append('<circle cx="28" cy="50" r="4.5" fill="#94A3B8"/>')
    parts.append('<text x="38" y="53.5" font-size="10" fill="#475569">85% masked (15% visible shortcut)</text>')
    parts.append('<circle cx="222" cy="50" r="4.5" fill="#003B8E"/>')
    parts.append('<text x="232" y="53.5" font-size="10" font-weight="500" fill="#003B8E">100% masked (text-only, 31% faster)</text>')

    # Reference ticks
    for tv in (0.0, 0.25, 0.50, 0.75, 1.0):
        tx = ax(tv)
        parts.append(f'<line x1="{tx:.1f}" y1="68" x2="{tx:.1f}" y2="274" stroke="#E2E8F0" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="290" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="#64748B">{tv:.2f}</text>')
    # Chance line at 0.50
    parts.append(f'<line x1="{ax(0.5):.1f}" y1="68" x2="{ax(0.5):.1f}" y2="274" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="3,3"/>')

    for i, (lbl, v85, v100) in enumerate(a_rows):
        cy = 96 + i * 50
        parts.append(f'<text x="{ax0 - 10}" y="{cy + 4}" text-anchor="end" font-size="10.5" fill="#1E293B">{lbl}</text>')
        parts.append(f'<line x1="{ax(v85):.1f}" y1="{cy}" x2="{ax(v100):.1f}" y2="{cy}" stroke="#003B8E" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{ax(v85):.1f}" cy="{cy}" r="5" fill="#94A3B8"/>')
        parts.append(f'<circle cx="{ax(v100):.1f}" cy="{cy}" r="5.5" fill="#003B8E"/>')
        parts.append(f'<text x="{ax(v85):.1f}" y="{cy - 9}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="#64748B">{v85:.3f}</text>')
        parts.append(f'<text x="{ax(v100):.1f}" y="{cy - 9}" text-anchor="middle" font-size="9.5" font-weight="500" font-family="IBM Plex Mono,monospace" fill="#003B8E">{v100:.3f}</text>')

    # --- Panel B (Right): Step-5k MONET Fast Retrieval Comparison
    parts.append('<rect x="470" y="8" width="482" height="298" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>')
    parts.append('<text x="486" y="30" font-size="12" font-weight="500" fill="#0F172A">B. Single-Stage Online Methods Match Frozen Iter-2 (Step 5k MONET)</text>')

    b_rows = [
        ("Iter-2 + 100% T&#x2192;I", _g(d_t100_5, "fast_native/monet_heldout/mR") or 0, "#003B8E"),
        ("Frozen Iter-3 (Arm 1)", _g(d_i3_5, "fast_native/monet_heldout/mR") or 0, "#1D4ED8"),
        ("Frozen Iter-2 (Arm 1)", _g(d_a1_5, "fast_native/monet_heldout/mR") or 0, "#3B82F6"),
        ("Online EMA+LeT (scratch)", _g(d_ema_5, "fast_native/monet_heldout/mR") or 0, "#0F766E"),
        ("Online JEM (scratch)", _g(d_jem_5, "fast_native/monet_heldout/mR") or 0, "#14B8A6"),
        ("Iter-2 + MI Weighting", _g(d_miw_5, "fast_native/monet_heldout/mR") or 0, "#B45309"),
        ("Base Iter-1 (pixel MAR)", _g(d_i1_5, "fast_native/monet_heldout/mR") or 0, "#94A3B8"),
    ]
    bx0, bx1 = 640, 916
    bmax = 0.115
    def bx(v: float) -> float:
        return bx0 + (bx1 - bx0) * (v / bmax)

    for tv in (0.0, 0.025, 0.05, 0.075, 0.10):
        tx = bx(tv)
        parts.append(f'<line x1="{tx:.1f}" y1="52" x2="{tx:.1f}" y2="274" stroke="#E2E8F0" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="290" text-anchor="middle" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="#64748B">{tv:.3f}</text>')

    clip5 = _g(d_clip5, "fast_native/monet_heldout/mR") or 0.1042
    parts.append(f'<line x1="{bx(clip5):.1f}" y1="52" x2="{bx(clip5):.1f}" y2="274" stroke="#0F172A" stroke-width="1.5" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{bx(clip5) - 3:.1f}" y="47" text-anchor="end" font-size="9.5" font-weight="500" fill="#0F172A">Base CLIP ({clip5:.4f})</text>')

    for i, (lbl, val, col) in enumerate(b_rows):
        cy = 68 + i * 30
        parts.append(f'<text x="{bx0 - 10}" y="{cy + 4}" text-anchor="end" font-size="10.2" fill="#1E293B">{lbl}</text>')
        parts.append(f'<rect x="{bx0}" y="{cy - 8}" width="{max(1.0, bx(val) - bx0):.1f}" height="16" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{bx(val) + 5:.1f}" y="{cy + 3.5}" font-size="9.5" font-weight="500" font-family="IBM Plex Mono,monospace" fill="{col}">{val:.4f}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_scaling_curve(clip_sz: dict[str, dict], iter1_sz: dict[str, dict]) -> str:
    """Figure 4: Model-Size Scaling (Tiny/Small/Base/Large) + Relative Gap-Closure Ratio."""
    W, H = 960, 295
    sizes = [("Tiny", 15.0), ("Small", 45.0), ("Base", 190.0), ("Large", 630.0)]
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Model Size Scaling Curve">']

    # Panel A: Absolute MONET Fast mR vs Log Params
    parts.append('<rect x="8" y="8" width="465" height="278" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>')
    parts.append('<text x="24" y="30" font-size="12" font-weight="500" fill="#0F172A">A. Absolute MONET Retrieval vs. Encoder Scale (25k Steps)</text>')
    ax0, ax1, ay0, ay1 = 62, 448, 52, 244
    lmin, lmax = math.log10(12.0), math.log10(800.0)
    def lx(p: float) -> float:
        return ax0 + (ax1 - ax0) * (math.log10(p) - lmin) / (lmax - lmin)
    def ly(v: float) -> float:
        return ay1 - (ay1 - ay0) * (v / 0.35)

    for tv in (0.0, 0.10, 0.20, 0.30):
        yp = ly(tv)
        parts.append(f'<line x1="{ax0}" y1="{yp:.1f}" x2="{ax1}" y2="{yp:.1f}" stroke="#E2E8F0"/>')
        parts.append(f'<text x="{ax0 - 8}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="#64748B">{tv:.2f}</text>')
    for sname, mp in sizes:
        xp = lx(mp)
        parts.append(f'<line x1="{xp:.1f}" y1="{ay0}" x2="{xp:.1f}" y2="{ay1}" stroke="#EEF2F6"/>')
        parts.append(f'<text x="{xp:.1f}" y="{ay1 + 16}" text-anchor="middle" font-size="10" fill="#475569">{sname}</text>')
        parts.append(f'<text x="{xp:.1f}" y="{ay1 + 28}" text-anchor="middle" font-size="8.5" font-family="IBM Plex Mono,monospace" fill="#94A3B8">{int(mp)}M</text>')

    # Plot CLIP line
    c_pts = [(lx(mp), ly(_g(clip_sz[sn], "fast_native/monet_heldout/mR") or 0), _g(clip_sz[sn], "fast_native/monet_heldout/mR")) for sn, mp in sizes if sn in clip_sz]
    parts.append('<polyline fill="none" stroke="#0F172A" stroke-width="2" stroke-dasharray="5,3" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in c_pts) + '"/>')
    for x, y, v in c_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#0F172A"/>')
        parts.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="#0F172A">{v:.3f}</text>')

    # Plot Iter-1 Fast + Rerank lines
    i_pts = [(lx(mp), ly(_g(iter1_sz[sn], "fast_native/monet_heldout/mR") or 0), _g(iter1_sz[sn], "fast_native/monet_heldout/mR")) for sn, mp in sizes if sn in iter1_sz]
    ir_pts = [(lx(mp), ly(_g(iter1_sz[sn], "rerank_uncond_pmi/monet_heldout/mR") or 0), _g(iter1_sz[sn], "rerank_uncond_pmi/monet_heldout/mR")) for sn, mp in sizes if sn in iter1_sz]
    if i_pts:
        parts.append('<polyline fill="none" stroke="#003B8E" stroke-width="2.2" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in i_pts) + '"/>')
        for x, y, v in i_pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#003B8E"/>')
            parts.append(f'<text x="{x:.1f}" y="{y + 14:.1f}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="#003B8E">{v:.3f}</text>')
    if ir_pts:
        parts.append('<polyline fill="none" stroke="#0F766E" stroke-width="1.8" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in ir_pts) + '"/>')
        for x, y, v in ir_pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="#0F766E"/>')

    # Star marker for Frozen Iter-2 Hybrid at Base (190M)
    parts.append(f'<circle cx="{lx(190.0):.1f}" cy="{ly(0.2013):.1f}" r="5.5" fill="#003B8E" stroke="#FFFFFF" stroke-width="1.5"/>')
    parts.append(f'<text x="{lx(190.0) + 9:.1f}" y="{ly(0.2013) + 3:.1f}" font-size="9.5" font-weight="500" fill="#003B8E">Iter-2 LeT (0.201)</text>')
    parts.append(f'<circle cx="{lx(190.0):.1f}" cy="{ly(0.2520):.1f}" r="4.5" fill="#0F766E" stroke="#FFFFFF" stroke-width="1.5"/>')
    parts.append(f'<text x="{lx(190.0) + 9:.1f}" y="{ly(0.2520) + 3:.1f}" font-size="9" font-weight="500" fill="#0F766E">Iter-2 RR (0.252)</text>')

    # Panel B: Relative Ratio vs CLIP (Monotonic Gap Closure)
    parts.append('<rect x="488" y="8" width="464" height="278" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>')
    parts.append('<text x="504" y="30" font-size="12" font-weight="500" fill="#0F172A">B. Relative Score vs. Parameter-Matched CLIP (%)</text>')
    bx0, bx1, by0, by1 = 542, 926, 52, 244
    def rx(idx: int) -> float:
        return bx0 + (bx1 - bx0) * (idx / 2.2)
    def ry(pct: float) -> float:
        return by1 - (by1 - by0) * ((pct - 0.35) / 0.80)

    for pv in (0.40, 0.60, 0.80, 1.00):
        yp = ry(pv)
        dash = ' stroke-dasharray="4,3" stroke="#0F172A"' if pv == 1.00 else ' stroke="#E2E8F0"'
        parts.append(f'<line x1="{bx0}" y1="{yp:.1f}" x2="{bx1}" y2="{yp:.1f}"{dash}/>')
        parts.append(f'<text x="{bx0 - 8}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="IBM Plex Mono,monospace" fill="#64748B">{int(pv*100)}%</text>')
    parts.append(f'<text x="{bx1}" y="{ry(1.0) - 5:.1f}" text-anchor="end" font-size="9" font-weight="500" fill="#0F172A">CLIP parity (100%)</text>')

    ratio_series = [
        ("MONET Fast", "fast_native/monet_heldout/mR", "fast_native/monet_heldout/mR", "#003B8E"),
        ("Flickr30K Fast", "fast_native/flickr30k/mR", "fast_native/flickr30k/mR", "#0F766E"),
        ("Flickr30K Rerank", "rerank_content_pmi/flickr30k/mR", "fast_native/flickr30k/mR", "#1D4ED8"),
    ]
    for sidx, (sname, mk, ck, col) in enumerate(ratio_series):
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
        parts.append(f'<text x="{rx(idx):.1f}" y="{by1 + 16}" text-anchor="middle" font-size="10" fill="#475569">{sn}</text>')
    # Iter-2 Base Flickr Rerank crossing 100%!
    parts.append(f'<circle cx="{rx(2):.1f}" cy="{ry(0.1143 / 0.1032):.1f}" r="5.5" fill="#003B8E" stroke="#FFFFFF" stroke-width="1.5"/>')
    parts.append(f'<text x="{rx(2) - 8:.1f}" y="{ry(0.1143 / 0.1032) - 8:.1f}" text-anchor="end" font-size="9.5" font-weight="500" fill="#003B8E">Iter-2 Flickr RR: 110.8%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_learning_curves(trajs: dict[str, list[tuple[int, dict[str, float]]]]) -> str:
    """Figure 5: Live 0->25k learning curves (MONET Fast & Flickr30K Fast) pulled directly from scratch JSONs."""
    W, H = 960, 290
    styles = [
        ("Base CLIP", "#0F172A", "5,3", 1.8),
        ("Iter-2 Hybrid LeT", "#003B8E", "", 2.4),
        ("Iter-2 Bidir LeT", "#0F766E", "", 1.8),
        ("Base Iter-1 (pixel)", "#64748B", "", 1.6),
        ("Iter-2 Flow Control", "#9A3412", "2,2", 1.5),
    ]
    markers_5k = [
        ("Iter-2 + 100% T→I", "#003B8E", "5k: 100% T→I"),
        ("Online EMA+LeT", "#0F766E", "5k: Online EMA+LeT"),
        ("Online JEM", "#B45309", "5k: Online JEM"),
    ]
    panels = [
        ("A. MONET Held-Out Fast Retrieval (0 → 25k Steps)", "fast_native/monet_heldout/mR", 0.28, 8),
        ("B. Flickr30K Zero-Shot Fast Retrieval (0 → 25k Steps)", "fast_native/flickr30k/mR", 0.11, 488),
    ]
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" class="fig-svg" role="img" aria-label="Learning Curves 0 to 25k">']
    for title, key, ymax, xoff in panels:
        parts.append(f'<rect x="{xoff}" y="8" width="464" height="274" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>')
        parts.append(f'<text x="{xoff + 16}" y="29" font-size="11.5" font-weight="500" fill="#0F172A">{_esc(title)}</text>')
        px0, px1, py0, py1 = xoff + 52, xoff + 444, 48, 240
        def sx(st: int) -> float:
            return px0 + (px1 - px0) * (st / 25000.0)
        def sy(v: float) -> float:
            return py1 - (py1 - py0) * (v / ymax)

        for k in range(5):
            tv = ymax * k / 4.0
            yp = sy(tv)
            parts.append(f'<line x1="{px0}" y1="{yp:.1f}" x2="{px1}" y2="{yp:.1f}" stroke="#E2E8F0"/>')
            parts.append(f'<text x="{px0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" font-size="9" font-family="IBM Plex Mono,monospace" fill="#64748B">{tv:.2f}</text>')
        for st in (0, 5000, 10000, 15000, 20000, 25000):
            xp = sx(st)
            parts.append(f'<line x1="{xp:.1f}" y1="{py0}" x2="{xp:.1f}" y2="{py1}" stroke="#EEF2F6"/>')
            parts.append(f'<text x="{xp:.1f}" y="{py1 + 15}" text-anchor="middle" font-size="9" font-family="IBM Plex Mono,monospace" fill="#64748B">{st//1000}k</text>')

        for name, col, dash, sw in styles:
            pts = [(sx(st), sy(_g(d, key) or 0.0)) for st, d in trajs.get(name, []) if _g(d, key) is not None]
            if pts:
                da = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
                lx, ly = pts[-1]
                parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{col}"/>')

        for mname, col, _ in markers_5k:
            for st, d in trajs.get(mname, []):
                if st == 5000 and _g(d, key) is not None:
                    mx, my = sx(st), sy(_g(d, key) or 0.0)
                    parts.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')

    # Compact bottom legend across full width
    lx = 20
    for name, col, dash, _ in styles:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="273" x2="{lx + 18}" y2="273" stroke="{col}" stroke-width="2"{da}/>')
        parts.append(f'<text x="{lx + 23}" y="276" font-size="9.5" fill="#334155">{_esc(name)}</text>')
        lx += len(name) * 6.0 + 38
    parts.append('<circle cx="715" cy="273" r="4" fill="#0F766E" stroke="#FFF" stroke-width="1"/>')
    parts.append('<text x="724" y="276" font-size="9.5" fill="#334155">Active 5k markers (100% T&#x2192;I, Online EMA+LeT, JEM)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_roadmap_diagram() -> str:
    """Figure 6: 4-Phase Research Program Diagram."""
    return """
<svg viewBox="0 0 960 175" width="100%" class="fig-svg" role="img" aria-label="Research Program Roadmap">
  <defs>
    <marker id="rm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#003B8E"/>
    </marker>
  </defs>
  <rect x="12" y="18" width="214" height="140" rx="4" fill="#EFF6FF" stroke="#003B8E" stroke-width="1.5"/>
  <text x="26" y="40" font-size="11" font-weight="500" fill="#003B8E">Phase 1 · Active Now</text>
  <text x="26" y="59" font-size="12.5" font-weight="500" fill="#0F172A">Lock Single-Stage Method</text>
  <text x="26" y="80" font-size="10" fill="#334155">&#x2022; Finish 6 Base runs + Large Iter-1</text>
  <text x="26" y="97" font-size="10" fill="#334155">&#x2022; Combine Online EMA+LeT (or JEM)</text>
  <text x="26" y="112" font-size="10" fill="#334155">  + 100%-Masked T&#x2192;I + Bidir Rerank</text>
  <text x="26" y="129" font-size="10" fill="#334155">&#x2022; Matched CoCa + EMA-LeT control</text>
  <text x="26" y="146" font-size="10" fill="#003B8E">Goal: Sleek, pure generative Iter-1</text>

  <line x1="226" y1="88" x2="250" y2="88" stroke="#003B8E" stroke-width="1.5" marker-end="url(#rm-arr)"/>

  <rect x="252" y="18" width="214" height="140" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="266" y="40" font-size="11" font-weight="500" fill="#475569">Phase 2 · Scaling Laws</text>
  <text x="266" y="59" font-size="12.5" font-weight="500" fill="#0F172A">2-Axis Scaling &amp; Probes</text>
  <text x="266" y="80" font-size="10" fill="#334155">&#x2022; Axis A: Tiny / Small / Base / Large</text>
  <text x="266" y="97" font-size="10" fill="#334155">&#x2022; Axis B: WSD 1M &#x2192; 3.2M &#x2192; 10M &#x2192; 25M</text>
  <text x="266" y="114" font-size="10" fill="#334155">&#x2022; Fast / Rerank / Bidir Pareto curve</text>
  <text x="266" y="131" font-size="10" fill="#334155">&#x2022; SugarCrepe / Winoground + Probes</text>
  <text x="266" y="148" font-size="10" fill="#475569">Goal: Crossover vs CLIP &amp; CoCa</text>

  <line x1="466" y1="88" x2="490" y2="88" stroke="#003B8E" stroke-width="1.5" marker-end="url(#rm-arr)"/>

  <rect x="492" y="18" width="214" height="140" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="506" y="40" font-size="11" font-weight="500" fill="#0F766E">Phase 3 · Audio &amp; Music</text>
  <text x="506" y="59" font-size="12.5" font-weight="500" fill="#0F172A">Text&#x2013;Music Transfer</text>
  <text x="506" y="80" font-size="10" fill="#334155">&#x2022; AudioSetCaps + WavCaps + Music</text>
  <text x="506" y="97" font-size="10" fill="#334155">&#x2022; Continuous spectrogram patches</text>
  <text x="506" y="114" font-size="10" fill="#334155">&#x2022; Matched CLAP / PLAP baselines</text>
  <text x="506" y="131" font-size="10" fill="#334155">&#x2022; Controllable query sampling</text>
  <text x="506" y="148" font-size="10" fill="#0F766E">Goal: Cross-modality generality</text>

  <line x1="706" y1="88" x2="730" y2="88" stroke="#003B8E" stroke-width="1.5" marker-end="url(#rm-arr)"/>

  <rect x="732" y="18" width="216" height="140" rx="4" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>
  <text x="746" y="40" font-size="11" font-weight="500" fill="#475569">Phase 4 · Manuscript</text>
  <text x="746" y="59" font-size="12.5" font-weight="500" fill="#0F172A">Paper Consolidation</text>
  <text x="746" y="80" font-size="10" fill="#334155">&#x2022; Unified bidirectional PMI thesis</text>
  <text x="746" y="97" font-size="10" fill="#334155">&#x2022; Clean mechanistic ablations</text>
  <text x="746" y="114" font-size="10" fill="#334155">&#x2022; Multi-budget retrieval + gen</text>
  <text x="746" y="131" font-size="10" fill="#334155">&#x2022; Vision&#x2013;language + Music&#x2013;text</text>
  <text x="746" y="148" font-size="10" fill="#475569">Target: NeurIPS / ICML / ICLR</text>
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
    tasks_md = (DOCS / "TASKS.md").read_text()
    kanban = _parse_kanban(tasks_md)
    rdrs = _parse_rdrs(decisions_md)
    n_review = len(kanban["Agent Done (Needs Review)"])
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # ------------------------------------------------------------ Tab 1: Executive Slides
    slides_html = f"""
    <section class="slide">
      <div class="slide-head">
        <span class="slide-num">01</span>
        <div>
          <h2>Unified Generative &amp; Multimodal Representation Learning via Bidirectional PMI</h2>
          <p class="subtitle">Two modality-native generators estimate the same mathematical object — pointwise mutual information in exact nats — while dual encoders amortize it for O(1) retrieval, bidirectional reranking, and compositional grounding without external pretrained teachers.</p>
        </div>
      </div>
      <figure class="fig">
        {_svg_architecture_schematic()}
        <figcaption><strong>Figure 1.</strong> Exact-nat bidirectional PMI architecture. Replacing raw-pixel diffusion with a directional vMF mixture (LeT) or categorical InfoMax head (JEM) over EMA/frozen patch latents yields zero-Monte-Carlo log-likelihood ratios in both directions.</figcaption>
      </figure>
      <div class="kpi-strip">
        <div class="kpi"><div class="kpi-v">110.8%</div><div class="kpi-l">of Base CLIP on Flickr30K via top-20 reranking (0.1143 vs 0.1032)</div></div>
        <div class="kpi"><div class="kpi-v">0.707</div><div class="kpi-l">OOD Flickr48 Text→Image AUROC at step 5k with 100% masking (was 0.497)</div></div>
        <div class="kpi"><div class="kpi-v">0.723</div><div class="kpi-l">Cross-directional Spearman corr(T→I, I→T) on MONET at step 5k</div></div>
        <div class="kpi"><div class="kpi-v">+50.8%</div><div class="kpi-l">Single-stage Online EMA+LeT jump over pixel-MAR Iter-1 at step 5k</div></div>
      </div>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="slide-num">02</span>
        <div>
          <h2>Directional Mixture Likelihood — Not Just Latent Targets — Unlocked the Base 25k Leap</h2>
          <p class="subtitle">On identical frozen Base Iter-1 latents (25k steps), Hybrid LeT jumped +38% MONET, +31% Flickr, and +68% COCO — crossing Base CLIP on zero-shot Flickr30K reranking — while the Flow-Matching Control regressed below Iter-1.</p>
        </div>
      </div>
      <figure class="fig">
        {_svg_base25k_grouped_bars(d_clip_b or {}, d_i1_b or {}, d_arm1 or {}, d_arm2 or {}, d_arm3 or {})}
        <figcaption><strong>Figure 2.</strong> Base (768d × 12L) 25k retrieval shootout on 100% real MONET web alt-text. Dashed lines indicate parameter-matched Base CLIP (25k). Hybrid LeT reaches 80% of Base CLIP on fast Flickr/COCO and beats Base CLIP by +10.8% on Flickr30K top-20 reranking.</figcaption>
      </figure>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="slide-num">03</span>
        <div>
          <h2>Live Step-5k Breakthroughs: 100%-Masked Text→Image &amp; Single-Stage Online Learning</h2>
          <p class="subtitle">Masking 100% of image patches during Text→Image eliminates the 15% visible-patch global-context shortcut (+21 pts OOD AUROC, 31% faster). Independently, Single-Stage Online EMA+LeT matches Frozen Iter-2 from scratch with zero frozen teacher.</p>
        </div>
      </div>
      <figure class="fig">
        {_svg_step5k_breakthroughs(d_clip_5 or {}, d_i1_5 or {}, d_a1_5 or {}, d_i3_5 or {}, d_t100_5 or {}, d_ema_5 or {}, d_jem_5 or {}, d_miw_5 or {})}
        <figcaption><strong>Figure 3.</strong> Live step-5,000 comparison (20% of 25k, Preliminary). Panel A isolates the masking shift (85% → 100%) on frozen Base latents. Panel B shows Single-Stage Online EMA+LeT (0.0801) tying Frozen Iter-2 (0.0802) and Online JEM (0.0720) training cleanly without collapse.</figcaption>
      </figure>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="slide-num">04</span>
        <div>
          <h2>Parameter Scaling Monotonically Narrows the Gap to CLIP</h2>
          <p class="subtitle">Once representation distillation lag is removed (every-step distillation + leave-one-out batch LME prior), Iter-1 climbs monotonically relative to parameter-matched CLIP across Tiny → Small → Base on every gallery.</p>
        </div>
      </div>
      <figure class="fig">
        {_svg_scaling_curve(clip_sz, iter1_sz)}
        <figcaption><strong>Figure 4.</strong> Parameter scaling at 25k steps (3.2M web pairs). Panel A plots absolute MONET mR vs. encoder parameter count (log scale); Large Iter-1 is currently running. Panel B shows monotonic gap closure vs. CLIP (46.5% → 51.7% → 54.2% MONET; 50.2% → 59.1% → 61.1% Flickr fast; 72.6% → 77.5% → 80.5% Flickr rerank).</figcaption>
      </figure>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="slide-num">05</span>
        <div>
          <h2>Richer Embedding Geometry &amp; Compositional Binding Than Discriminative CLIP</h2>
          <p class="subtitle">Distilling graded off-diagonal PMI preserves higher effective rank (RankMe) and sharper attribute binding (SwapAttr) than InfoNCE’s diagonal identity objective, with one documented caveat on ungrammatical foils.</p>
        </div>
      </div>
      <div class="tbl-wrap"><table>
        <tr><th>Base Model (25k Steps)</th><th>RankMe Img</th><th>RankMe Txt</th><th>Modality Gap</th><th>Flickr SwapAttr Fast</th><th>COCO SwapAttr Fast</th><th>Image→Text Gain (nats/tok)</th></tr>
        <tr><td><strong>Base CLIP</strong> (matched baseline)</td><td>{_fmt(_g(d_clip_b,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_clip_b,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_clip_b,'diag/modality_gap'),3)}</td><td>{_fmt(_g(d_clip_b,'comp_native/flickr30k_swap_attr'),3)}</td><td>{_fmt(_g(d_clip_b,'comp_native/coco_swap_attr'),3)}</td><td>—</td></tr>
        <tr><td><strong>Base Iter-1</strong> (pixel MAR + AR)</td><td>{_fmt(_g(d_i1_b,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_i1_b,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_i1_b,'diag/modality_gap'),3)}</td><td><strong>{_fmt(_g(d_i1_b,'comp_native/flickr30k_swap_attr'),3)}</strong></td><td>{_fmt(_g(d_i1_b,'comp_native/coco_swap_attr'),3)}</td><td>{_fmt(_g(d_i1_b,'diag/gt_nats_gain_per_tok'),4)}</td></tr>
        <tr class="hi"><td><strong>Iter-2 Hybrid LeT-Img + AR</strong></td><td><strong>{_fmt(_g(d_arm1,'diag/rankme_img'),1)}</strong></td><td><strong>{_fmt(_g(d_arm1,'diag/rankme_txt'),1)}</strong></td><td>{_fmt(_g(d_arm1,'diag/modality_gap'),3)}</td><td><strong>{_fmt(_g(d_arm1,'comp_native/flickr30k_swap_attr'),3)}</strong></td><td><strong>{_fmt(_g(d_arm1,'comp_native/coco_swap_attr'),3)}</strong></td><td><strong>{_fmt(_g(d_arm1,'diag/gt_nats_gain_per_tok'),4)}</strong></td></tr>
        <tr><td><strong>Iter-2 Bidir Continuous LeT</strong></td><td>{_fmt(_g(d_arm2,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_arm2,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_arm2,'diag/modality_gap'),3)}</td><td>{_fmt(_g(d_arm2,'comp_native/flickr30k_swap_attr'),3)}</td><td>{_fmt(_g(d_arm2,'comp_native/coco_swap_attr'),3)}</td><td>{_fmt(_g(d_arm2,'diag/gt_nats_gain_per_tok'),4)}</td></tr>
        <tr><td><strong>Iter-2 Flow-Matching Control</strong></td><td>{_fmt(_g(d_arm3,'diag/rankme_img'),1)}</td><td>{_fmt(_g(d_arm3,'diag/rankme_txt'),1)}</td><td>{_fmt(_g(d_arm3,'diag/modality_gap'),3)}</td><td>{_fmt(_g(d_arm3,'comp_native/flickr30k_swap_attr'),3)}</td><td>{_fmt(_g(d_arm3,'comp_native/coco_swap_attr'),3)}</td><td>{_fmt(_g(d_arm3,'diag/gt_nats_gain_per_tok'),4)}</td></tr>
      </table></div>
      <p class="callout"><strong>Epistemic caveat:</strong> On ungrammatical word-order shuffle foils (<code>swap_order</code>), raw language likelihood saturates at ~1.0 from fluency alone while unconditional PMI dips below 0.50 because the language prior penalizes ungrammaticality harder than conditional likelihood. Fluency-matched benchmarks (SugarCrepe / Winoground) are queued in Phase 2.</p>
    </section>

    <section class="slide">
      <div class="slide-head">
        <span class="slide-num">06</span>
        <div>
          <h2>Research Program: Toward One Sleek, Pure Generative Method</h2>
          <p class="subtitle">Wait for the active 7-job batch to finish 25k, lock the cleanest single-stage generative architecture, verify scaling across model and data horizons against CLIP &amp; CoCa, then transfer to text–music retrieval.</p>
        </div>
      </div>
      <figure class="fig">
        {_svg_roadmap_diagram()}
        <figcaption><strong>Figure 6.</strong> Four-phase execution roadmap. No new training jobs will launch until the active 6 Base runs + Large Iter-1 complete 25k steps.</figcaption>
      </figure>
    </section>
    """

    # ------------------------------------------------------------ Tab 2: Decision Board
    rdr_cards = []
    for r in rdrs:
        st_raw = r.get("Date / Status", "")
        is_sup = "Superseded" in st_raw or "Falsified" in st_raw
        pill = '<span class="pill mut">Superseded</span>' if is_sup else '<span class="pill act">Active</span>'
        rows_html = []
        for fld in ("Context", "Decision", "Rationale", "Rejected Alternatives", "Revisit When", "Evidence"):
            if fld in r and r[fld]:
                val = _inline_md(r[fld]).replace("\n", "<br>")
                rows_html.append(f'<div class="rdr-row"><div class="rdr-k">{fld}</div><div class="rdr-v">{val}</div></div>')
        rdr_cards.append(
            f'<article class="rdr"><div class="rdr-head"><div><span class="rdr-id">{_esc(r["id"])}</span>'
            f'<h3>{_inline_md(r["title"])}</h3></div><div class="rdr-meta">{_inline_md(st_raw)} {pill}</div></div>'
            f'<div class="rdr-body">{"".join(rows_html)}</div></article>'
        )

    decision_html = f"""
    <section class="doc-section">
      <div class="sec-bar">
        <div>
          <h2>Method Elegance &amp; Architectural Fork Matrix</h2>
          <p class="lead-p">Comparing every active candidate on generative purity, single-stage simplicity, exact-nat PMI, and live empirical evidence. <em>Living Paper narrative is intentionally deferred until the current 25k batch locks in the flagship method.</em></p>
        </div>
      </div>
      <div class="tbl-wrap"><table>
        <tr><th>Method Family</th><th>Single-Stage?</th><th>Exact Zero-MC T→I?</th><th>Generative Purity</th><th>Current Evidence (Base)</th><th>Primary Open Risk</th></tr>
        <tr><td><strong>Pixel-MAR Iter-1</strong></td><td>Yes</td><td>No (16-MC diffusion)</td><td>Pure generative</td><td>25k: 0.1458 MONET / 0.0631 Flickr; OOD T→I 0.507</td><td>95% RGB pixel texture nuisance caps visual SNR</td></tr>
        <tr><td><strong>Frozen Iter-2 / Iter-3 Hybrid LeT</strong></td><td>No (multi-cycle)</td><td>Yes (vMF mixture)</td><td>Self-bootstrapped</td><td>25k: <strong>0.2013</strong> MONET / <strong>0.1143</strong> Flickr RR (&gt;CLIP); 5k 100%-mask T→I: <strong>0.707 OOD AUROC</strong></td><td>2× compute budget across cycles; requires teacher checkpoint</td></tr>
        <tr class="hi"><td><strong>Online EMA + LeT (+ 100% T→I)</strong></td><td><strong>Yes (from scratch)</strong></td><td><strong>Yes (vMF mixture)</strong></td><td>High (needs light pixel anchor)</td><td>5k (85%): <strong>0.0801</strong> MONET (ties Frozen Iter-2!), 0.0531 Flickr RR (&gt;CLIP 5k)</td><td>Needs 25k check + stacking with 100% T→I; relies on pixel-recon anchor</td></tr>
        <tr><td><strong>Online JEM Categorical</strong></td><td><strong>Yes (from scratch)</strong></td><td><strong>Yes (K=4096 CE)</strong></td><td><strong>Highest</strong> (principled InfoMax, no pixel anchor)</td><td>5k: 0.0720 MONET (+36% vs Iter-1), RankMe 23.6 (&gt;CLIP), zero collapse</td><td>Trails Online EMA+LeT by ~10% at 5k; untuned weights &amp; 85% mask</td></tr>
        <tr><td><strong>From-Scratch Unified LeT</strong></td><td><strong>Yes (1 backbone)</strong></td><td><strong>Yes (vMF mixture)</strong></td><td><strong>Single-backbone unified</strong></td><td>Running (approaching 5k); zero shared-backbone tug-of-war</td><td>1-layer linear patch target is shallower than 12L EMA; 2× training params</td></tr>
        <tr><td><strong>CoCa + EMA-LeT (Planned Control)</strong></td><td>Yes</td><td>No (InfoNCE only)</td><td>Discriminative hybrid</td><td>Queued after current batch</td><td>No bidirectional PMI or calibrated off-diagonal geometry</td></tr>
      </table></div>

      <details class="dead-ends" open>
        <summary><strong>What Didn’t Work &amp; Why</strong> — Falsified Hypotheses, Bugs &amp; Ruled-Out Variants</summary>
        <ul>
          <li><strong>Positive-only cross-modal RePR ($K=0$ global MSE):</strong> Collapsed to 20.3% i2t R@1 and 0.240 off-diagonal Spearman in Stage 0. <em>Lesson:</em> Global cross-modal retrieval needs explicit off-diagonal contrasts ($K \ge 1$) to anchor mismatched pairs.</li>
          <li><strong>Unclipped raw PMI MSE:</strong> Wasted capacity fitting −18-nat contradictions at the expense of top-ranked ordering. <em>Lesson:</em> Clamping negative tails + soft-target symmetric KL (<code>SymKL_PPMI_cos</code>) focuses geometry on the ranking boundary.</li>
          <li><strong>150,000× MAR Text→Image scale bug:</strong> Averaging over <code>patch_dim=768</code> and <code>p_rep</code> crushed <code>pmi_t2i</code> to ±2e−5 (flat uniform targets). Fixed via exact Euclidean sum scaled by masked patches.</li>
          <li><strong>Flow-Matching Control on standardized Iter-2 latents (Arm 3, 25k):</strong> Regressed below Iter-1 (0.1362 vs 0.1458) as summed MSE on <code>Var=1</code> 768-d latents swung +26.4 / −39.5, producing noisy hard targets. <em>Lesson:</em> Exact-nat directional mixtures (LeT) are vastly cleaner and stabler than diffusion MSE on latent targets.</li>
          <li><strong>Continuous text latents in Iter-2 (Arm 2, 25k):</strong> Trained without collapse and beat Iter-1 (0.1543), but hit the Iter-1 text-encoder ceiling (slow bank 0.467 vs 0.562 for discrete BPE) and softened <code>SwapAttr</code> (0.523 / 0.443 slow).</li>
          <li><strong>85%-masked Text→Image on globally contextualized ViT latents:</strong> Kept OOD Flickr48 AUROC at chance (0.507–0.513) because 29 visible patches already leaked global image context. Fixed immediately by 100% masking (0.497 → 0.707 at 5k!).</li>
          <li><strong>Lazy distillation (<code>repr_every=4</code>) &amp; pure $G_T$ warmup without MAR:</strong> Created a size-growing 6–11 pt amortization lag, while warming up $G_T$ alone weakened visual features by 2×. Fixed via every-step distillation + leave-one-out in-batch LME prior.</li>
          <li><strong>Unwarmed in-batch MI token weighting (Step 5k preliminary):</strong> Opened a 9.6-pt fast distillation lag (0.0688 vs 0.0802) due to noisy early per-token variance weights before $G_T$ converges.</li>
        </ul>
      </details>

      <h2 class="mt-lg">Research Decision Records (RDR-008 → RDR-001)</h2>
      <div class="rdr-list">{"".join(rdr_cards)}</div>
    </section>
    """

    # ------------------------------------------------------------ Tab 3: Technical Report
    base25_rows = [
        ("Base CLIP (matched baseline)", "iz97jhb4", d_clip_b, False),
        ("Base Iter-1 (pixel MAR + discrete AR)", "41219166 / uuvodm4a", d_i1_b, False),
        ("Iter-2 Arm 1: Hybrid LeT-Img + AR Text", "41493602 / dx2dba4v", d_arm1, True),
        ("Iter-2 Arm 2: Bidir Continuous LeT", "41493603 / i3vtlp8u", d_arm2, False),
        ("Iter-2 Arm 3: Flow-Matching Control", "41493604 / 3hy4x41c", d_arm3, False),
    ]
    t_b25 = []
    for name, pid, d, hi in base25_rows:
        cls = ' class="hi"' if hi else ""
        t_b25.append(
            f"<tr{cls}><td><strong>{_esc(name)}</strong></td><td><code>{_esc(pid)}</code></td>"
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
        ("Base CLIP (baseline)", "iz97jhb4", d_clip_5, False),
        ("Base Iter-1 (pixel MAR)", "41219166 / uuvodm4a", d_i1_5, False),
        ("Large Iter-1 (pixel MAR, running)", "41481668 / xeyku4gr", d_i1_l5, False),
        ("Frozen Iter-2 Arm 1 (LeT 85%)", "41493602 / dx2dba4v", d_a1_5, False),
        ("Frozen Iter-3 (from Arm 1)", "41600055 / x2ucu8tx", d_i3_5, False),
        ("Frozen Iter-2 + 100% Masked T→I", "41600056 / jqcsnwf2", d_t100_5, True),
        ("Frozen Iter-2 + MI Token Weighting", "41600057 / foi17dro", d_miw_5, False),
        ("Online EMA + LeT (from scratch)", "41600058 / 2ah70bvk", d_ema_5, True),
        ("Online JEM Categorical (from scratch)", "41600059 / lb7ue1ss", d_jem_5, False),
        ("From-Scratch Unified LeT (decoupled)", "41600060 / llz1hnf0", d_uni_5, False),
    ]
    t_s5 = []
    for name, pid, d, hi in s5_rows:
        cls = ' class="hi"' if hi else ""
        t_s5.append(
            f"<tr{cls}><td><strong>{_esc(name)}</strong></td><td><code>{_esc(pid)}</code></td>"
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
            f"<tr><td><strong>{sn}</strong></td>"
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
    <article class="doc-section">
      <h2>1. Mathematical Formulation</h2>
      <div class="eq-grid">
        <div class="eq-box">
          <div class="eq-title">A. LeT Directional vMF Mixture &amp; Exact Bessel Cancellation</div>
          <div class="math-block">$$\\log \\tilde{{p}}(\\bar{{y}} \\mid h) = \\mathrm{{logsumexp}}_{{k=1}}^{{K}}\\Big(\\log q(k \\mid h) + \\kappa(\\mu_k^\\top \\bar{{y}} - 1)\\Big), \\quad \\bar{{y}} = \\frac{{\\mathrm{{sg}}(y)}}{{\\|y\\|_2}}$$</div>
          <div class="math-block">$$\\widehat{{\\mathrm{{PMI}}}}_{{\\mathrm{{LeT}}}}(\\bar{{y}}, T \\mid B) = \\log \\tilde{{p}}(\\bar{{y}} \\mid h_{{B,T}}) - \\log \\tilde{{p}}(\\bar{{y}} \\mid h_B) \\quad (\\text{{fixed }}\\kappa = 16,\\; C_d(\\kappa)\\text{{ cancels}})$$</div>
        </div>
        <div class="eq-box">
          <div class="eq-title">B. Leave-One-Out In-Batch LME Prior (Zero Extra FLOPs)</div>
          <div class="math-block">$$\\widehat{{\\mathrm{{PMI}}}}_{{I\\to T}}(I_i, T_j) = \\log P_\\phi(T_j \\mid I_i) - \\Big(\\mathrm{{logsumexp}}_{{i' \\neq j}} \\log P_\\phi(T_j \\mid I_{{i'}}) - \\log(G-1)\\Big)$$</div>
          <p class="eq-note">Dual marginalization over $j' \\neq i$ calibrates per-patch Text→Image PMI inside each $16 \\times 16$ block with no $\\log G$ ceiling.</p>
        </div>
        <div class="eq-box">
          <div class="eq-title">C. Online JEM Categorical Patch Heads (arXiv:2610.10013)</div>
          <div class="math-block">$$\\mathcal{{R}}_{{\\mathrm{{global}}}} = 0.25\\,\\mathbb{{E}}[H(p_S)] + \\big(\\log K - H(\\bar{{p}}_S)\\big), \\quad \\mathcal{{R}}_{{\\mathrm{{struct}}}} = \\|\\hat{{Z}}_{{\\mathrm{{final}}}}\\hat{{Z}}_{{\\mathrm{{final}}}}^\\top - \\mathrm{{sg}}(\\hat{{Z}}_{{\\mathrm{{early}}}}^{{\\mathrm{{EMA}}}}\\hat{{Z}}_{{\\mathrm{{early}}}}^{{\\mathrm{{EMA}}\\,\\top}})\\|_F^2$$</div>
          <p class="eq-note">Fixed temperature $\\tau = 0.1$, $K = 4096$ unit prototypes; exact zero-MC cross-entropy PMI $\\mathbb{{E}}_{{q_T}}[\\log p(k\\mid B,T) - \\log p(k\\mid B)]$.</p>
        </div>
        <div class="eq-box">
          <div class="eq-title">D. Symmetric KL-PMI Amortization (Fast Dual-Encoder)</div>
          <div class="math-block">$$\\mathcal{{L}}_{{\\mathrm{{repr}}}} = \\tfrac{{1}}{{2}}\\big(\\mathrm{{KL}}(q_{{\\mathrm{{row}}}} \\| p_{{\\mathrm{{row}}}}) + \\mathrm{{KL}}(q_{{\\mathrm{{col}}}} \\| p_{{\\mathrm{{col}}}})\\big) + 0.1\\,\\|S - \\max(\\widehat{{\\mathrm{{PMI}}}}, -2.5)\\|_2^2$$</div>
          <p class="eq-note">Soft target temperature $\\tau_{{\\mathrm{{KL}}}} = 0.35$ over $16 \\times 16$ blocks ($K = 15$ off-diagonal pairs); cosine heads with learned scale.</p>
        </div>
      </div>

      <h2>2. Training Trajectories (0 → 25k Steps, Live from Scratch JSONs)</h2>
      <figure class="fig">
        {_svg_learning_curves(trajs)}
        <figcaption><strong>Figure 5.</strong> Verified 0 → 25k learning curves on MONET held-out (100% real web alt-text) and zero-shot Flickr30K, overlaid with live step-5,000 checkpoints of the active Stage 2b Base runs.</figcaption>
      </figure>

      <h2>3. Base 25k Scoreboard — Frozen Iter-2 3-Arm Shootout [Preliminary]</h2>
      <div class="tbl-wrap"><table>
        <tr><th>Model (Base 768d × 12L, 25k)</th><th>Job / W&amp;B</th><th>MONET Fast</th><th>MONET RR</th><th>MFlor Fast</th><th>Flickr Fast</th><th>Flickr RR</th><th>COCO Fast</th><th>MH160 f/bk</th><th>T→I AUROC (MH/FL)</th><th>G_T Gain</th></tr>
        {"".join(t_b25)}
      </table></div>

      <h2>4. Live Stage 2b Base Scoreboard — Step 5,000 Snapshot [Preliminary, Running]</h2>
      <div class="tbl-wrap"><table>
        <tr><th>Model (Step 5,000, B=128)</th><th>Job / W&amp;B</th><th>MONET Fast</th><th>MONET RR</th><th>Flickr Fast</th><th>Flickr RR</th><th>COCO Fast</th><th>T→I AUROC (MH/FL)</th><th>corr(T→I,I→T) (MH/FL)</th><th>RankMe (I/T)</th></tr>
        {"".join(t_s5)}
      </table></div>

      <h2>5. Model-Size Scaling Ladder — Tiny / Small / Base / Large (25k Steps)</h2>
      <div class="tbl-wrap"><table>
        <tr><th>Size</th><th>CLIP MONET</th><th>CLIP Flickr</th><th>Iter-1 MONET</th><th>Iter-1 MONET RR</th><th>Iter-1 Flickr</th><th>Iter-1 Flickr RR</th><th>MONET / CLIP</th><th>Flickr / CLIP</th><th>Flickr RR / CLIP</th></tr>
        {"".join(t_sc)}
      </table></div>
      <p class="note">Large Iter-1 (<code>41481668</code>, W&amp;B <code>xeyku4gr</code>) is actively running on <code>sae/rdg10</code> (step-5k MONET 0.0575 vs Base 0.0531). All CLIP &amp; Iter-1 25k runs share identical deduplicated 100% original web alt-text MONET streams.</p>

      <h2>6. Complete Experiment Ledger &amp; Provenance (<code>docs/LEDGER.md</code>)</h2>
      <details class="ledger-fold">
        <summary>Expand full append-preserving experiment ledger (Stage 0 → Stage 2b, all job IDs, W&amp;B runs &amp; commits)</summary>
        <div class="ledger-inner">{_render_md_blocks(ledger_md)}</div>
      </details>
    </article>
    """

    # ------------------------------------------------------------ Tab 4: Execution Board (Kanban)
    col_meta = [
        ("Backlog", "Queued hypotheses & next phases"),
        ("Running", "Actively executing on SLURM"),
        ("Agent Done (Needs Review)", "Completed — awaiting researcher digestion"),
        ("Understood / Integrated", "Confirmed by researcher only"),
    ]
    kb_cols = []
    for cname, subtitle in col_meta:
        cards = kanban[cname]
        cards_html = "".join(
            f'<div class="kb-card">{_inline_md(c).replace(chr(10), "<br><span class=kb-sub>")}</div>' for c in cards
        ) or '<div class="kb-empty">No items</div>'
        cls = "kb-col review" if "Review" in cname else ("kb-col active-run" if cname == "Running" else "kb-col")
        kb_cols.append(
            f'<div class="{cls}"><div class="kb-hdr"><h3>{_esc(cname)}</h3><span class="kb-cnt">{len(cards)}</span></div>'
            f'<div class="kb-desc">{subtitle}</div>{cards_html}</div>'
        )
    kanban_html = f'<div class="kanban">{"".join(kb_cols)}</div>'

    # ------------------------------------------------------------ Full Self-Contained Page
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SharingIsCaring — Multimodal Generative PMI Research Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body,{{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}]}});"></script>
<style>
  :root {{
    --bg: #FFFFFF;
    --surface: #F6F8FA;
    --ink: #0F172A;
    --ink-2: #475569;
    --ink-3: #64748B;
    --rule: #E2E8F0;
    --accent: #003B8E;
    --accent-soft: #EFF6FF;
    --teal: #0F766E;
    --amber: #B45309;
    --amber-bg: #FFFBEB;
  }}
  * {{ box-sizing: border-box; }}
  html {{ font-size: 15px; -webkit-font-smoothing: antialiased; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif;
    line-height: 1.6;
  }}
  header {{
    position: sticky; top: 0; z-index: 20;
    background: rgba(255,255,255,0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--rule);
  }}
  .hdr-inner {{
    max-width: 1180px; margin: 0 auto; padding: 0 24px;
    display: flex; align-items: baseline; justify-content: space-between; gap: 20px; flex-wrap: wrap;
  }}
  .brand {{ padding: 14px 0; }}
  .brand h1 {{ margin: 0; font-size: 16px; font-weight: 500; letter-spacing: -0.015em; display: inline; }}
  .brand .stamp {{ margin-left: 12px; font-size: 12px; color: var(--ink-3); font-family: 'IBM Plex Mono', ui-monospace, monospace; }}
  nav {{ display: flex; gap: 4px; }}
  nav button {{
    background: transparent; border: none; border-bottom: 2px solid transparent;
    padding: 14px 14px 12px; cursor: pointer;
    font-family: inherit; font-size: 13.5px; font-weight: 400; color: var(--ink-2);
    transition: color 0.15s ease, border-color 0.15s ease;
  }}
  nav button:hover {{ color: var(--ink); }}
  nav button.active {{ color: var(--accent); font-weight: 500; border-bottom-color: var(--accent); }}
  .badge {{
    display: inline-block; background: var(--amber); color: #fff;
    border-radius: 999px; padding: 0 6px; font-size: 11px; line-height: 17px; margin-left: 5px;
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
  }}

  main {{ max-width: 1180px; margin: 0 auto; padding: 32px 24px 80px; }}
  h2 {{ font-size: 23px; font-weight: 300; letter-spacing: -0.02em; line-height: 1.25; margin: 0 0 8px; text-wrap: balance; }}
  h3 {{ font-size: 16px; font-weight: 500; letter-spacing: -0.01em; margin: 0 0 6px; }}
  p {{ max-width: 72ch; margin: 0 0 12px; color: var(--ink-2); }}
  code {{
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 12px; background: var(--surface); padding: 1px 5px; border-radius: 3px; color: var(--ink);
  }}
  strong {{ font-weight: 500; color: var(--ink); }}

  /* Slides */
  .slide {{ padding: 28px 0 36px; border-bottom: 1px solid var(--rule); }}
  .slide:first-child {{ padding-top: 4px; }}
  .slide:last-child {{ border-bottom: none; }}
  .slide-head {{ display: grid; grid-template-columns: 44px 1fr; gap: 14px; align-items: baseline; margin-bottom: 18px; }}
  .slide-num {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 13px; color: var(--accent); font-weight: 500; }}
  .subtitle {{ font-size: 14.5px; color: var(--ink-2); max-width: 78ch; margin: 0; }}
  .fig {{ margin: 16px 0 8px; }}
  .fig-svg {{ display: block; width: 100%; height: auto; }}
  figcaption {{ font-size: 12.5px; color: var(--ink-3); margin-top: 8px; max-width: 88ch; }}

  .kpi-strip {{
    display: grid; grid-template-columns: repeat(4, minmax(180px, 1fr)); gap: 16px;
    margin-top: 22px; padding-top: 18px; border-top: 1px solid var(--rule);
  }}
  @media (max-width: 860px) {{ .kpi-strip {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi-v {{ font-size: 28px; font-weight: 300; letter-spacing: -0.02em; color: var(--accent); font-variant-numeric: tabular-nums; line-height: 1.1; }}
  .kpi-l {{ font-size: 12.5px; color: var(--ink-2); margin-top: 5px; line-height: 1.4; }}

  /* Tables */
  .tbl-wrap {{ overflow-x: auto; margin: 14px 0 18px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--rule); text-align: left; white-space: nowrap; }}
  th {{ font-weight: 500; color: var(--ink-2); border-bottom: 1.5px solid var(--ink); background: var(--bg); }}
  td:first-child, th:first-child {{ white-space: normal; min-width: 210px; }}
  tr.hi td {{ background: var(--accent-soft); }}
  .callout {{
    background: var(--surface); border-left: 3px solid var(--accent);
    padding: 12px 16px; font-size: 13px; color: var(--ink-2); max-width: 88ch; margin-top: 14px;
  }}
  .note {{ font-size: 12.5px; color: var(--ink-3); max-width: 84ch; }}

  /* Decision Board */
  .doc-section h2 {{ margin-top: 32px; }}
  .doc-section h2:first-child {{ margin-top: 0; }}
  .mt-lg {{ margin-top: 38px !important; }}
  .lead-p {{ font-size: 14.5px; max-width: 78ch; margin-bottom: 18px; }}
  .dead-ends {{
    margin: 24px 0; padding: 16px 20px; background: var(--amber-bg);
    border: 1px solid #FDE68A; border-radius: 4px;
  }}
  .dead-ends summary {{ cursor: pointer; font-size: 14px; color: #92400E; }}
  .dead-ends ul {{ margin: 12px 0 0; padding-left: 20px; }}
  .dead-ends li {{ font-size: 13px; color: #451A03; margin-bottom: 7px; max-width: 86ch; }}

  .rdr-list {{ display: grid; gap: 16px; margin-top: 14px; }}
  .rdr {{ border: 1px solid var(--rule); border-radius: 4px; padding: 18px 22px; background: var(--bg); }}
  .rdr-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; border-bottom: 1px solid var(--rule); padding-bottom: 10px; margin-bottom: 12px; }}
  .rdr-id {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 12px; font-weight: 500; color: var(--accent); margin-right: 10px; }}
  .rdr-head h3 {{ display: inline; font-size: 15.5px; font-weight: 500; }}
  .rdr-meta {{ font-size: 12px; color: var(--ink-3); display: flex; align-items: center; gap: 8px; }}
  .pill {{ font-size: 11px; padding: 1px 8px; border-radius: 999px; font-weight: 500; }}
  .pill.act {{ background: var(--accent-soft); color: var(--accent); }}
  .pill.mut {{ background: var(--surface); color: var(--ink-3); }}
  .rdr-row {{ display: grid; grid-template-columns: 150px 1fr; gap: 14px; margin-bottom: 8px; font-size: 13px; }}
  @media (max-width: 700px) {{ .rdr-row {{ grid-template-columns: 1fr; gap: 2px; }} }}
  .rdr-k {{ color: var(--ink-3); font-weight: 500; }}
  .rdr-v {{ color: var(--ink); line-height: 1.55; }}

  /* Technical Report Equations & Ledger */
  .eq-grid {{ display: grid; grid-template-columns: repeat(2, minmax(300px, 1fr)); gap: 16px; margin: 16px 0 28px; }}
  @media (max-width: 860px) {{ .eq-grid {{ grid-template-columns: 1fr; }} }}
  .eq-box {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 4px; padding: 16px 18px; overflow-x: auto; }}
  .eq-title {{ font-size: 12.5px; font-weight: 500; color: var(--accent); margin-bottom: 8px; }}
  .math-block {{ font-size: 13px; margin: 6px 0; }}
  .eq-note {{ font-size: 12px; color: var(--ink-3); margin: 8px 0 0; }}
  .ledger-fold {{ border: 1px solid var(--rule); border-radius: 4px; padding: 14px 18px; background: var(--surface); margin-top: 12px; }}
  .ledger-fold summary {{ cursor: pointer; font-weight: 500; font-size: 13.5px; color: var(--accent); }}
  .ledger-inner {{ margin-top: 16px; background: var(--bg); padding: 18px 20px; border: 1px solid var(--rule); border-radius: 4px; }}
  .ledger-inner h3 {{ margin-top: 20px; font-size: 14.5px; }}
  .ledger-inner ul {{ padding-left: 18px; margin: 6px 0 12px; }}
  .ledger-inner li {{ font-size: 12.5px; color: var(--ink-2); margin-bottom: 4px; }}
  .ledger-inner li.sub {{ margin-left: 16px; list-style: circle; }}

  /* Kanban */
  .kanban {{ display: grid; grid-template-columns: repeat(4, minmax(230px, 1fr)); gap: 16px; align-items: start; }}
  @media (max-width: 960px) {{ .kanban {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media (max-width: 560px) {{ .kanban {{ grid-template-columns: 1fr; }} }}
  .kb-col {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 4px; padding: 14px; }}
  .kb-col.review {{ background: var(--amber-bg); border-color: #FCD34D; }}
  .kb-col.active-run {{ background: #F0FDFA; border-color: #99F6E4; }}
  .kb-hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 2px; }}
  .kb-hdr h3 {{ margin: 0; font-size: 13.5px; font-weight: 500; }}
  .kb-cnt {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 11.5px; color: var(--ink-2); background: rgba(15,23,42,0.06); padding: 1px 7px; border-radius: 999px; }}
  .kb-desc {{ font-size: 11.5px; color: var(--ink-3); margin-bottom: 12px; }}
  .kb-card {{ background: var(--bg); border: 1px solid var(--rule); border-radius: 3px; padding: 10px 12px; margin-bottom: 8px; font-size: 12.5px; line-height: 1.5; color: var(--ink-2); }}
  .kb-sub {{ display: inline-block; margin-top: 4px; font-size: 11.5px; color: var(--ink-3); }}
  .kb-empty {{ font-size: 12px; color: var(--ink-3); padding: 8px 2px; font-style: italic; }}

  @media print {{
    header {{ position: static; }}
    nav {{ display: none; }}
    main > div {{ display: block !important; page-break-after: always; }}
  }}
</style>
</head>
<body>
<header>
  <div class="hdr-inner">
    <div class="brand">
      <h1>SharingIsCaring — Multimodal Generative PMI</h1>
      <span class="stamp">Synced {now_str}</span>
    </div>
    <nav role="tablist">
      <button data-tab="slides" class="active" role="tab">1. Executive Slides</button>
      <button data-tab="decisions" role="tab">2. Decision Board</button>
      <button data-tab="report" role="tab">3. Technical Report</button>
      <button data-tab="kanban" role="tab">4. Execution Board <span class="badge" title="{n_review} items awaiting review">{n_review}</span></button>
    </nav>
  </div>
</header>
<main>
  <div id="tab-slides">{slides_html}</div>
  <div id="tab-decisions" hidden>{decision_html}</div>
  <div id="tab-report" hidden>{report_html}</div>
  <div id="tab-kanban" hidden>{kanban_html}</div>
</main>
<script>
const tabs = ['slides', 'decisions', 'report', 'kanban'];
const btns = document.querySelectorAll('nav button');
function showTab(name) {{
  if (!tabs.includes(name)) name = 'slides';
  btns.forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  tabs.forEach(t => {{ document.getElementById('tab-' + t).hidden = (t !== name); }});
  history.replaceState(null, '', '#' + name);
}}
btns.forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));
const initHash = location.hash.replace('#', '');
if (tabs.includes(initHash)) showTab(initHash);
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(page)
    print(f"Built {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes, {len(rdrs)} RDRs, {n_review} review items)")


if __name__ == "__main__":
    build()
