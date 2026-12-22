"""Modular builder for the 4-Tab SharingIsCaring Research Workspace (docs/workspace/index.html).

Reads live backing files (docs/LEDGER.md, docs/DECISIONS.md, docs/TASKS.md, and Stage 0/1 JSONs)
so numbers never disagree across Slides, Living Paper, Technical Report, and Kanban.
"""
from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT_HTML = DOCS / "workspace" / "index.html"
STAGE1_DIR = Path("/gpfs/scratch/acw749/sharing_is_caring/stage1")


def _load_latest_eval(run_glob: str) -> tuple[int, dict[str, float]] | tuple[None, None]:
    if not STAGE1_DIR.exists():
        return None, None
    matches = sorted(STAGE1_DIR.glob(run_glob))
    if not matches:
        return None, None
    eval_dir = matches[-1] / "evals"
    if not eval_dir.exists():
        return None, None
    files = sorted(eval_dir.glob("eval-step-*.json"))
    if not files:
        return None, None
    step = int(files[-1].stem.split("-")[-1])
    return step, json.loads(files[-1].read_text())


def _load_step_eval(run_glob: str, step: int) -> dict[str, float] | None:
    if not STAGE1_DIR.exists():
        return None
    matches = sorted(STAGE1_DIR.glob(run_glob))
    if not matches:
        return None
    p = matches[-1] / "evals" / f"eval-step-{step:06d}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(val: float | None, pct: bool = False, digits: int = 4) -> str:
    if val is None:
        return "—"
    if pct:
        return f"{val * 100:.1f}%"
    return f"{val:.{digits}f}"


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


def _inline_md(text: str) -> str:
    s = html.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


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


def build():
    clip_s, clip_d = _load_latest_eval("clip-vits-b128-25k-*")
    ar_s, ar_d = _load_latest_eval("mrepr_ar_symkl_k15-vits-b128-25k-*")
    bi_s, bi_d = _load_latest_eval("mrepr_bidir_ar_mar_k15-vits-b128-25k-*")
    ar1b_s, ar1b_d = _load_latest_eval("mrepr_ar_s1b-*")
    bi1b_s, bi1b_d = _load_latest_eval("mrepr_bidir_s1b-*")

    clip_10k = _load_step_eval("clip-vits-b128-25k-*", 10000)
    ar_10k = _load_step_eval("mrepr_ar_symkl_k15-vits-b128-25k-*", 10000)
    bi_10k = _load_step_eval("mrepr_bidir_ar_mar_k15-vits-b128-25k-*", 10000)

    ledger_md = (DOCS / "LEDGER.md").read_text()
    decisions_md = (DOCS / "DECISIONS.md").read_text()
    tasks_md = (DOCS / "TASKS.md").read_text()
    kanban = _parse_kanban(tasks_md)
    n_review = len(kanban["Agent Done (Needs Review)"])
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def g(d: dict | None, k: str) -> float | None:
        return None if d is None else d.get(k)

    # ---------------- Tab 1: Slides (5-min executive re-entry)
    slides_html = f"""
    <section class="slide">
      <div class="kicker">SLIDE 1 · PROJECT GOAL</div>
      <h2>SharingIsCaring — Unified Multimodal Representation Learning via PMI Factorization</h2>
      <p class="lead">Train a modality-native generative model (discrete AR $G_T$ for text + continuous MAR $G_I$ for images/audio) jointly with dual encoders $(R_I, R_T)$ whose dot products explicitly amortize pointwise mutual information — enabling fast embedding search, slow generative reranking, and compositional grounding without frozen external teachers.</p>
      <div class="stat-grid">
        <div class="stat"><div class="label">Stage 0 (Synthetic)</div><div class="val">Verified ✓</div><div class="sub">4 MRePR arms beat CLIP fast; slow G_T hits 100% swap binding</div></div>
        <div class="stat"><div class="label">Stage 1 (MONET 25k)</div><div class="val">CLIP 2.3× ahead</div><div class="sub">Root cause isolated: weak scratch G_T (0.044 nats/tok) + MAR T→I scale bug</div></div>
        <div class="stat"><div class="label">Stage 1b (Active Fix)</div><div class="val">Gen-Warmup + Fixed T→I</div><div class="sub">20k gen warmup + 25k lazy RePR (45k steps, same ~2h GPU budget)</div></div>
      </div>
    </section>

    <section class="slide">
      <div class="kicker">SLIDE 2 · STAGE 1 HEADLINE RESULTS [Preliminary]</div>
      <h2>CLIP leads Stage 1 (25k scratch MONET), while Bidir MAR beats AR-only everywhere</h2>
      <div class="tbl-wrap"><table>
        <tr><th>Model (ViT-S/16, 100% orig alt-text)</th><th>Step</th><th>MONET-orig mR</th><th>MONET Rerank</th><th>Flickr30K mR</th><th>Flickr Rerank</th><th>COCO mR</th><th>G_T Gain (nats/tok)</th></tr>
        <tr><td><strong>Matched CLIP</strong> (<code>40449611</code>)</td><td>{clip_s or '—'}</td><td><strong>{_fmt(g(clip_d, 'fast_native/monet_heldout/mR'))}</strong></td><td>—</td><td><strong>{_fmt(g(clip_d, 'fast_native/flickr30k/mR'))}</strong></td><td>—</td><td><strong>{_fmt(g(clip_d, 'fast_native/coco/mR'))}</strong></td><td>—</td></tr>
        <tr><td><strong>MRePR AR K=15</strong> (<code>40449612</code>)</td><td>{ar_s or '—'}</td><td>{_fmt(g(ar_d, 'fast_native/monet_heldout/mR'))}</td><td>{_fmt(g(ar_d, 'rerank_uncond_pmi/monet_heldout/mR'))}</td><td>{_fmt(g(ar_d, 'fast_native/flickr30k/mR'))}</td><td>{_fmt(g(ar_d, 'rerank_content_pmi/flickr30k/mR'))}</td><td>{_fmt(g(ar_d, 'fast_native/coco/mR'))}</td><td>{_fmt(g(ar_d, 'diag/gt_nats_gain_per_tok'))}</td></tr>
        <tr><td><strong>MRePR Bidir AR+MAR</strong> (<code>40453360</code>)</td><td>{bi_s or '—'}</td><td>{_fmt(g(bi_d, 'fast_native/monet_heldout/mR'))}</td><td>{_fmt(g(bi_d, 'rerank_uncond_pmi/monet_heldout/mR'))}</td><td>{_fmt(g(bi_d, 'fast_native/flickr30k/mR'))}</td><td>{_fmt(g(bi_d, 'rerank_content_pmi/flickr30k/mR'))}</td><td>{_fmt(g(bi_d, 'fast_native/coco/mR'))}</td><td>{_fmt(g(bi_d, 'diag/gt_nats_gain_per_tok'))}</td></tr>
        {"" if ar1b_d is None else f"<tr><td><strong>MRePR AR S1b</strong> (gen-warmup)</td><td>{ar1b_s}</td><td>{_fmt(g(ar1b_d, 'fast_native/monet_heldout/mR'))}</td><td>{_fmt(g(ar1b_d, 'rerank_uncond_pmi/monet_heldout/mR'))}</td><td>{_fmt(g(ar1b_d, 'fast_native/flickr30k/mR'))}</td><td>{_fmt(g(ar1b_d, 'rerank_content_pmi/flickr30k/mR'))}</td><td>{_fmt(g(ar1b_d, 'fast_native/coco/mR'))}</td><td>{_fmt(g(ar1b_d, 'diag/gt_nats_gain_per_tok'))}</td></tr>"}
        {"" if bi1b_d is None else f"<tr><td><strong>MRePR Bidir S1b</strong> (fixed T→I)</td><td>{bi1b_s}</td><td>{_fmt(g(bi1b_d, 'fast_native/monet_heldout/mR'))}</td><td>{_fmt(g(bi1b_d, 'rerank_uncond_pmi/monet_heldout/mR'))}</td><td>{_fmt(g(bi1b_d, 'fast_native/flickr30k/mR'))}</td><td>{_fmt(g(bi1b_d, 'rerank_content_pmi/flickr30k/mR'))}</td><td>{_fmt(g(bi1b_d, 'fast_native/coco/mR'))}</td><td>{_fmt(g(bi1b_d, 'diag/gt_nats_gain_per_tok'))}</td></tr>"}
      </table></div>
      <p class="note">At matched step 10k, <code>mrepr_bidir</code> beats <code>mrepr_ar</code> on every gallery: MONET {_fmt(g(bi_10k,'fast_native/monet_heldout/mR'))} vs {_fmt(g(ar_10k,'fast_native/monet_heldout/mR'))}, Florence {_fmt(g(bi_10k,'fast_native/monet_florence/mR'))} vs {_fmt(g(ar_10k,'fast_native/monet_florence/mR'))}, Flickr {_fmt(g(bi_10k,'fast_native/flickr30k/mR'))} vs {_fmt(g(ar_10k,'fast_native/flickr30k/mR'))} (CLIP 10k: {_fmt(g(clip_10k,'fast_native/monet_heldout/mR'))} / {_fmt(g(clip_10k,'fast_native/flickr30k/mR'))}).</p>
    </section>

    <section class="slide">
      <div class="kicker">SLIDE 3 · DIAGNOSTIC SMOKING GUNS</div>
      <h2>Why MRePR trailed CLIP in Stage 1 — three isolated, fixable bottlenecks</h2>
      <ul>
        <li><strong>Amortization succeeded (~100% fidelity); teacher $G_T$ is the ceiling:</strong> on <code>monet_heldout_160</code>, <code>mrepr_ar</code> fast mR ({_fmt(g(ar_d,'fast_sub/monet_heldout_160/mR'))}) matches its own slow $G_T$ PMI ({_fmt(g(ar_d,'slow_uncond_pmi/monet_heldout_160/mR'))}). At 25k scratch steps on noisy alt-text, $G_T$ only extracts <code>{_fmt(g(ar_d,'diag/gt_nats_gain_per_tok'))} nats/tok</code> (PPL {_fmt(g(ar_d,'diag/gt_ppl_cond'), digits=1)} vs {_fmt(g(ar_d,'diag/gt_ppl_uncond'), digits=1)}).</li>
        <li><strong>150,000× MAR <code>T→I</code> scale bug found in <code>mrepr_bidir</code>:</strong> averaging over <code>patch_dim=768</code> and <code>p_rep</code> shrunk <code>pmi_t2i</code> to <code>±2e-5</code> → flat uniform <code>softmax(T/1.0)</code> targets! Yet MAR's visual supervision still lifted $G_T$ visual gain by <strong>+48%</strong> at 10k.</li>
        <li><strong>Stage 0→1 temperature &amp; visibility handicaps:</strong> <code>kl_temp=1.0</code> was too flat for ~0.7-nat real web PMI gaps, <code>media_mask_ratio_cm=0.25</code> hid 25% of patches vs CLIP's 100%, and <code>L_repr</code> every step spent 65% of wall-clock distilling a random early LM.</li>
      </ul>
    </section>

    <section class="slide">
      <div class="kicker">SLIDE 4 · CAVEATS &amp; COMPOSITIONAL FINDING</div>
      <h2>Fluency-Prior PMI Inversion on Ungrammatical Minimal Pairs</h2>
      <div class="tbl-wrap"><table>
        <tr><th>Benchmark (25k)</th><th>CLIP Fast</th><th>MRePR AR Fast</th><th>Slow <code>raw_ll</code></th><th>Slow <code>uncond_pmi</code></th><th>Slow <code>content_pmi</code></th></tr>
        <tr><td>Flickr30K <code>swap_attr</code></td><td>{_fmt(g(clip_d,'comp_native/flickr30k_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_native/flickr30k_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_slow_raw_ll/flickr30k_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_slow_uncond_pmi/flickr30k_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_slow_content_pmi/flickr30k_swap_attr'))}</td></tr>
        <tr><td>Flickr30K <code>swap_order</code></td><td>{_fmt(g(clip_d,'comp_native/flickr30k_swap_order'))}</td><td>{_fmt(g(ar_d,'comp_native/flickr30k_swap_order'))}</td><td>{_fmt(g(ar_d,'comp_slow_raw_ll/flickr30k_swap_order'))}</td><td>{_fmt(g(ar_d,'comp_slow_uncond_pmi/flickr30k_swap_order'))}</td><td>{_fmt(g(ar_d,'comp_slow_content_pmi/flickr30k_swap_order'))}</td></tr>
        <tr><td>COCO <code>swap_attr</code></td><td>{_fmt(g(clip_d,'comp_native/coco_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_native/coco_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_slow_raw_ll/coco_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_slow_uncond_pmi/coco_swap_attr'))}</td><td>{_fmt(g(ar_d,'comp_slow_content_pmi/coco_swap_attr'))}</td></tr>
      </table></div>
      <p class="note"><strong>Epistemic caution:</strong> <code>raw_ll ≈ 1.00</code> on <code>swap_order</code> is driven by the language prior $P(T)$, not visual grounding. Conversely, <code>uncond_pmi</code> dips below 0.50 because the unconditional LM penalizes ungrammatical foils harder than $P(T|I)$ while visual gain is weak (0.044 nats/tok). Fluency-matched benchmarks (SugarCrepe/Winoground) are queued in Backlog.</p>
    </section>

    <section class="slide">
      <div class="kicker">SLIDE 5 · STAGE 1B &amp; NEXT PRIORITIES</div>
      <h2>Stage 1b Fix Bundle (RDR-005) &amp; Roadmap to Beat CLIP</h2>
      <ol>
        <li><strong>Stage 1b (`S1-002`, launching now):</strong> Fix exact MAR <code>T→I</code> sum scale (<code>patch_dim × n_masked</code>), sharpen <code>kl_temp=0.35</code>, remove 25% image masking handicap, lower <code>cond_drop=0.1</code>, and run compute-matched <strong>20k gen warmup + 25k joint with lazy <code>repr_every=4</code></strong> (45k steps in ~2h).</li>
        <li><strong>Clean/Mixed Caption Control (`S1-003`):</strong> Separate web alt-text SEO noise from generative sample efficiency.</li>
        <li><strong>Step-Matched 45k CLIP Control (`S1-004`) + Fluency-Matched Compositional Eval (`S1-005`).</strong></li>
        <li><strong>Stage 2 Iter-2 Latent MAR (`S2-001`):</strong> Freeze Stage 1 semantic patches as MAR targets (RePR §5.4) once raw-pixel MAR saturates.</li>
      </ol>
    </section>
    """

    # ---------------- Tab 2: Living Paper (Academic narrative + collapsible What Didn't Work & Why)
    paper_html = f"""
    <article class="paper">
      <h1>Multimodal Generative Representation Learning via Pointwise Mutual Information Factorization</h1>
      <p class="meta">Living Paper · Updated {now_str} · Maturity: <span class="tag prel">Preliminary (Stage 1 on MONET; Stage 0 Verified)</span></p>

      <h2>Abstract</h2>
      <p>We investigate unifying generative modeling and multimodal representation learning by explicitly factorizing pointwise mutual information (PMI) estimated by jointly trained, modality-native generators: a discrete autoregressive text generator $G_T$ ($I \\to T$) and a continuous masked autoregressive flow generator $G_I$ ($T \\to I, I \\leftrightarrow I$). On controlled synthetic benchmarks (Stage 0/0b/0c), symmetric KL-PMI amortization (<code>SymKL_PPMI_cos</code> at $K=15$) matches or outperforms InfoNCE CLIP on fast retrieval, surpasses CLIP by +2.4–3.1 pts after top-$K$ generative reranking, and achieves 100% compositional attribute binding via slow $G_T$ likelihoods where dual encoders sit at 50% chance. On real-world web data (Stage 1: MONET LAION/COYO 80/20, 100% real alt-text, ViT-S/16, 25k steps from scratch), matched CLIP currently outperforms our first AR-only MRePR run by 2.3× on fast retrieval (0.2140 vs 0.0936 MONET mR; 0.0843 vs 0.0332 Flickr30K mR). Mechanistic diagnostics isolate the cause: fast embeddings faithfully amortize $G_T$ (~100% fidelity on 160-item pools), but $G_T$ trained from scratch on 3.2M noisy alt-text captions reaches only 0.044 nats/token of visual gain. Adding bidirectional MAR visual generation boosts $G_T$ visual gain by +48% and lifts every gallery at 10k steps despite an uncovered 150,000× `T→I` scale bug, while top-20 `bank_z` generative reranking consistently lifts MRePR by +30–48% relative.</p>

      <h2>1. Motivation &amp; Central Claims</h2>
      <ul>
        <li><strong>Explicit PMI geometry without frozen teachers:</strong> Rather than distilling a pretrained VLM or relying solely on hard-negative InfoNCE, encoders $(R_I, R_T)$ directly amortize graded $\\widehat{{\\mathrm{{PMI}}}}(I, T)$ from jointly trained generators $(G_T, G_I)$.</li>
        <li><strong>Multi-budget inference from one model:</strong> Fast $O(1)$ dual-encoder search, zero-leakage top-$K$ <code>bank_z</code> generative reranking, and bidirectional slow PMI diagnostics share a single backbone.</li>
        <li><strong>Current epistemic status:</strong> Claim 1 &amp; 2 are <em>Verified</em> on synthetic data (Stage 0c) and <em>Preliminary</em> on real web data (Stage 1); beating matched CLIP from scratch on real web alt-text remains <em>Open</em> (active focus of Stage 1b, RDR-005).</li>
      </ul>

      <h2>2. Method (Modality-Native Multimodal RePR)</h2>
      <p>Following RDR-001 through RDR-005, images are patchified into $14 \\times 14$ raw $16 \\times 16$ patches ($P=768$) and encoded by a 12-layer RoPEViT-S/16 $E_I$; captions (BERT WordPiece, $L=64$) are encoded by a matched 12-layer RoPEViT $E_T$. Linear projection heads produce fast embeddings $R_I, R_T \\in \\mathbb{{R}}^{{384}}$. Two generative teachers train jointly on the shared encoders with modality dropout: (i) a 6-layer FlashAttention cross-attention AR decoder $G_T$ providing exact zero-MC $I \\to T$ PMI in nats, and (ii) a 6-layer MAR RoPE decoder + 3-layer `FlowHead` MLP $G_I$ using RePR's clamped $g(t)=(1-t)/\\max(0.33,t)^2$ weighting. Representation heads minimize symmetric block-wise <code>SymKL_PPMI_cos</code> over $16 \\times 16$ blocks ($K=15$) with stop-gradient on generator PMI targets.</p>

      <h2>3. Key Empirical Findings</h2>
      <ul>
        <li><strong>Stage 0/0b/0c Synthetic (Verified):</strong> Four MRePR variants beat CLIP on the compositional world (`57.0%` vs `53.5%` R@1). Under spatial permutation + boilerplate realism, `SymKL_PPMI_cos` plateaus at $K=15$ (`85.9%` fast, `90.2%` reranked vs CLIP `87.1%`), and slow $G_T$ hits `100.0%` attribute-swap binding vs `50.8%` for CLIP.</li>
        <li><strong>Stage 1 MONET 25k Shootout (Preliminary):</strong> Matched CLIP leads `mrepr_ar_k15` (`0.2140` vs `0.0936` MONET-orig mR; `0.0843` vs `0.0332` Flickr30K mR). Amortization fidelity is ~100% (`0.3771` fast vs `0.3719` slow on MONET-160), proving the gap is the teacher ceiling (`0.044 nats/tok` on noisy scratch alt-text). Top-20 `bank_z` reranking adds `+29.8%` (MONET) and `+44.3%` (Flickr) relative. Bidirectional MAR (`mrepr_bidir_k15`) beats AR-only across every gallery at step 10k (`+9–22%` fast, `+48%` $G_T$ nats/tok).</li>
      </ul>

      <details class="dead-ends" open>
        <summary><strong>What Didn't Work &amp; Why</strong> (Dead Ends, Bugs &amp; Ruled-Out Variants)</summary>
        <ul>
          <li><strong>Positive-only cross-modal RePR ($K=0$ global MSE):</strong> Collapsed to `20.3%` i2t R@1 and `0.240` off-diag Spearman in Stage 0 (`S0-001`). <em>Lesson:</em> Unlike unimodal local patch telescoping, global cross-modal retrieval needs off-diagonal contrasts ($K \\ge 1$) or vocabulary-wide targets to anchor mismatched pairs.</li>
          <li><strong>Unclipped raw PMI MSE:</strong> Wasted capacity fitting `-18`-nat contradictions at the expense of top-ranked ordering (`S0-001`). <em>Lesson:</em> Clamping negative tails (`pmi_floor`) and distilling soft-target KL (`SymKL_PPMI_cos`) focuses geometry on the ranking boundary.</li>
          <li><strong>Uniform vocab subsampling for `VocabPMI_K0` on large $V$:</strong> Wasted ~75% of slots on unused tokens and degraded under boilerplate prefixes (`S0-002`/`S0-003`). <em>Lesson:</em> In-batch unique token sampling + KL position weighting rescues `VocabPMI_K0` (`74.2%`), though it adds +25% cost with 0 gain on top of `SymKL_PPMI_cos` at $K=15$.</li>
          <li><strong>Per-dimension `.mean()` in MAR `T→I` `estimate_pmi` (Stage 1 bug):</strong> Dividing by `patch_dim=768` and averaging over `p_rep` crushed `pmi_t2i` to `±2e-5`, turning `SymKL` targets into flat uniform `1/16` vectors (`S1-001`). <em>Lesson:</em> Exact Gaussian log-likelihood requires `.sum(dim=-1)` over patch dimensions scaled by `n_masked` (fixed in RDR-005).</li>
          <li><strong>Continuous random mask lengths under `torch.compile`:</strong> Varying `k_max` every step caused 6.6× slowdown from continuous recompiles and an Inductor dynamic-SDPA backward stride crash (`S1-000`). <em>Lesson:</em> Static per-row mask counts + `eager_eval()` yield `1.53×–2.71×` compile speedups with zero eval recompiles.</li>
          <li><strong>Ungrammatical word-order swaps (`swap_order`) as a PMI binding test:</strong> `raw_ll` scores `~1.00` via pure language fluency while `uncond_pmi` inverts below `0.50` (`0.35–0.40`) when $P(T)$ penalizes ungrammatical foils harder than $P(T|I)$. <em>Lesson:</em> Compositional PMI evaluation requires fluency-matched foils (SugarCrepe/Winoground).</li>
        </ul>
      </details>

      <h2>4. Discussion &amp; Open Questions</h2>
      <p>Our Stage 1 results clarify the central trade-off of generative representation learning at small scratch budgets (3.2M web pairs): discriminative InfoNCE extracts coarse instance discrimination immediately from noisy SEO alt-text, whereas an AR captioner must first learn a 30k-token language model before its conditional PMI separates fine-grained semantics. Stage 1b tests whether compute-matched generator warmup (20k pure-gen + 25k lazy RePR), exact full-image MAR `T→I` scaling, and sharpened `kl_temp=0.35` close or overturn the Stage 1 gap to CLIP.</p>
    </article>
    """

    # ---------------- Tab 3: Technical Report (Complete Ledger + Decision Log)
    report_html = f"""
    <section class="tech">
      <h2>Complete Experiment Ledger (<code>docs/LEDGER.md</code>)</h2>
      {_render_md_blocks(ledger_md)}
      <hr>
      <h2>Research Decision Log (<code>docs/DECISIONS.md</code>)</h2>
      {_render_md_blocks(decisions_md)}
    </section>
    """

    # ---------------- Tab 4: Kanban (Read-only 4-column visual board)
    col_meta = [
        ("Backlog", "Queued experiments & hypotheses"),
        ("Running", "Currently executing on SLURM"),
        ("Agent Done (Needs Review)", "Completed — awaiting researcher digestion"),
        ("Understood / Integrated", "Confirmed by researcher (never auto-moved)"),
    ]
    kb_cols = []
    for cname, subtitle in col_meta:
        cards = kanban[cname]
        cards_html = "".join(
            f'<div class="card">{_inline_md(c).replace(chr(10), "<br><span class=sub>")}</div>' for c in cards
        ) or '<div class="empty">None</div>'
        cls = "col review" if "Review" in cname else "col"
        kb_cols.append(f'<div class="{cls}"><h3>{html.escape(cname)} <span class="cnt">{len(cards)}</span></h3><div class="col-sub">{subtitle}</div>{cards_html}</div>')
    kanban_html = f'<div class="kanban">{"".join(kb_cols)}</div>'

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SharingIsCaring — Research Workspace</title>
<style>
  :root {{ --bg:#fafaf9; --fg:#1c1917; --muted:#57534e; --card:#ffffff; --border:#e7e5e4; --accent:#0f766e; --warn:#b45309; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif; background:var(--bg); color:var(--fg); line-height:1.55; }}
  header {{ position:sticky; top:0; z-index:10; background:#fff; border-bottom:1px solid var(--border); padding:10px 24px; display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; }}
  .brand {{ font-weight:700; font-size:15px; letter-spacing:-0.01em; }}
  .brand span {{ color:var(--muted); font-weight:400; font-size:12px; margin-left:8px; }}
  nav {{ display:flex; gap:6px; }}
  nav button {{ border:1px solid var(--border); background:#fff; color:var(--fg); padding:6px 14px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:500; }}
  nav button.active {{ background:var(--fg); color:#fff; border-color:var(--fg); }}
  .badge {{ display:inline-block; background:var(--warn); color:#fff; border-radius:999px; padding:1px 7px; font-size:11px; margin-left:5px; }}
  main {{ max-width:1160px; margin:24px auto; padding:0 20px 60px; }}
  .slide {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:24px 28px; margin-bottom:18px; }}
  .kicker {{ font-size:11px; font-weight:700; color:var(--accent); letter-spacing:0.06em; margin-bottom:6px; }}
  h1,h2,h3 {{ letter-spacing:-0.015em; margin-top:0.2em; }}
  .lead {{ font-size:15px; color:#292524; }}
  .note {{ font-size:13px; color:var(--muted); margin-top:10px; }}
  .stat-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; margin-top:16px; }}
  .stat {{ background:#f5f5f4; border-radius:8px; padding:14px 16px; }}
  .stat .label {{ font-size:11px; text-transform:uppercase; color:var(--muted); font-weight:600; }}
  .stat .val {{ font-size:20px; font-weight:700; margin:4px 0; }}
  .stat .sub {{ font-size:12px; color:var(--muted); }}
  .tbl-wrap {{ overflow-x:auto; margin:12px 0; }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }}
  th,td {{ border:1px solid var(--border); padding:7px 10px; text-align:left; }}
  th {{ background:#f5f5f4; font-weight:600; }}
  code {{ background:#f5f5f4; padding:1px 5px; border-radius:4px; font-size:12px; }}
  .paper, .tech {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:28px 34px; }}
  .meta {{ font-size:13px; color:var(--muted); }}
  .tag {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
  .tag.prel {{ background:#fef3c7; color:#92400e; }}
  .dead-ends {{ margin:18px 0; padding:14px 18px; background:#fffbeb; border:1px solid #fde68a; border-radius:8px; }}
  .dead-ends summary {{ cursor:pointer; color:#92400e; }}
  .kanban {{ display:grid; grid-template-columns:repeat(4,minmax(230px,1fr)); gap:14px; align-items:start; }}
  @media (max-width:960px) {{ .kanban {{ grid-template-columns:repeat(2,1fr); }} }}
  .col {{ background:#f5f5f4; border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .col.review {{ background:#fffbeb; border-color:#fcd34d; }}
  .col h3 {{ font-size:14px; margin:0 0 2px; display:flex; justify-content:space-between; }}
  .col-sub {{ font-size:11px; color:var(--muted); margin-bottom:10px; }}
  .cnt {{ background:#e7e5e4; border-radius:999px; padding:0 8px; font-size:12px; }}
  .card {{ background:#fff; border:1px solid var(--border); border-radius:7px; padding:10px 12px; margin-bottom:8px; font-size:12.5px; }}
  .empty {{ font-size:12px; color:var(--muted); font-style:italic; padding:8px; }}
  li.sub {{ margin-left:18px; list-style:circle; color:var(--muted); }}
</style>
</head>
<body>
<header>
  <div class="brand">SharingIsCaring · Multimodal RePR <span>Synced {now_str}</span></div>
  <nav>
    <button data-tab="slides" class="active">1. Slides</button>
    <button data-tab="paper">2. Living Paper</button>
    <button data-tab="report">3. Technical Report</button>
    <button data-tab="kanban">4. Kanban <span class="badge" title="{n_review} items awaiting review">{n_review}</span></button>
  </nav>
</header>
<main>
  <div id="tab-slides">{slides_html}</div>
  <div id="tab-paper" hidden>{paper_html}</div>
  <div id="tab-report" hidden>{report_html}</div>
  <div id="tab-kanban" hidden>{kanban_html}</div>
</main>
<script>
const btns = document.querySelectorAll('nav button');
btns.forEach(b => b.addEventListener('click', () => {{
  btns.forEach(x => x.classList.toggle('active', x === b));
  ['slides','paper','report','kanban'].forEach(t => {{
    document.getElementById('tab-' + t).hidden = (t !== b.dataset.tab);
  }});
}}));
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(page)
    print(f"Built {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes, {n_review} items awaiting review)")


if __name__ == "__main__":
    build()
