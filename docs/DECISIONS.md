# Research Decision Log — SharingIsCaring (Multimodal RePR)

### RDR-001: Modality-Native Two-Generator Architecture (MAR for Continuous Media, Discrete AR/MDLM for Text)
- **Date / Status:** 2026-12-21 | `Active`
- **Context:** Extending RePR (arXiv:2610.20533) to multimodal image–text (and later audio–text) learning requires PMI estimators for both modalities without distilling an external pretrained tokenizer.
- **Decision:** Use continuous **MAR** (`FlowHead` diffusion MLP with RePR's clamped `g(t)` and $N=32$ shared-noise MC steps, which RePR measured at 1.3% of training FLOPs) for image/latent generation ($I \leftrightarrow I$, $T \to I$), and **discrete token generation** (AR or MaskGIT/MDLM over BPE tokens) for text ($T \leftrightarrow T$, $I \to T$), with a learned positive scale calibration $\gamma$ aligning MAR's weighted-MSE units to text nats.
- **Rationale:** Observed in RePR (Table 1f, App. A.2): MAR scales cleanly on raw image patches without any quantizer and transitions losslessly to Iter-2 continuous latents. Observed in `nCLAP` (`RESEARCH_NOTES_conditional_audio_repr.md`): raw-pixel/waveform random quantizers suffer phase/shift sensitivity and quantization bottlenecks, while hand-crafted HOG/Gabor quantizers add complexity without fixing spatial ambiguity in $T \to I$.
- **Rejected Alternatives:** Hand-crafted HOG+Lab or Gabor+Lab k-means quantizers; raw-RGB BEST-RQ; self-trained pixel FSQ-AE before testing MAR.
- **Revisit When:** Stage 0/1 diagnostics quantify raw-pixel MAR $T \to I$ SNR, or when moving to audio where log-mel BEST-RQ-2 is already validated.
- **Evidence:** RePR (`arXiv:2610.20533` Table 1, App. A.2), `../llm-retrieval/overleaf/main.tex` §5.3, `../nCLAP/docs/RESEARCH_NOTES_conditional_audio_repr.md`.

### RDR-002: Explicit Off-Diagonal Mismatched Pairs ($K \ge 1$) in Cross-Modal PMI Regression
- **Date / Status:** 2026-12-21 | `Active`
- **Context:** Unimodal RePR trains only on matched patches from the same image and never evaluates retrieval. For cross-modal retrieval, supervising $\langle R_I(I_i), R_T(T_i) \rangle \approx \widehat{\mathrm{PMI}}(I_i, T_i)$ on matched pairs alone leaves off-diagonal pairs $(I_i, T_j)$ unconstrained.
- **Decision:** Sample $K$ mismatched in-batch pairs per example in $\mathcal{L}_{\mathrm{PMI}}$, regressing $\langle R_I(I_i), R_T(T_j) \rangle$ onto the generator's **graded** $\widehat{\mathrm{PMI}}(I_i, T_j)$ (positive for false negatives/near-misses, negative for contradictions). Always ablate $K=0$ vs $K \in \{3, 7\}$.
- **Rationale:** Hypothesis to be verified in Stage 0 synthetic sanity check before scaling to MONET.
- **Rejected Alternatives:** Positive-only cross-modal RePR; falling back to InfoNCE (which penalizes false negatives equally).
- **Revisit When:** Stage 0 synthetic results land.
- **Evidence:** Pending Stage 0 (`experiments/stage0_synthetic/`).


### RDR-003: Adopt `SymKL_PPMI_cos` at $K=15$ over Raw MSE, `ClippedPMI_mean`, and Positive-Only ($K=0$)
- **Date / Status:** 2026-12-21 | `Active` *(supersedes the provisional $K \in \{3, 7\}$ MSE default in RDR-002)*
- **Context:** Stage 0 (`S0-001`) showed positive-only $K=0$ global MSE collapses (`20.3%` fast i2t R@1, `0.240` off-diag Spearman), while unclipped raw MSE wastes gradient on `-18`-nat contradictions. Stage 0c (`S0-003`) stress-tested realism (permuted spatially unregistered patches, boilerplate prefixes, Winoground-style swaps) across a full $K$-sweep.
- **Decision:** Standardize cross-modal amortization on **symmetric soft-target KL + clipped-PMI anchor (`SymKL_PPMI_cos`)** over square $G \times G$ blocks at **$K=15$ ($G=16$)** with cosine-normalized heads and learnable temperature.
- **Rationale:** Observed (`S0-003`, job `40439110`): `SymKL_PPMI_cos` clearly beats `ClippedPMI_mean` (`85.9%` vs `81.3%`) under boilerplate + multi-object realism and plateaus cleanly at $K=15$ (`K=1: 82.4%`, `K=3: 82.8%`, `K=7: 84.4%`, `K=15: 85.9%`, `K=31: 85.9%` vs CLIP `87.1%`, reaching `90.2%` reranked). Truly negative-free `VocabPMI_K0` survived boilerplate (`74.2%`) via KL position weighting, but was neutral on top of `SymKL_PPMI_cos` (`85.6%`) at +25% step cost.
- **Rejected Alternatives:** Positive-only $K=0$ global MSE (collapsed); unclipped MSE (dominated by negative tail); `ClippedPMI_mean` (weaker under variable-length realistic captions); $K=31$ (2× PMI compute with 0.0 pt gain over $K=15$).
- **Revisit When:** If Stage 1b/2 shows $K=15$ soft-target blocks still under-contrast on 100M-concept web data compared to full-batch $B=128$ InfoNCE.
- **Evidence:** `docs/LEDGER.md` `S0-001`, `S0-002`, `S0-003`; `experiments/stage0_synthetic/results_{0b,0c}.json`.

### RDR-004: Standardize Stage 1 MONET on 100% Real Web Alt-Text (`caption_original`) + 4-Gallery Zero-Leakage Suite
- **Date / Status:** 2026-12-21 | `Active`
- **Context:** Initial Stage 1 data code ported the 50/50 `caption_original` / `caption_florence-2-large` mix, which risks confounding from-scratch representation learning with synthetic VLM caption distillation.
- **Decision:** Default Stage 1 MONET training to **100% `caption_original`** (80% LAION / 20% COYO) and evaluate on four zero-leakage galleries (`monet_heldout` `orig100-heldout.pt`, `monet_florence`, `flickr30k`, `coco`) across native/cosine/bank-centred fast readouts, standalone slow $G_T$/$G_I$ PMI (`raw_ll`, `uncond_pmi`, `bank_pmi`, `content_pmi`, `mar_t2i`), top-20 `bank_z` reranking, and deterministic attribute/order compositional swaps.
- **Rationale:** Matches `nCLAP`'s `orig100_1221` clean real-data protocol with zero synthetic VLM teacher leakage. Digests and source IDs from all eval pools (including both `orig100-heldout.pt` and `image-heldout.pt`) are excluded from training.
- **Rejected Alternatives:** 50/50 Florence-2 synthetic mix as primary benchmark (retained as optional `--caption-policy mixed` diagnostic control in `S1-003`).
- **Revisit When:** When running `S1-003` to decouple noisy alt-text SEO boilerplate from generative sample efficiency.
- **Evidence:** `src/data/monet.py`, `src/callbacks/stage1_eval.py`, commit `2ea4caf` / `7d845f9`.

### RDR-005: Stage 1b — Exact Full-Image MAR `T→I` Scale, Sharp `kl_temp=0.35`, No Masking Handicap, and Compute-Matched Gen-Warmup + Lazy RePR
- **Date / Status:** 2026-12-22 | `Active`
- **Context:** Stage 1 (`S1-001`) showed matched `clip` beat `mrepr_ar_k15` at 25k steps (`0.2140` vs `0.0936` MONET mR), while diagnostics proved three concrete root causes:
  1. **Teacher ceiling, not amortization failure:** `fast_sub` (`0.3771`) ≈ `slow_uncond_pmi` (`0.3719`) on `monet_heldout_160`, while $G_T$ only reached `0.0443 nats/tok` (`PPL 37.1 vs 38.7`), spending ~65% of wall-clock time running `K=15` PMI passes over a weak early LM.
  2. **`150,000×` MAR `T→I` scale bug:** `estimate_pmi` averaged over `patch_dim=768` and averaged over `p_rep` instead of summing over masked patches, yielding `mar_pos = +2e-5` vs `mar_neg = -2e-5` → uniform `softmax(T/1.0)` targets in `SymKL_PPMI`. Yet `mrepr_bidir` *still* beat `mrepr_ar` on every gallery at step 10k (`+9–22%` mR, `+48%` $G_T$ visual gain) via visual backbone supervision!
  3. **Temperature & visibility handicaps:** `kl_temp=1.0` was too flat for `~0.7-nat` early web PMI gaps, `media_mask_ratio_cm=(0.25, 0.25)` hid 25% of patches from MRePR while CLIP saw 100%, and `cond_drop=0.2` dropped 20% of image conditioning.
- **Decision:** Launch Stage 1b (`mrepr_ar_s1b`, `mrepr_bidir_s1b`) with: (1) exact Euclidean `.sum(dim=-1)` over `patch_dim` × `n_masked` in `estimate_pmi` (restoring $O(1\text{–}5)$ full-image MAR `T→I` scale), (2) `kl_temp=0.35`, `media_mask_ratio_cm=(0.0, 0.0)`, `cond_drop=0.1`, `text_label_smoothing=0.01`, and (3) compute-matched **20k pure generator warmup + 25k joint training with lazy `repr_every_n_steps=4`** (45k total generator steps in the *same* single-GPU ~2–2.5h budget as 25k Stage 1).
- **Rationale:** Observed (`S1-001`): pure generator steps run ~3× faster (`~70–135 ms/step`), giving 1.8× more generator optimization in equal wall-clock time while fixing the `150,000×` `T→I` uniform-target bug and sharp-target dilution.
- **Rejected Alternatives:** Freezing the generator after warmup (would block beneficial shared-encoder feedback from `L_repr` back into $E_I$); keeping `repr_every=1` from step 0 (wastes 65% of early compute distilling a random LM).
- **Revisit When:** After Stage 1b (`S1-002`) completes and is compared against both 25k (equal compute) and 45k (equal step) CLIP controls.
- **Evidence:** `docs/LEDGER.md` `S1-001` (`40449611`, `40449612`, `40453360`).


### RDR-006: Stage 1c — Leave-One-Out In-Batch `batch_lme` PMI Prior + `repr_every=1` (`I→T`) to Eliminate Amortization Lag
- **Date / Status:** 2026-12-23 | `Active`
- **Context:** Stage 1b (`S1-002`) and the `T/S/B/L` scaling ladder (`S1-007`) uncovered two concrete, zero-cost bottlenecks in PMI distillation:
  1. **Amortization lag from `repr_every=4`:** While `S1` (`repr_every=1`) tracked $G_T$ at 100% fidelity (`MH160_f = 0.377` vs `MH160_s = 0.372`), `repr_every=4` left a **`6–9 pt` amortization lag** across every `S1b` and `T/S/B/L` model (`MH160_f = 0.409` vs `0.483` at 40k; `FL160_f = 0.172` vs `0.260`).
  2. **OOD prior bias of `null_media`:** On OOD Flickr30K-160, `slow_bank_pmi` (`0.260`) strongly beat `slow_uncond_pmi` (`null_media`), mirroring `../llm-retrieval` RDR-001. Inside every $16 \times 16$ training block we *already* compute all 16 conditional scores $\log P(T_j \mid I_i)$.
- **Decision:** Introduce `mrepr_bidir_s1c` (`pmi_prior_mode="batch_lme"`, `cond_drop=0.05`, `repr_every=1`, `mar_t2i_every=4`, `w_i2t=1.0`, `w_t2i=0.5`, `w_i2i=0.1`, `kl_temp=0.35`, `media_mask_ratio_cm=(0,0)`), computing caption $j$'s prior as exact leave-one-out $\mathrm{logmeanexp}_{i' \neq j} \log P(T_j \mid I_{i'})$ over the 15 unrelated images in its block (zero extra forward passes, no $\log G$ positive ceiling, 95% image-conditioned $G_T$ steps).
- **Rationale:** Observed (`S1-002`, `S1-007`): closing the `6–9 pt` amortization lag and training with on-distribution `bank_prior_pmi` directly attacks the exact two bottlenecks between `fast_sub` and `slow_bank_pmi` without adding any extra inference or generator compute.
- **Rejected Alternatives:** Including diagonal `i' = j` in `lme` (caps positive PMI at $\log 16 = 2.77$ nats); setting `cond_drop = 0.0` (would invalidate `uncond_pmi`/`content_pmi` eval diagnostics); keeping `repr_every=4` (too few repr steps over 25k).
- **Revisit When:** After Stage 1c (`ViT-S` & `ViT-B`) completes 25k steps alongside the resumed `T/S/B/L` 25k curves, before moving to JEM categorical patch heads (`S2-002`) / Iter-2 latent MAR (`S2-001`).
- **Evidence:** `docs/LEDGER.md` `S1-002`, `S1-007`; `src/models/mrepr.py` (`pmi_prior_mode="batch_lme"`).


### RDR-007: Stage 2 Frozen Iter-2 — Per-Channel Standardized Base Teacher Latents + LeT Directional Mixture Heads (3-Arm Base Ablation)
- **Date / Status:** 2026-12-24 | `Active`
- **Context:** Our best Iter-1 Base model (`41219166`, `uuvodm4a`, 25k steps) reached `0.1458` MONET (`0.1816` reranked) and `0.0631` Flickr (`0.0831` reranked = `80.5%` of Base CLIP), and closed the relative gap to CLIP monotonically across Tiny → Small → Base (`46.5% → 51.7% → 54.2%` MONET, `50.2% → 59.1% → 61.1%` Flickr). However, raw-pixel `Text → Image` MAR stayed at chance (`0.507` AUROC) on out-of-domain Flickr48 due to high-frequency RGB pixel nuisance. Measuring the Base Iter-1 checkpoint's latent geometry on `ref_bank` revealed raw image patch latents sit in a narrow cone (`off_cos mean = 0.683`, `RankMe = 140.4`), whereas per-channel standardization restores isotropy (`off_cos mean = 0.022`, `RankMe = 177.9`; text tokens `off_cos = -0.001`, `RankMe = 293.4`).
- **Decision:** Extract a lightweight frozen encoder-only teacher bundle from the 25k Base Iter-1 checkpoint (zero-leakage `ref_bank` per-channel standardization + `K = 4096` spherical $k$-means codebooks) and run a matched 3-arm **Base** Frozen Iter-2 shootout (25k steps, leave-one-out in-batch PMI prior, every-step representation distillation):
  1. **Hybrid (`iter2_let_img_ar_txt`):** LeT directional vMF mixture head (`K = 4096`, fixed non-learnable $\kappa = 16.0$, exact 1-pass nats, zero MC) on frozen image patch latents + discrete autoregressive BPE text.
  2. **Bidirectional Continuous LeT (`iter2_let_bidir`):** LeT directional mixture heads on BOTH frozen image patch latents AND frozen contextual text token latents (feeding raw causal token prefixes into the student for zero future-token leakage).
  3. **Flow-Matching Control (`iter2_flow_img_ar_txt`):** Native RePR Iter-2 FlowHead on the exact same frozen image patch latents + discrete autoregressive BPE text.
- **Rationale:** Separates (a) the gain from deep semantic image targets over raw RGB pixels (`Flow-Matching Control` vs Iter-1), (b) the gain from LeT's zero-MC directional mixture likelihood over diffusion (`Hybrid` vs `Flow-Matching Control`), and (c) whether continuous text latents smooth web alt-text phrasing noise enough to beat discrete BPE without hitting a teacher ceiling (`Bidirectional LeT` vs `Hybrid`). Fixing $\kappa = 16.0$ prevents trivial concentration collapse (since the vMF Bessel normalizer $\log C_d(\kappa)$ cancels in PMI ratios).
- **Rejected Alternatives:** Learnable $\kappa$ without explicit Bessel normalizer (can shrink $\kappa \to 0$ to drive NLL to 0); feeding bidirectional Iter-1 text embeddings as causal inputs (leaks future tokens into the unconditional prior); skipping per-channel standardization (anisotropic `0.683` cosine cone degrades both FlowHead and spherical mixture codes).
- **Revisit When:** After all 3 Frozen Iter-2 Base arms reach 25k steps; next Iter-1 prototype priority is From-Scratch Unified LeT + Fast PMI Student (`S2-003`) and JEM categorical patch heads (`S2-002`).
- **Evidence:** `src/models/iter2_teacher.py`, `src/models/mrepr.py` (`LeTMixtureHead`), `tests/test_stage1_pipeline.py`, `docs/LEDGER.md` `S2-001`.


### RDR-008: Stage 2b — Six-Way Base Follow-Up Suite (Frozen Iter-3, 100%-Masked Text→Image, MI Token Weighting, Online EMA+LeT, Online JEM, and From-Scratch Unified LeT)
- **Date / Status:** 2026-12-25 | `Active`
- **Context:** Frozen Iter-2 (`S2-001`) proved that replacing pixel diffusion with a LeT directional mixture head on frozen Base image patch latents (`41493602`, `dx2dba4v`) lifted MONET by `+38.1%` (`0.1458 → 0.2013`), COCO by `+67.8%` (`0.0298 → 0.0500`), and Image→Text visual gain by `+60.3%` (`0.0592 → 0.0949 nats/tok`), beating parameter-matched Base CLIP outright on Flickr30K via top-20 reranking (`0.1143 vs 0.1032`). Diagnostics also surfaced two key mechanisms: (1) the Flow-Matching Control regressed (`0.1362`) due to a `10×` MSE PMI scale swing, confirming LeT's mixture head was the real driver, and (2) `85%`-masked Text→Image remained near chance on OOD Flickr48 (`0.513`) because globally contextualized visible patches allowed predicting masked latents without text.
- **Decision:** Launch a clean, matched 6-arm **Base** (`768d × 12L`, 25k steps, `B=128`, W&B group `stage2b-let-jem-base`) follow-up covering both frozen self-bootstrapping and true single-stage from-scratch Iter-1 upgrades:
  1. **Frozen Iter-3 (`iter3_let_img_ar_txt`):** bootstrap one more frozen iteration from Arm 1's 25k checkpoint (`dx2dba4v`) to test whether self-bootstrapping closes/crosses the remaining fast-retrieval gap to Base CLIP.
  2. **100%-Masked Text→Image (`iter2_let_img_t2i100_ar_txt`):** mask 100% of image patches (`0` visible) for `Text → Image` generation and PMI (16× faster text-only decoder pass) while keeping `85%` masking for unimodal `Image ↔ Image`, eliminating the visible-patch shortcut.
  3. **In-Batch MI Token Weighting (`iter2_let_img_miw_ar_txt`):** weight each web alt-text token in the `16×16` `I→T` PMI sum by its empirical visual standard deviation across the 16 images (floor `0.15`, unit mean weight) to silence stopwords and SEO boilerplate with zero extra forward passes.
  4. **Online EMA + LeT (`online_ema_let_ar_txt`):** collapse Iter-1 + Iter-2 into a single 25k from-scratch run using an EMA image encoder (`m = 0.996 → 0.999`), running per-channel standardization, LeT mixture head, lightweight masked pixel-reconstruction anchor (`w=0.5`), and per-channel std floor (`w=0.1`).
  5. **Online JEM Categorical Patch Heads (`online_jem_ar_txt`):** first online multimodal iteration of JEM (`arXiv:2610.10013`), pairing an EMA categorical patch head ($K=4096$, fixed $\tau=0.1$) with InfoMax global entropy regularization (`w=0.5`), early-layer spatial cosine-similarity preservation (`w=1.0`), and exact zero-MC cross-entropy `T→I` / `I↔I` PMI.
  6. **From-Scratch Unified LeT + Decoupled Fast PMI Student (`unified_let_decoupled`):** a single 12L unified Transformer (`[clean_img → text]` discrete AR + `[text → noisy/masked_img]` NEPA-style `sg(LinearPatchEmbed)` LeT mixture) paired with a completely separate Base dual-encoder fast student distilling its detached bidirectional PMI matrices (zero shared-backbone collapse or multitasking interference).
- **Rationale:** Tests all four high-leverage mechanistic hypotheses from `S2-001` plus online JEM in one controlled Base comparison on the exact same MONET stream and 4-gallery eval suite.
- **Rejected Alternatives:** Running Small first (Base directly compares against Base CLIP, Base Iter-1, and Arm 1 Iter-2); adding a separate 50k Base CLIP control before seeing whether single-stage Online EMA+LeT / Online JEM / Unified LeT match Arm 1 at equal 25k compute.
- **Revisit When:** After all 6 Base runs complete 25k steps alongside Large Iter-1 (`41481668`).
- **Evidence:** `src/models/mrepr.py` (`JEMCategoricalHead`, online EMA, `t2i_full_mask`, `pmi_mi_token_weight`), `src/models/unified_let.py`, `docs/LEDGER.md` `S2-001`, `S2-002`.


### RDR-009: Stage 2c — Flagship Single-Stage Synthesis (`Online EMA+LeT` & `Online JEM` + Scale-Matched `100%` `T→I` + Bidirectional Rerank) & Matched `CoCa + EMA-LeT` Control
- **Date / Status:** 2026-12-26 | `Active`
- **Context:** Stage 2b (`S2-002`, 5/6 completed 25k) established three decisive findings:
  1. **Single-stage `Online EMA + LeT` from scratch (`41600058`) beat two-stage `Frozen Iter-2` across every gallery at half the compute** (`0.2061` MONET, `0.0875` Flickr, `0.1149` Flickr RR = `111.3%` CLIP, `0.0523` COCO, all-time best `0.310` slow FL160 and `0.0971` $G_T$ gain), eliminating the need for multi-cycle RePR bootstrapping.
  2. **Single-stage `Online JEM` (`41600059`, zero pixel anchor) reached `0.1921` MONET and `34.4` RankMe (> CLIP) with zero collapse**, validating a purely generative collapse-free alternative.
  3. **`100%` Masked `Text→Image` (`41600056`) shattered OOD `T→I` retrieval (`0.9185` MONET48 / `0.7232` OOD Flickr48 AUROC; `corr = 0.788 / 0.546`; slow MH160 `0.589 > 0.561`)**, *but* multiplying per-patch `100%`-mask PMI (`+1.25 / -1.45` nats) by `sqrt(196) = 14.0` inflated `pmi_t2i` to `+17.47 / -20.30 nats`, spiking `SymKL(tau_kl=0.35)` into a one-hot target and opening a `7.0`-pt fast lag (`0.519` vs `0.589`). Meanwhile, `MI Token Weighting` (`0.1465`) and `Unified LeT` (`0.0675` @ 15k, canceled) were clean negatives.
- **Decision:** Introduce adaptive scale-matching (`t2i_pmi_scale_mode="match_i2t"`, aligning `pmi_t2i` block std to `pmi_i2t` inside `no_grad` so both directions live in the exact same nat regime for `SymKL` and the clipped-PMI anchor), add vectorized zero-leakage bidirectional reranking (`rerank_bidir_pmi`: `bank_z(fast) + bank_z(I→T) + bank_z(T→I)`), and launch a clean 3-arm **Base 25k** Stage 2c synthesis suite (`mar_t2i_every=2`, W&B group `stage2c-flagship-base`):
  1. **`online_ema_let_t2i100_ar_txt`:** Flagship single-stage `Online EMA + LeT` + scale-matched `100%`-masked `T→I` + discrete AR text + bidirectional reranking.
  2. **`online_jem_t2i100_ar_txt`:** Pure-generative `Online JEM` (zero pixel anchor) + scale-matched `100%`-masked `T→I` + discrete AR text + bidirectional reranking.
  3. **`coca_ema_let_control`:** Identical encoders + `Online EMA+LeT` + `100%`-masked `T→I` + discrete AR captioner, swapping ONLY explicit bidirectional PMI factorization for InfoNCE contrastive loss (`w_infonce=1.0`).
- **Rationale:** Combines our two winning single-stage mechanisms while fixing the exact `38`-nat `T→I` scale bug observed in `41600056`, and directly isolates what explicit bidirectional PMI buys over a parameter- and generator-matched CoCa baseline before committing compute to the 2-axis (`N × D`) scaling study.
- **Rejected Alternatives:** Keeping `sqrt(196)` scaling on `100%`-masked `T→I` (causes `100×` MSE anchor clash and one-hot `SymKL`); running further `Unified LeT` or `MI Token Weighting` ablations (both clearly falsified in Stage 2b); launching the full `B=1024` scaling grid before verifying the synthesized flagship vs CoCa at Base 25k.
- **Revisit When:** After all 3 Stage 2c Base 25k runs complete (~14–16h), lock the single flagship recipe and launch the `B=1024` WSD scaling study (`S2-005`).
- **Evidence:** `src/models/mrepr.py` (`t2i_pmi_scale_mode="match_i2t"`, `w_infonce`), `src/callbacks/stage1_eval.py` (`rerank_bidir_pmi`), `tests/test_stage1_pipeline.py` (9/9 passing), `docs/LEDGER.md` `S2-002`, `S2-003`.


### RDR-010: Stage 2d — Pure Generative PMI "Beat CLIP" Base Round (Pure `SymKL`, `w_t2i=0`, Hybrid Hard+Random Blocks, Exact $D_{\mathrm{KL}}$ MI & 3-Partition MDLM; Zero InfoNCE, Zero Stopword Lists)
- **Date / Status:** 2026-12-27 | `Active`
- **Context:** Stage 2c (`S2-003`, 3/3 completed 25k) proved that our non-InfoNCE generative backbone (`Online EMA+LeT` + `100%`-masked `T→I` + AR `G_T`) is exceptionally strong (`CoCa + EMA-LeT` hit `0.2943` MONET / `0.1188` Flickr / `0.0740` COCO, crushing Base CLIP and beating Large CLIP on COCO), and our pure-PMI generator (`41750726`) already reached **`0.594` slow MH160** (`99%` of CoCa's `0.601`), **`0.1171` Flickr bidir rerank (`113.5%` CLIP)**, and **`36.3/29.1` RankMe**. However, fast retrieval lagged (`0.1873` MONET, `8.0`-pt lag `0.514` vs `0.594`) due to three verified, purely mathematical distillation bottlenecks: (1) `SymKL(τ=0.35)` vs `0.1*MSE(pred, PMI)` had conflicting global optima (`2.86*PMI` vs `1.0*PMI`), pinning `log_repr_scale.exp()` at **`9.9–10.1`** vs **`15.5–16.1`** for CLIP/CoCa; (2) distilling the noisier `0.75`-AUROC `T→I` head at `w_t2i=0.5` dragged down the `0.96+`-AUROC `I→T` fast head; (3) `K=15` random negatives become trivially easy compared to CLIP/CoCa's `127` negatives.
- **Decision:** Keep the exact non-InfoNCE `Online EMA+LeT` + `100%`-masked `T→I` generative backbone (`w_gen_media=1.0`, `w_gen_text=1.0`), set `w_t2i=0.0, w_i2i=0.0` (clean `I→T`-led fast distillation + ~30% freed FLOPs + full bidirectional reranking at eval), switch to **pure `SymKL` (`kl_temp=0.25`, dropping the conflicting MSE anchor and `pmi_floor` heuristic!)**, and launch a clean 3-arm **Base 25k** pure-PMI suite (zero InfoNCE, zero stopword lists; W&B group `stage2d-pure-pmi-base`):
  1. **`ema_let_ar_hardblk_symkl`:** AR `G_T` + label-free **hybrid hard+random `32×32` blocks** (`1` seed + `15` nearest neighbors in `S_fast` + `16` random global items; `K=31` negatives, `15.0h/25k`).
  2. **`ema_let_ar_klmi_hardblk_symkl`:** Identical to Arm 1 + **exact per-position conditional mutual information weighting** $D_{\mathrm{KL}}(P(\cdot \mid t_{<k}, I_j) \,\|\, P(\cdot \mid t_{<k}))$ on matched pairs inside sequence-level `batch_lme` (zero stopword list, smooth & bounded, `+8 ms/step`).
  3. **`ema_let_mdlm3_hardblk_symkl`:** Identical backbone with **3-partition Bidirectional Masked Text PMI (`MDLM`, `G=16` hybrid blocks)** — every token scored once given `67%` bidirectional surrounding text so stopwords cancel automatically by Bayes' rule (zero stopword list, symmetric with RePR).
- **Rationale:** Directly targets all three verified fast-head bottlenecks without pivoting to InfoNCE or introducing hand-crafted stopword heuristics, keeping the scaling study queued until pure generative PMI closes/crosses the Base CLIP gap.
- **Rejected Alternatives:** Pivoting to InfoNCE/CoCa (violates core generative PMI research goal); pre-filtering stopwords with an English regex list (heuristic); keeping `w_t2i=0.5` (proven to cause `6–8 pt` fast lag in `41750726`).
- **Revisit When:** After all 3 Stage 2d Base 25k runs complete (~15h), lock the winning pure-PMI recipe and launch the `B=1024` WSD scaling study (`S2-005`).
- **Evidence:** `src/models/mrepr.py` (`_build_hybrid_block_perm`, `pmi_kl_mi_weight`, `mdlm_partition_log_probs`), `tests/test_stage1_pipeline.py` (10/10 passing), `docs/LEDGER.md` `S2-003`, `S2-004`.




