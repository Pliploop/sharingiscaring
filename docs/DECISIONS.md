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
