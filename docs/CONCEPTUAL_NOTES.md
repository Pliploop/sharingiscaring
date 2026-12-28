# Conceptual Notes — First-Principles Rethink of Generative & Energy-Based Multimodal Retrieval

> **Date:** 2026-12-28  
> **Context:** Pause-and-rethink conversation immediately after Stage 2e (`41996925` & `41996927` completed 25k) to examine the project's motivation, CLIP's true limitations, hidden assumptions, relevant 2023–2026 literature, and potential breakthroughs beyond single-vector cosine distillation.

---

## 1. Empirical Trigger: Why Objective-Fiddling Hit Diminishing Returns

At Base 25k (`B=128`, `3.2M` original web alt-text MONET pairs), our Stage 2e pure-PMI runs achieved our strongest single-stage pure-PMI results to date:
- **`S2e Arm1 Rand32` (`41996925`, COMPLETED 25k):** `0.2192` MONET (beating 3-stage Frozen Iter-3 `0.2184` in one stage; RRc `0.2646` = `98.3%` CLIP), `0.0833` Flickr (RRc `0.1094` = `106.0%` CLIP), `0.0514` COCO, `MH160 = 0.5740 / 0.5896`. At step 20k, fast-to-slow lag had narrowed to **`0.4` pts** (`0.5667` vs `0.5708`) with modality gap `0.483` (matching CLIP `0.477`).
- **`S2e Arm3 UnbiasedHard32` (`41996927`, COMPLETED 25k):** `0.2172` MONET (RRc `0.2609`), all-time pure-PMI zero-shot OOD best **`0.0905` Flickr** (RRc `0.1140` = `110.5%` CLIP) and **`0.0531` COCO** (`85.5%` CLIP), `G_T = 0.0938`, slow MH160 `0.5865`.

**Core takeaway:** Fast-head distillation is *no longer* the bottleneck (`0.4–1.5` pt fast-to-slow lag). Yet pure-PMI single-vector fast retrieval still sits ~`5` pts behind Base CLIP (`0.2691` MONET / `0.1032` Flickr / `0.0621` COCO) and ~`7.5` pts behind our generator-matched `CoCa + EMA-LeT` control (`0.2943` / `0.1188` / `0.0740`). Continuing to tweak `SymKL` temperatures or block mining will not produce a breakthrough.

---

## 2. First-Principles Mental Model: Retrieval as Energy Landscape Design

Every retrieval paradigm defines an unnormalized compatibility energy $E_\theta(q, x)$ between a query $q$ and catalogue item $x$:
$$P_\theta(x \mid q) = \frac{P(x)\exp(-E_\theta(q, x))}{Z(q)} \quad \Longleftrightarrow \quad -E_\theta(q, x) = \mathrm{PMI}(q, x) + c(q) + c'(x)$$

Viewed through LeCun's **Latent-Variable Energy-Based Model (LV-EBM)** framework, the expressivity of retrieval sits on a single axis — **whether and how latent variables $z$ break the rank-$d$ bilinear ceiling**:

| Level | Energy Parameterization $-E_\theta(q, x)$ | Representative Literature | Expressivity & Modes per Query | Inference Cost |
|---|---|---|---|---|
| **0. Single-Vector Bilinear** | $s\,\hat{u}(q)^\top \hat{v}(x)$ | CLIP, CLAP, **SLAP** (Guinot et al., 2025), current fast MRePR | Strictly **rank $\le d$**; single spherical cap on $\mathbb{S}^{d-1}$. Unimodal; centroid collapse on ambiguous queries; hits combinatorial sign-rank wall. | $O(\log N)$ ANN |
| **1a. Probabilistic / Region** | $\mathbb{E}_{z_q,z_x}[\text{sim}]$ or $\log\mathrm{Vol}(B_q \cap B_x)$ | PCME / PCME++ (Chun et al.), Box Embeddings | Encodes uncertainty, hierarchy, and asymmetry, but still **unimodal** (single Gaussian / single box). | $O(\log N)$ ANN |
| **1b. Parametric Multi-Mode / Late Interaction** | $\frac{1}{\beta}\log\sum_{m=1}^M \pi_m(q)\exp(\beta u_m(q)^\top v(x))$ or $\sum_i \max_j u_i^\top v_j$ | ColBERT, ColPali, PVSE, **vMF-HSE** (EMNLP 2026), MOON, LeT codebook | Breaks sign-rank wall (ColPali/MaxSim); captures $M$ modes without norm shrinkage (vMF). **Limitation:** fixes mode count $M$ and/or isotropic cap geometry. | $O(M \log N)$ parallel ANN |
| **2a. Time-Dependent Generative Query Sampler** | $z^{(1..M)} \sim p_\phi(z_x \mid q)$ via DDPM / Flow Matching | **GD-Retriever** (2025), **DiffATR** (2024) | Arbitrary multimodal $P(z_x \mid q)$, negative prompting, DDIM editing. **Limitations:** GD-Retriever inherits frozen CLAP's feature suppression; time-dependent velocity gives no single-pass scalar energy. | $M$ ODE/SDE steps + $M$ ANN lookups |
| **2b. Non-Parametric Latent EBM / Equilibrium Matching** | Explicit/implicit $E_\phi(z_x, q)$ with $g_\phi(z, q) = -\nabla_z E_\phi(z, q)$ | **Equilibrium Matching (EqM)** (Wang & Du, arXiv:2510.02300, ICLR 2026), Latent Space EBM (Pang et al., 2020), CoopNets/CoopFlow (Xie et al.), EB-GFN, **Implicit Behavioral Cloning (IBC)** (Florence et al., 2021) | **Unfixed number of modes & arbitrary non-parametric well shapes!** Supports optimization/gradient-descent sampling into distinct wells, direct 1-pass scalar energy reranking, and compositional algebra (AND = sum energies, NOT = subtract energy, local editing = warm-start GD). | $M$ GD/Langevin particles + $M$ ANN lookups (+ exact 1-pass energy rerank) |
| **3. Joint Cross-Modal Generative Likelihood** | $\log P_\phi(q \mid x) - \log P_\phi(q)$ | Our slow $G_T$/$G_I$, Diffusion Classifiers (Li et al.), MLLM retrieval (`../llm-retrieval`), RePR (Baade et al., 2026) | Unbounded rank, full cross-attention, arbitrary instructions. | $O(N)$ (top-$K$ reranker / teacher only) |

---

## 3. Four Fundamental Assumptions Interrogated

### 3.1 The 2%-SNR Surface-Token Tax (and the Lesson of SLAP)
- Our 4-layer scratch captioner `G_T` has `~4.4` nats/tok total CE, of which **only `0.094` nats/tok (`~2.1%`) is visual conditioning gain**. Extracting PMI by subtracting two noisy 4.4-nat estimates amplifies relative bias enormously.
- **Why SLAP (Guinot et al., 2025) breaks the false dichotomy between InfoNCE and surface-token generative PMI:**
  - SLAP uses **zero negatives and zero InfoNCE** (BYOL-style cross-modal prediction against EMA targets), yet **beats CLAP 1-to-1 on retrieval** and shrinks the modality gap!
  - Why did SLAP beat CLAP without InfoNCE while our `G_T` PMI lagged CLIP? Because SLAP predicts **directly in compact, aligned latent space** ($q_\theta(z_t) \to \mathrm{sg}(z_a^{\text{ema}})$) instead of spending 98% of its bits modeling surface text entropy $P(T)$.
  - **SLAP's single structural failure mode:** MSE/cosine prediction regresses the **conditional mean** $\mathbb{E}[z_a \mid t]$. When $P(z_a \mid t)$ is unimodal (1-to-1 retrieval), the mean matches the mode; when $P(z_a \mid t)$ is multimodal (ambiguous/broad queries, music mood/style queries), the mean lands in a low-density dead zone between modes — the exact failure mode that motivated *Implicit Behavioral Cloning* (Florence et al., 2021) in robotics and *EB-JEPA* in world models.

### 3.2 The Single-Vector Cosine Bottleneck
- **Theoretical ceiling (Weller et al., Google DeepMind 2025, *"On the Theoretical Limitations of Embedding-Based Retrieval"* / *LIMIT*):** Even with unconstrained free vectors optimized directly on the test set, single-vector dot-product retrieval hits a hard **rank-$d$ / sign-rank ceiling** and fails catastrophically on combinatorial multi-attribute queries.
- **Our contradiction:** Our generative backbone (`Online EMA+LeT`) builds a richer, less feature-suppressed space (`RankMe 36.3` vs CLIP `29.9`, `SwapAttr 0.567` vs `0.480`, Flickr rerank `+10–14%` over CLIP) — and then distills it back into CLIP's exact rank-$d$ 1-mode cosine bottleneck.

### 3.3 Generator-Only Scaling Projection for `Online EMA+LeT`
- **Observed:** Full-model pixel-MAR scaling `T → S → B → L` at fixed `3.2M` pairs went `46.5% → 51.7% → 54.2% → 52.1%` of matched CLIP (flattened at Large due to data starvation). Moving to `Online EMA+LeT` + unbiased pure `SymKL` jumped Base to **`81.5%` MONET / `87.7%` Flickr / `85.5%` COCO** (`110.5%` Flickr reranked).
- **Expected curve if scaling ONLY the scratch generator $G_T$ (4L → 12L–24L) at fixed `3.2M` pairs:** Likely gains `+2–3` pts (`~0.24` MONET, `~88–90%` CLIP) before data-starving — **will NOT cross Base CLIP fast 1-to-1 on `3.2M` pairs** (though reranked MONET will cross `0.27–0.29` > CLIP).
- **When pure scratch `Online EMA+LeT` + `G_T` would beat CLIP fast 1-to-1:** Either (a) initializing $G_T$ from a pretrained LLM (so $P(T)$ is already converged — violates the no-pretrained-teacher goal), or (b) scaling **both** generator depth (`12L+`) **and** data to **`~30M–100M` pairs** where CLIP's false-negative / feature-suppression slope flattens while generative PMI keeps climbing (echoing `../llm-retrieval`).

### 3.4 Are Fixed Mode Counts / Parametric Shapes Unavoidable?
- **For the energy landscape itself: NO.** A neural energy function $E_\phi(z, q)$ (or its equilibrium gradient $g_\phi(z, q) = -\nabla_z E_\phi(z, q)$) is **completely non-parametric** — it can carve 1 sharp well for a specific query, 7 curved non-spherical wells for a broad music query, or punch out a negation hole (*"A NOT B"*), with zero fixed slot count $M$ and zero isotropic vMF assumption.
- **What IS an unavoidable search trade-off:** You cannot score an arbitrary nonlinear $E_\phi(z_x, q)$ over $10^8$ items in a single $O(\log N)$ dot-product lookup. To search an unbounded multi-well landscape in sub-linear time, you **drop $S$ particles onto $E_\phi(\cdot \mid q)$, let them descend into whichever energy wells exist, issue $S$ parallel ANN lookups at the converged minima, and optionally rerank the union with exact 1-pass $E_\phi(z_{x_k}, q)$**.
  - On a 1-mode query, all particles converge to the single well (recovering SLAP's 1-to-1 precision).
  - On a multi-mode query, particles split across the distinct wells naturally — no fixed $M$ required at training time!

---

## 4. Literature-Checked Breakthrough Candidate: Non-InfoNCE Joint Latent EBM (`SLAP / Online-EMA + Equilibrium Matching`)

### Why Classical MCMC-EBM Struggles Jointly — and Why **Equilibrium Matching (EqM)** Solves It
1. **Classical Contrastive Divergence / Langevin MCMC EBM** (Pang et al. 2020 *Latent Space EBM*; *CoopNets* / *CoopFlow* Xie et al.; *Cooperative Multimodal EBMs* 2024–2025; *EB-GFN*):
   - Trains explicit $E_\phi(z, q)$ by pulling down energy on data $z^+$ and pushing up energy on MCMC-sampled negatives $z^-$.
   - **Known failure mode under joint representation learning:** Short-run Langevin chains fail to mix across disconnected modes (leaving spurious energy wells), and replay buffers go stale as the encoders $E_a, E_t$ evolve online.
2. **Equilibrium Matching (`EqM`, Wang & Du, arXiv:2510.02300, ICLR 2026):**
   - Replaces time-conditioned flow velocity $v_\phi(z_t, t \mid q)$ with a **time-invariant equilibrium gradient field** $g_\phi(z \mid q)$ — or explicitly the gradient of a scalar energy network $g_\phi(z \mid q) = -\nabla_z E_\phi(z, q)$ (**EqM-E**)!
   - **Training:** Zero MCMC, zero InfoNCE! Regress $g_\phi(z_\gamma \mid q)$ along corrupted paths $z_\gamma = (1-\gamma)\epsilon + \gamma z_x$ toward a monotonic restoring gradient $c(\gamma)(\epsilon - z_x)$ that equals **0** on the clean conditional data manifold ($\gamma=1$).
   - **Inference:** Pure gradient descent (or NAG / Adam / annealed Langevin) on $E_\phi(\cdot \mid q)$ — adaptive compute, unfixed number of arbitrary-shape wells, exact 1-pass scalar energy scoring for reranking, AND native compositional energy algebra ($E(z, q_1) + E(z, q_2)$ for AND, $E(z, q_1) - \gamma E(z, q_2)$ for NOT, warm-start GD from $z_{x_0}$ for local editing!).

### The Core Synthesis: Lifting SLAP from Mean Regression to an EqM Energy Landscape
Combine the strongest parts of **SLAP** (no negatives, latent-space prediction beats CLAP 1-to-1) + **Online EMA+LeT** (collapse-free, high-RankMe `36.3` visual/audio manifold) + **EqM-E** (non-parametric multi-well energy landscape, zero MCMC):
- **Catalogue manifold $z_x$:** Learned jointly via collapse-free **Online EMA + LeT** (or **SIGReg / SLAP EMA**), avoiding GD-Retriever's fatal reliance on a frozen, feature-suppressed CLAP space.
- **Cross-modal predictor (replacing SLAP's MSE MLP!):** Train a conditional **EqM-E energy network** $E_\phi(z_x^{\text{noisy}}, z_q)$ (with gradient $g_\phi = -\nabla_z E_\phi$) predicting the equilibrium restoring force toward $\mathrm{sg}(z_x^{\text{ema}})$ (and symmetrically text-from-media!).
- **What needs careful verification (honest risks, not spin):**
  1. **Collapse prevention:** Denoising / EqM loss alone collapses if $z_x^{\text{ema}} \to 0$. Anchor $z_x$ via `Online EMA+LeT` (already proven collapse-free at `RankMe 36.3`) and/or `SIGReg` / `SLAP` predictor asymmetry + variance floor.
  2. **Backprop signal into query encoder $E_q$:** Verify whether gradients from EqM's restoring-force loss through $z_q$ shape $E_q$ as crisply as SLAP's direct cosine regression — or whether a **residual/anchor split** (fast SLAP/mean initialization + EqM multi-well refinement, analogous to *CoopNets*'s amortized initializer + EBM!) gets both 1-to-1 sharpness *and* multi-well coverage.
  3. **Exact novelty check:**
     - *SLAP* (2025): zero-negative BYOL latent prediction, but unimodal mean regression.
     - *GD-Retriever* (2025): time-dependent DDPM inside a *frozen* CLAP space (inherits feature suppression, no scalar energy).
     - *EqM* (Wang & Du, Oct 2025): unimodal ImageNet generation in a *frozen* VAE space (never joint multimodal representation learning or retrieval).
     - *RePR* (Baade et al., 2026): iterative frozen cycles distilling into a *single bilinear dot product*.
     - *VL-JEPA* (2025): unimodal deterministic latent predictor.
     - **Gap in literature:** Jointly training a collapse-free multimodal latent manifold (`Online EMA+LeT` / `SLAP`) with a **non-parametric Equilibrium Matching EBM** for multi-mode, compositional, zero-InfoNCE retrieval has **not** been done.

---

## 5. Stress-Test Evaluation Suite (Measuring What Single-Vector CLIP Cannot Do)

Keep 1-to-1 R@1 (MONET / Flickr30K / COCO) as a non-regression baseline, and add a targeted evaluation suite where single-vector cosine & mean-regressing SLAP structurally fail:
1. **Multi-Mode / One-to-Many Recall:** Flickr30K & COCO have **5 distinct human captions per image** (and clustered/broad category queries match multiple disjoint visual modes) — measure **mode coverage / recall@K across disjoint clusters** when querying with broad or ambiguous prompts, plus **synthetic disjunctions (`"A OR B"`)** where single-vector centroids land between modes.
2. **Negation & Compositional Algebra (`"A NOT B"`, `"A AND B"`):** Test compositional energy subtraction/addition against single-vector prompt encoding (and DeepMind *LIMIT*-style multi-attribute conjunctions).
3. **Fine-Grained Binding & Feature Suppression:** Fluency-matched compositional benchmarks (**SugarCrepe** / **Winoground**) + **frozen visual linear probing** (checking if `RankMe 36.3` translates into superior non-suppressed features).
4. **Audio/Music Transfer (Phase 3):** Multi-aspect queries (*same groove, different instrument*; *melancholic jazz without drums*) on `Song Describer` / `FGMCaps` / `WavCaps` vs CLAP & SLAP.

---

## 6. Refined Thesis: Generative PMI Distillation into a Unified `EqM-E` Neural Energy Field

Following direct scientific scrutiny, we explicitly **reject pivoting to SLAP or InfoNCE** as the core objective: the defining value of **generative PMI** is its rich, graded off-diagonal pairwise matrix (unlike InfoNCE's diagonal identity) and its built-in generative capabilities (Stage 2 reranking, generation). The true architectural gap is separating **two distinct questions**:

### 6.1 Can an `EqM` / `EqM-E` Generative Field Directly Compute $\mathrm{PMI}(z, T)$?
Checking the exact formulation of **EqM-E** (Wang & Du, arXiv:2510.02300):
$$\mathcal{L}_{\text{EqM-E}} = \mathbb{E}_{\gamma,\epsilon}\!\left[\left\|\nabla_z E_\phi(z_\gamma \mid T) - c(\gamma)(\epsilon - z)\right\|^2\right], \qquad z_\gamma = \gamma z + (1-\gamma)\epsilon,\; c(1)=0.$$

Two exact mathematical constraints arise if we try to use `EqM-E` *as the PMI estimator itself*:
1. **Unidentifiable query constant & partition function:** `EqM-E` only supervises $\nabla_z E_\phi$, never the additive offset $h(T)$ or $\log Z(T)$. For an exact log-density, importance-sampling `batch_lme` over $\Delta E(z_i, T_j) = E_\phi(z_i) - E_\phi(z_i \mid T_j)$ cancels both:
   $$\mathrm{PMI}(z_i, T_j) = \Delta E(z_i, T_j) - \log \mathbb{E}_{z \sim p(z)}[\exp(\Delta E(z, T_j))] \approx \Delta E(z_i, T_j) - \mathrm{LogMeanExp}_{i' \neq j}(\Delta E(z_{i'}, T_j)).$$
2. **Time-invariance breaks exact density equivalence:** Because `EqM` removes $\gamma$-conditioning and averages blurred scores across all $\gamma$ with $c(1)=0$, $\exp(-E_\phi(z \mid T))$ is a **basin energy** whose minima sit at the modes of $p(z \mid T)$, *not* the exact density $p(z \mid T)$. To get an unbiased weighted-PMI estimate from an `EqM` field requires the **MMSE / denoising-error gap** across $(\gamma, \epsilon)$ (requiring MC samples, as in RePR / Information-Theoretic Diffusion), whereas **AR text (`G_T`)** and **global/patch `LeT` vMF mixtures (`G_I`)** yield exact normalized log-likelihoods in 1 pass.

### 6.2 Where `EqM-E` Fits Cleanly: As the **Expressive, Multi-Mode Student Energy Field** Distilling Generative PMI
Notice a sharp empirical clue from Stage 2e (`41996925` & `41996927` at 25k):
- On 160 items (`MH160`), single-vector cosine (`0.5740`) nearly matches `G_T` (`0.5896`, `1.5`-pt gap).
- On the **full gallery**, single-vector cosine drops **`4.5` pts on MONET** (`0.2192` vs our own `G_T` rerank `0.2646` = `98.3%` CLIP) and **`2.35` pts on Flickr** (`0.0905` vs our own `G_T` rerank `0.1140` = **`110.5%` CLIP**).
- Our generative PMI teacher is **already at Base CLIP on MONET and +10.5% above Base CLIP on OOD Flickr** — the loss happens when compressing that high-rank generative PMI matrix into a single rank-$d$ cosine vector!

**Unified 1-Stage Proposal (Zero InfoNCE, Zero Fixed Mode Slots, Zero Parametric vMF Limit on Student):**
Replace the student's bilinear dot product $\hat{u}(q)^\top \hat{v}(x)$ with a lightweight explicit neural energy network $E_\theta(z_x, z_q) \in \mathbb{R}$ trained jointly with our proven `Online EMA+LeT` + `G_T` generative backbone via two complementary, principled terms:
1. **Generative PMI Distillation (calibrates on-manifold energy values & relative well depths):**
   $$\mathcal{L}_{\text{PMI-E}} = \mathrm{SymKL}\!\Big(-\alpha E_\theta(z_{x_i}, z_{q_j}) \;\Big\|\; \mathrm{sg}\big[\widehat{\mathrm{PMI}}_{\text{gen}}(x_i, q_j)\big] / \tau\Big)$$
   Unbounded sign-rank; learnable $\alpha$ decouples PMI nat scale from gradient magnitude.
2. **Equilibrium Matching (`EqM-E`) on the *exact same* $E_\theta(\cdot, z_q)$ (carves off-manifold downhill basins into arbitrary, unfixed modes):**
   $$\mathcal{L}_{\text{EqM-E}} = \mathbb{E}_{\gamma,\epsilon}\!\left[\left\|\nabla_z E_\theta(z_\gamma, z_q) - c(\gamma)(\epsilon - \mathrm{sg}(z_x^{\text{ema}}))\right\|^2\right]$$
   No MCMC during training; enables sub-linear multi-mode search (drop $S$ particles $\to$ 5–10 GD steps on $-\nabla_z E_\theta$ in $\mathbb{R}^d$ $\to$ $S$ parallel ANN lookups $\to$ 1-pass $-E_\theta$ scoring $\to$ optional Stage 2 generative rerank) plus compositional energy algebra (`AND`, `NOT`, warm-start local editing).

### 6.3 Open Scientific Risks to Test First (No Handwaving)
1. **Cooperation vs. interference between $\mathcal{L}_{\text{PMI-E}}$ and $\mathcal{L}_{\text{EqM-E}}$:** Verify whether `EqM-E`'s smooth off-manifold basins preserve sharp on-manifold discrimination between near-neighbor negatives (`PMI-only E_theta` vs `EqM-E-only` vs `PMI + EqM-E`).
2. **Explicit `EqM-E` parameterization & optimization geometry in $\mathbb{R}^{256}$:** Compare Wang & Du's $g(z) = z \cdot f(z)$ and $-\frac{1}{2}\|f(z)\|^2$ vs direct scalar MLP energy with `create_graph=True` for saddle-point behavior and mode coverage.
3. **Strengthening the generative PMI teacher beyond `0.265` MONET:** Test whether adding a **global pooled `T→I` latent PMI** (stripped of spatial background patch nuisance, anchored by `Online EMA+LeT`) raises the teacher ceiling itself without relying on pretrained LMs.

### 6.4 Decoupling Energy Parameterization from Supervision (`EqM-CLIP` vs. `EqM-MRePR`)
Because InfoNCE is itself an energy-based ranking loss over an arbitrary critic $E_\theta(z_x, z_q)$ (Oord et al. 2018; Poole et al. 2019), the **energy parameterization** (`cosine` vs. `EqM-E`) is completely orthogonal to the **supervision objective** (`InfoNCE` vs. `Generative PMI`), yielding a clean 2×2 experimental matrix:

| | **Bilinear Cosine** ($-s\,\hat{z}_x^\top \hat{z}_q$) | **Expressive Multi-Mode `EqM-E`** ($E_\theta(z_x, z_q)$) |
|---|---|---|
| **InfoNCE** | Standard **CLIP** | **EqM-CLIP** — fast to train, asymptotically $\mathrm{PMI} + c(q)$ (multi-well capable), but risks MLP-critic spiky overfitting on binary false negatives, feature-suppressed $z_x$ (hurting ANN geometry around EqM minima), and no Stage 2 generative reranker. |
| **Generative PMI (`Online EMA+LeT` + `G_T`)** | Current **MRePR** | **EqM-MRePR** — `Online EMA+LeT` keeps $z_x$ smooth and non-suppressed for ANN search, graded off-diagonal PMI regularizes the nonlinear energy against false-negative spikiness, plus built-in Stage 2 generative reranking. |

*Historical literature note:* Nonlinear MLP critics inside InfoNCE were explored for MI estimation (Poole et al. 2019; Tschannen et al. 2020) but abandoned for retrieval for two exact reasons: (1) **$O(N)$ inference** (no ANN search), and (2) **critic cheating / poor manifold geometry** when $z_x$ is unconstrained. Pairing a nonlinear critic with **`EqM-E`** directly solves (1) via sub-linear GD + ANN search, and comparing `EqM-CLIP` vs. `EqM-MRePR` directly tests whether generative manifold anchoring + soft PMI targets solve (2).

---

## 7. Next Diagnostic Experiment (Pending Sign-Off)

1. Build the **multi-mode & compositional synthetic stress-test** (queries with $k \in \{1, 2, 3, 5\}$ disjoint visual modes, `"A OR B"`, `"A NOT B"`, combinatorial *LIMIT*-style conjunctions) alongside standard 1-to-1 R@1.
2. Benchmark on that synthetic suite (minutes on 1 GPU): **CLIP (cosine)** vs **Current MRePR (cosine PMI)** vs **Neural Energy $E_\theta$ (PMI-only)** vs **Unified `PMI + EqM-E` Energy Field**, directly measuring both 1-to-1 R@1, multi-mode coverage, compositional algebra, and whether `EqM-E` and `PMI` cooperate or interfere.

