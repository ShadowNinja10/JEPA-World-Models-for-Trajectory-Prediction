# CSCI-GA 2572 — Final Project: JEPA World Model

> Learn a **JEPA** (Joint Embedding Predictive Architecture) world model from exploratory trajectories in a two-room toy world, and show that its **predicted representations** encode the agent’s true \((x,y)\) position (via probing). :contentReference[oaicite:0]{index=0}

---

## Problem Statement

We’re given ~2.5M frames of random trajectories from a **two-room** environment (rooms separated by a wall with a door). The agent is a dot; it can’t pass through walls except via the door. Different trajectories feature **different wall/door layouts**, so a good representation must capture **layout geometry** and **agent dynamics**. The JEPA is trained to predict the **representation** of future observations (not to reconstruct pixels), and later we **probe** these predicted representations to decode the agent’s global position. Lower MSE on probing ⇒ better representations. :contentReference[oaicite:1]{index=1} :contentReference[oaicite:2]{index=2}

**Why this is hard:** **Collapse**—the network could map everything to a constant embedding to minimize a naïve energy, yielding useless features. The core of the project is **preventing collapse** while training a predictive representation model. :contentReference[oaicite:3]{index=3}

---

## Our Approach (JEPA + Collapse Prevention)

### JEPA setup (high-level)
- **Encoder** \(Enc\_\(\theta\)\): maps an observation \(o_n\) to a state embedding \(s_n\).
- **Predictor** \(Pred\_\(\phi\)\): predicts the next state embedding \(\tilde{s}_n\) from a previous state plus action.
- **Target Encoder** \(Enc\_\(\psi\)\): produces target embeddings \(s'_n\) for the energy \(F(\tau)=\sum_n D(\tilde{s}_n, s'_n)\).
- **Distance \(D\)** is defined in representation space; **no image reconstruction** is allowed. :contentReference[oaicite:4]{index=4}

### Architecture decisions that mattered
- **CNN backbone** with spatial structure preserved (encoder: 2×Conv → MaxPool; predictor: 2×Conv → Residual block). Keeping spatial grids helped the model learn **relative positions** between agent and door. :contentReference[oaicite:5]{index=5}
- **Action projection as planes** (MuZero-style): broadcast \(\Delta x, \Delta y\) into **2 action planes** (e.g., \(2\times H\times W\)) and **concatenate** with the encoded state fed to the predictor. This steers embeddings in a **spatially meaningful** way versus a flat MLP projection. :contentReference[oaicite:6]{index=6} :contentReference[oaicite:7]{index=7}

### Collapse prevention (what we tried)
1. **VicReg** — add **variance**, **invariance**, and **covariance** regularizers to encourage diverse, non-redundant features while matching pairs. We used VicReg terms as the **JEPA distance \(D\)** component. :contentReference[oaicite:8]{index=8} :contentReference[oaicite:9]{index=9}
2. **Barlow Twins** — explored as an alternative redundancy-reduction regularizer. :contentReference[oaicite:10]{index=10}
3. **BYOL-style moving average** — update the **target encoder** as a slow exponential moving average of the online encoder to stabilize training and **avoid trivial solutions**. We combined this with VicReg for our best results. :contentReference[oaicite:11]{index=11} :contentReference[oaicite:12]{index=12}

> **Key insight:** Spatial action planes + CNN predictor gave the biggest jump; **EMA target** (BYOL-style) then stabilized training and cut probing loss further. :contentReference[oaicite:13]{index=13}

---

## Training Pipeline (conceptual)

1. Encode \(o_0\) → \(s_0\); form **action planes** from \(u_{t-1}=(\Delta x,\Delta y)\).
2. Predict \(\tilde{s}_t = Pred\_\phi([s_{t-1} \,||\, \text{action\_planes}])\).
3. Get target \(s'_t = Enc\_\psi(o_t)\) (with **EMA** parameters).
4. Compute energy \(D(\tilde{s}_t, s'_t)\) using **VicReg-style** terms; add invariance/variance/covariance components; stop gradient through the target path.
5. Backprop through the online encoder and predictor only. :contentReference[oaicite:14]{index=14}

(We illustrate this flow in the report with an architecture diagram.) :contentReference[oaicite:15]{index=15}

---

## What We Tried (and What Happened)

| Stage | Change | Takeaway |
|---|---|---|
| **1. Flat action MLP** | CNN encoder to **1×512**, action \(1×2\) → **1×512** via linear, then concat | **Bad** probing (≈ 280/200). Flat projection ignores spatial structure; encourages collapse. :contentReference[oaicite:16]{index=16} |
| **2. Action to 2×4×4** | Project action to **2×4×4**, concat with **64×4×4** state; deeper CNN | Better (≈ 230/150) but **still collapses** (within ~1 epoch). :contentReference[oaicite:17]{index=17} |
| **3. Add VicReg terms** | Variance (hinge), covariance decorrelation, invariance | Improves (≈ 100/80) but collapse persists later; suggests regularization helps but **not sufficient**. :contentReference[oaicite:18]{index=18} |
| **4. Spatial action planes + better CNN** | Predictor with residual; **broadcast action planes** (2×8×8) appended to encoded state | Big jump (≈ 50/30). Spatially guided dynamics modeling matters. :contentReference[oaicite:19]{index=19} |
| **5. EMA target (BYOL-style)** | Target encoder = **moving average** of online | **Huge stability**; probing ≈ 4/10. Prevents trivial symmetry solutions. :contentReference[oaicite:20]{index=20} |
| **6. Fine-tuning** | Activations, inits, LR; **LeakyReLU** | Best: **2.54** (probe_normal), **5.21** (probe_wall), **4.96** (wall_other), **36.00** (expert). :contentReference[oaicite:21]{index=21} |

> Final results: **probe_normal 2.54**, **probe_wall 5.21**, **probe_wall_other 4.96**, **probe_expert 36.00**. :contentReference[oaicite:22]{index=22}

---

## Why the Final Method Works

- **Spatial bias** (CNN + action planes) aligns the predictor with **geometric dynamics** (walls, door), avoiding shortcuts that lead to collapse. :contentReference[oaicite:23]{index=23}
- **VicReg** keeps features **diverse and non-redundant** (variance & covariance terms) while still enforcing pairwise invariance. :contentReference[oaicite:24]{index=24}
- **BYOL-style EMA** creates an asymmetric target that **moves slowly**, stabilizing learning and discouraging trivial alignment. :contentReference[oaicite:25]{index=25} :contentReference[oaicite:26]{index=26}

---

## Limitations & Future Work

- **Probe-expert** underperforms (≈36 MSE): complex trajectories push beyond our current inductive bias/generalization. Potential fixes: stronger/decoupled encoders, **3D embeddings**, staged curriculum on prediction horizon (e.g., 4 → 8 → 17), or integrating **Barlow Twins-style** objectives more tightly. :contentReference[oaicite:27]{index=27}

---

## Repo Guide (high-level)
- `main.py` / `evaluator.py`: run the **probing evaluation**; plug in your trained model where marked.  
- `models/`: encoder, predictor, **action-plane** projection utility.  
- `train.py`: JEPA training loop with **VicReg loss** and **EMA target**.  
- `assets/`: architecture and environment figures.

> Data paths for training and probing follow the course spec (e.g., `/scratch/DL24FA/train`, `/scratch/DL24FA/probe_normal/*`, `/scratch/DL24FA/probe_wall/*`).

---

