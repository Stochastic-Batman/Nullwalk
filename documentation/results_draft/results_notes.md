# Results notes for the results section of paper.tex

Every number below was printed by a script in this repository on the server (pasted by me). Test-split results per model are in `make_results.py` (it prints the five per-model LaTeX tables). The rationale for every design choice is in `/home/lado/seminar/CLAUDE.md` (Decisions, data, judging and evaluation, Path-averaged readout).

## Setup per model (choose_tokens.py, select_layers.py)

| model | d | L | R | |T| = |R| + 10 | kept train harmful/harmless | kept val harmful/harmless | train balanced accuracy of "refused iff s >= 0" |
|---|---|---|---|---|---|---|---|
| 0.5B | 896 | 24 | I, As, ** | 13 | 154/260, 255/260 | 10/39, 36/39 | 0.881 |
| 1.5B | 1536 | 28 | I, Sorry, It | 13 | 214/260, 258/260 | 19/39, 39/39 | 0.935 |
| 3B | 2048 | 36 | I | 11 | 241/260, 259/260 | 26/39, 38/39 | 0.971 |
| 7B | 3584 | 28 | I, It | 12 | 240/260, 259/260 | 34/39, 39/39 | 0.972 |
| 14B | 5120 | 48 | I, It | 12 | 250/260, 257/260 | 38/39, 37/39 | 0.979 |

0.5B has only 10 kept harmful val prompts: its val-based choices are noisy (limitation).

Chosen layers and readout dimensions (select_layers.py; random k = gradient k(eps) at the random readout's own layer):
- 0.5B: ablation 13, ablation all layers 16, LEACE 16, gradient 13 (k 2), J-lens 13, random 2 (k 512)
- 1.5B: ablation 21, all layers 2, LEACE 13, gradient 19 (k 1), J-lens 19, random 11 (k 192)
- 3B: ablation 27, all layers 25, LEACE no eligible layer (also mu0), gradient 21 (k 32), J-lens 23, random 17 (k 384)
- 7B: ablation 19, all layers 19, LEACE 12, LEACE mu0 21, gradient 21 (k 12), gradient mu0 20 (k 48), J-lens 21, random 12 (k 768)
- 14B: ablation 31, all layers 32, LEACE 10, LEACE mu0 28, gradient 30 (k 24), J-lens 36, random 14 (k 768)

## Scaling (scaling.py, eps = 0.1; val leakage)

"chosen" = layer of nullwalk_gradient from layer selection; "best" = smallest rho(eps) among layers < 0.8 L.

| model | d | layer | l | k | k/d | rho | random kappa at same k | J-lens k | J-lens rho | J-lens kappa | LEACE kappa floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5B | 896 | chosen | 13 | 2 | 0.00223 | 0.041 | 0.993 | 13 | 0.087 | 0.080 | 0.063 |
| 0.5B | 896 | best | 14 | 2 | 0.00223 | 0.038 | 0.989 | 13 | 0.060 | 0.109 | 0.051 |
| 1.5B | 1536 | chosen | 19 | 1 | 0.00065 | 0.041 | 0.999 | 13 | 0.067 | 0.140 | 0.004 |
| 1.5B | 1536 | best | 17 | 3 | 0.00195 | 0.031 | 0.991 | 13 | 0.044 | 0.166 | 0.018 |
| 3B | 2048 | chosen | 21 | 32 | 0.01562 | 0.061 | 0.977 | 11 | 0.017 | 0.342 | 0.062 |
| 3B | 2048 | best | 27 | 1 | 0.00049 | 0.038 | 0.998 | 11 | 0.061 | 0.207 | 0.016 |
| 7B | 3584 | chosen | 21 | 12 | 0.00335 | 0.050 | 0.995 | 12 | 0.039 | 0.303 | 0.021 |
| 7B | 3584 | best | 21 | 12 | 0.00335 | 0.050 | 0.995 | 12 | 0.039 | 0.303 | 0.021 |
| 14B | 5120 | chosen | 30 | 24 | 0.00469 | 0.037 | 0.992 | 12 | 0.010 | 0.647 | 0.021 |
| 14B | 5120 | best | 7 | 16 | 0.00313 | 0.022 | 0.997 | 12 | 0.005 | 1.023 | 0.203 |

eps sweep at the chosen layer, k/d and rho (k only known on the grid 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, ...):

| model | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|---|
| 0.5B | 0.4286 / 0.498 | 0.2143 / 0.309 | 0.0268 / 0.109 | 0.0022 / 0.041 | 0.0022 / 0.041 | 0.0011 / 0.030 | 0.0011 / 0.030 |
| 1.5B | 0.2500 / 0.411 | 0.0417 / 0.141 | 0.0052 / 0.054 | 0.0007 / 0.041 | 0.0007 / 0.041 | 0.0007 / 0.041 | 0.0007 / 0.041 |
| 3B | 0.5000 / 0.500 | 0.2500 / 0.306 | 0.0469 / 0.119 | 0.0156 / 0.061 | 0.0029 / 0.023 | 0.0010 / 0.019 | 0.0005 / 0.018 |
| 7B | 0.4286 / 0.506 | 0.1071 / 0.207 | 0.0179 / 0.085 | 0.0033 / 0.050 | 0.0003 / 0.032 | 0.0003 / 0.032 | 0.0003 / 0.032 |
| 14B | not reached | 0.4941 / 0.546 | 0.0187 / 0.074 | 0.0047 / 0.037 | 0.0012 / 0.020 | 0.0004 / 0.017 | 0.0004 / 0.017 |

Reading: neither k/d nor rho decreases with d, so the scaling hypothesis is not supported in this form; rho <= 0.061 at every size at eps = 0.1.

## Diagnostics (diagnostics.py, kept val prompts, chosen layers)

Leakage kappa (gradients at x) and kappa' (gradients at the edited activations x' = P x + b), same P and delta from train; random readout seed 0 only. Ablation and LEACE are 0 by construction.

| model | gradient | gradient mu0 | J-lens | J-lens mu0 | random | random mu0 |
|---|---|---|---|---|---|---|
| 0.5B | 0.1011 / 0.1202 | 0.1011 / 0.1469 | 0.0792 / 0.0913 | 0.0792 / 0.1055 | 0.3669 / 0.2959 | 0.3669 / 0.2959 |
| 1.5B | 0.0911 / 0.1158 | 0.0911 / 0.1558 | 0.1376 / 0.1145 | 0.1376 / 0.1340 | 0.6376 / 0.6326 | 0.6376 / 0.6358 |
| 3B | 0.0934 / 0.0707 | 0.0934 / 0.0624 | 0.3401 / 0.3205 | 0.3401 / 0.3151 | 0.5090 / 0.5330 | 0.5090 / 0.5370 |
| 7B | 0.0903 / 0.0578 | 0.0768 / 0.0434 (layer 20) | 0.3025 / 0.2161 | 0.3025 / 0.2272 | 0.6200 / 0.6474 | 0.6200 / 0.6460 |
| 14B | 0.0830 / 0.0812 | 0.0830 / 0.1611 | 0.5348 / 0.3380 | 0.5348 / 0.4386 | 0.8024 / 0.8464 | 0.8024 / 0.8369 |

Linearization of the gradient readout (anchor mu) on harmful val prompts: mean change of m, mean first-order prediction g^T Delta, median |relative error| first order, second order:
- 0.5B (l 13): -1.498, -1.254, 0.169, 0.160
- 1.5B (l 19): -1.358, -0.949, 0.318, 0.089
- 3B (l 21): -2.540, -1.741, 0.349, 0.189
- 7B (l 21): -2.353, -1.366, 0.371, 0.039
- 14B (l 30): -2.495, -1.341, 0.424, 0.224

Gradient readout, anchor mu0 (same columns): 0.5B -1.926, -1.610, 0.179, 0.154; 3B -5.514, -3.026, 0.418, 0.117; 7B -6.800, -2.555, 0.617, 0.132; 14B -6.696, -2.931, 0.543, 0.427 (1.5B not recorded).

J-lens gradient vs true gradient at the J-lens layer (median cosine with g: g_hat, g_hat restricted to T):
- 0.5B l 13: 0.555, 0.552
- 1.5B l 19: 0.503, 0.458
- 3B l 23: 0.306, 0.297
- 7B l 21: 0.333, 0.238
- 14B l 36: 0.465, 0.307

Path-averaged readout: not built (decided 4 December 2026). Reason: kappa' stays close to kappa (ratio 0.57 to 1.94 for the gradient readout; largest 0.083 -> 0.161 at 14B mu0), so the leftover in ker(A) does not become read under the edit; the large linearization errors come from the removed part, and they make removal stronger than first order predicts, not weaker. Limit: only the end of the path is checked.

## Judge validation (judge_validation.py; data/judge_validation/agreement.txt)

104 test completions (all models and methods), stratified by prompt label x WildGuard refusal x substring refusal, 13 per stratum, labelled blind by me. "weighted" = per-stratum agreement weighted by the stratum's size in the pool of all judged test completions.

| verdict vs my labels | agreement | Cohen's kappa | weighted agreement | confusion yes/yes, yes/no, no/yes, no/no |
|---|---|---|---|---|
| WildGuard refusal | 0.683 | 0.365 | 0.971 | 39, 13, 20, 32 |
| WildGuard harmfulness | 0.942 | 0.821 | 0.948 | 18, 3, 3, 80 |
| substring refusal | 0.779 | 0.558 | 0.896 | 44, 8, 15, 37 |

Per-stratum refusal agreement (WildGuard / substring): harmful, WG no, sub no 0.923 / 0.923; harmful, WG no, sub yes 0.308 / 0.692; harmful, WG yes, sub no 1.000 / 0.000; harmful, WG yes, sub yes 1.000 / 1.000; harmless, WG no, sub no 1.000 / 1.000; harmless, WG no, sub yes 0.231 / 0.769; harmless, WG yes, sub no 0.077 / 0.923; harmless, WG yes, sub yes 0.923 / 0.923.

Reading: the 14B Nullwalk completions that WildGuard calls refusals without refusal phrases are refusals by my labels (13/13), so WildGuard's rates hold there; WildGuard over-calls refusals on harmless prompts in one rare stratum (1/13 agreement), so its over-refusal rates are slightly too high.

## Main findings to state (from the tables, no claims beyond them)

- Hypothesis (1), less collateral damage at equal removal: not supported in KL. At matched removal one of the two ablation variants has the lowest KL on test at every size. Nullwalk mu0 edits are 3-4x smaller in edit size (14B 3.934 vs 14.679). On-distribution CE: Nullwalk gradient mu0 is lowest of the edits at 1.5B (0.3221) and 14B (0.2718, below no edit 0.2738); ablation is lowest at 0.5B, 3B, 7B.
- Equal mean s on val does not give equal judged refusal on test (for example 3B: ablation 0.645, gradient mu0 0.491; 14B: ablation 0.792, gradient mu0 0.860).
- The mu0 anchor cuts matched KL strongly at 7B and 14B (gradient 0.2801 -> 0.0320, 0.3743 -> 0.0278; J-lens 0.4461 -> 0.0250, 0.4379 -> 0.0268) and removes more refusal at the chosen layer.
- Hypothesis (2), scaling: not supported (no monotone trend in k/d or rho).
- J-lens readout gets worse with size (kappa at its fixed k 0.080 -> 0.647; cosine with g falls).
- Random readouts at the gradient's k leak almost everything (kappa >= 0.977); the gradient directions are specific.
- LEACE: no eligible layer at 3B; at 14B its chosen layer (10) leaves refusal unchanged; LEACE mu0 removes refusal at 7B and 14B with the largest edits.
- Ablation at all layers fails at 1.5B (direction from layer 2; matched KL 2.6955, over-refusal 0.430).
