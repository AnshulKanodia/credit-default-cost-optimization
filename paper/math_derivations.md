# Formal Mathematical Derivations (Draft Content for Paper Section IV)

## 1. Proposition 1 — Strict Convexity of Cost-Weighted Binary Cross-Entropy

Let $\{(x_i, y_i)\}_{i=1}^{n}$ denote client feature vectors $x_i \in \mathbb{R}^d$ and binary default labels $y_i \in \{0, 1\}$, with strictly positive sample weights $w_i > 0$ (e.g., $w_i = c_1$ for defaults, $w_i = c_0$ for non-defaults, or exposure-dependent weights $w_i = C_{FN,i}$ / $C_{FP,i}$). Let $p_i(\theta) = \sigma(x_i^\top \theta) = \frac{1}{1 + e^{-x_i^\top \theta}}$ and $\lambda > 0$ be the $L_2$ regularization parameter. The weighted regularized empirical risk is:

$$
\mathcal{L}(\theta) = -\sum_{i=1}^{n} w_i \Big[ y_i \ln p_i(\theta) + (1 - y_i) \ln\big(1 - p_i(\theta)\big) \Big] + \frac{\lambda}{2}\|\theta\|_2^2.
$$

**Proof.** Differentiating with respect to $\theta$ using $\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)$ gives the gradient:

$$
\nabla_\theta \mathcal{L}(\theta) = X^\top \mathrm{diag}(w)\,(p(\theta) - y) + \lambda \theta.
$$

Differentiating once more yields the Hessian:

$$
\nabla_\theta^2 \mathcal{L}(\theta) = X^\top W(\theta) X + \lambda I_d,
\qquad
W(\theta) = \mathrm{diag}\!\big(w_i\, p_i(\theta)\,(1 - p_i(\theta))\big).
$$

Since $w_i > 0$ and $p_i(\theta)(1 - p_i(\theta)) \in (0, \tfrac{1}{4}]$, every diagonal entry of $W(\theta)$ is strictly positive. Therefore, for any nonzero vector $v \in \mathbb{R}^d$:

$$
v^\top \nabla_\theta^2 \mathcal{L}(\theta)\, v = (Xv)^\top W(\theta) (Xv) + \lambda \|v\|_2^2 \ge \lambda \|v\|_2^2 > 0.
$$

Hence $\nabla_\theta^2 \mathcal{L}(\theta) \succ 0$ everywhere on $\mathbb{R}^d$, proving **strict convexity** and guaranteeing a **unique global minimizer** $\theta^*$ reachable by L-BFGS / Newton-Raphson. *(Remark: As shown in Phase 3 ablations, unscaled monetary features cause extreme condition numbers $\kappa(X^\top W X)$, explaining L-BFGS non-convergence prior to `log1p + RobustScaler` conditioning.)* $\square$

---

## 2. Proposition 2 — Bayes-Optimal Fixed & Instance-Dependent Decision Thresholds

Suppose client $i$ incurs asymmetric costs: $C_{FN,i} > 0$ for an undetected default ($y_i = 1, \hat{y}_i = 0$), $C_{FP,i} > 0$ for an unnecessary review/friction alert ($y_i = 0, \hat{y}_i = 1$), and zero for correct decisions ($C_{TP,i} = C_{TN,i} = 0$). Given calibrated posterior default probability $p_i = \mathbb{P}(Y_i = 1 \mid X_i = x_i)$, the conditional expected risks of the two actions are:

- Predict non-default ($\hat{y}_i = 0$): $\quad R(0 \mid x_i) = p_i\, C_{FN,i}$
- Predict default ($\hat{y}_i = 1$): $\quad R(1 \mid x_i) = (1 - p_i)\, C_{FP,i}$

Predicting default is Bayes-optimal iff $R(1 \mid x_i) \le R(0 \mid x_i)$:

$$
(1 - p_i)\, C_{FP,i} \le p_i\, C_{FN,i}
\iff
p_i \ge \tau_i^* := \frac{C_{FP,i}}{C_{FP,i} + C_{FN,i}}.
$$

- **Fixed-cost special case:** When $C_{FN,i} = C_{FN}$ and $C_{FP,i} = C_{FP}$ are constant across accounts (e.g., $C_{FN} = 5, C_{FP} = 1$), $\tau^* = \frac{1}{1 + 5} = 0.1667$ (far below the naive `0.50` cutoff, which implicitly assumes symmetric $C_{FN} = C_{FP}$!).
- **Example-dependent case (Bahnsen et al., 2015):** Setting $C_{FN,i} = \mathrm{LGD} \cdot E_i$ (Loss Given Default times exposure $E_i$) and operational review cost $C_{FP,i}$ yields a **risk-sensitive dynamic threshold** $\tau_i^*$ that lowers alert thresholds for high-exposure accounts and raises them for low-exposure accounts. $\square$

---

## 3. Proposition 3 — Prior-Shift Distortion & Analytic Recalibration (SMOTE / Class Weighting)

Let the true population default prior be $\pi = \mathbb{P}(Y = 1)$. Suppose a classifier is trained under a modified effective prior $\pi_s = \frac{w_1 \pi}{w_1 \pi + w_0 (1 - \pi)}$ (via class weighting $w_1/w_0$, random undersampling such as Balanced Random Forest, or synthetic oversampling such as SMOTE), while class-conditional densities remain unchanged: $p_s(x \mid y) = p(x \mid y)$.

By Bayes' theorem, the posterior odds under the training distribution satisfy:

$$
\frac{p_s(x)}{1 - p_s(x)}
= \frac{p(x \mid Y=1)}{p(x \mid Y=0)} \cdot \frac{\pi_s}{1 - \pi_s}
= \frac{p(x)}{1 - p(x)} \cdot \frac{\pi_s (1 - \pi)}{(1 - \pi_s)\pi}.
$$

Solving for the **true calibrated posterior probability** $p_{\mathrm{cal}}(x)$ yields the exact closed-form logit shift:

$$
\mathrm{logit}\big(p_{\mathrm{cal}}(x)\big)
= \mathrm{logit}\big(p_s(x)\big) + \ln\!\left(\frac{\pi (1 - \pi_s)}{(1 - \pi)\pi_s}\right),
$$

equivalently:

$$
p_{\mathrm{cal}}(x)
= \frac{p_s(x)\,\frac{\pi}{\pi_s}}{p_s(x)\,\frac{\pi}{\pi_s} + (1 - p_s(x))\,\frac{1 - \pi}{1 - \pi_s}}.
$$

**Consequence (Double-Counting Trap):** Applying a cost-sensitive class weight $w_1 = C_{FN}/C_{FP}$ **and** simultaneously applying the Bayes threshold $\tau^* = C_{FP}/(C_{FP}+C_{FN})$ *double-counts* the cost asymmetry, severely over-flagging non-defaults and inflating false-positive review costs. Proper evaluation requires either:
1. Weighting the loss at ratio $C_{FN}/C_{FP}$ and thresholding at $\tau = 0.50$, **or**
2. Applying Proposition 3 prior-shift recalibration (or post-hoc Platt/Isotonic calibration) and then thresholding at $\tau^*$ (or $\tau_i^*$). $\square$

---

## 4. Remark — Binary Focal Loss Objective (LightGBM Custom Loss)

For focusing parameter $\gamma \ge 0$ and positive balance weight $\alpha \in (0, 1)$, let $p = \sigma(z)$ and define $\alpha_t = \alpha$ if $y=1$ else $1-\alpha$, and $p_t = p$ if $y=1$ else $1-p$:

$$
\mathcal{L}_{\mathrm{focal}}(z, y) = -\alpha_t (1 - p_t)^\gamma \ln(p_t).
$$

Exact first derivative (gradient) wrt raw margin $z$:

- For $y = 1$: $\quad g = \alpha (1 - p)^\gamma \big[\gamma p \ln p + p - 1\big]$
- For $y = 0$: $\quad g = -(1 - \alpha) p^\gamma \big[\gamma (1 - p)\ln(1 - p) - p\big]$

Because Focal Loss intentionally down-weights well-classified easy negatives and alters gradient magnitudes relative to log-loss, its raw sigmoid outputs $\sigma(z)$ are **not** well-calibrated probabilities (`ECE` rises), making **post-hoc Platt calibration** essential before computing expected-cost thresholds $\tau^*$ / $\tau_i^*$.
