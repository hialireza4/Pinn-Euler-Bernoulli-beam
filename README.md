# Physics-Informed Neural Network for the Euler–Bernoulli Beam

A Physics-Informed Neural Network (PINN) solver for the static deflection of a
**simply supported Euler–Bernoulli beam under uniform transverse load**,
implemented in PyTorch. This is **Step 2** of a progressive PINN framework for
structural mechanics, extending the axial bar solver (Step 1) to a
**fourth-order** boundary value problem — a key milestone toward the analysis
of laminated composite beams via Classical Lamination Theory (CLT).

---

## 1. Problem Statement

### 1.1 Governing Equation

The Euler–Bernoulli beam theory describes the bending of slender beams under
the kinematic assumption that plane cross-sections remain plane and
perpendicular to the deflected neutral axis (shear deformation neglected).
For a prismatic beam with constant bending stiffness $EI$ under a distributed
transverse load $q(x)$, static equilibrium yields:

$$
EI \, \frac{d^4 w(x)}{dx^4} = q(x), \qquad x \in (0, L)
$$

where:

| Symbol | Meaning | Unit |
|--------|---------|------|
| $w(x)$ | Transverse deflection | m |
| $E$    | Young's modulus | Pa |
| $I$    | Second moment of area | m⁴ |
| $L$    | Beam length | m |
| $q(x)$ | Distributed load (here $q(x) = q_0$, uniform) | N/m |

The internal force quantities follow from successive derivatives:

$$
M(x) = -EI \, w''(x) \quad \text{(bending moment)}, \qquad
V(x) = -EI \, w'''(x) \quad \text{(shear force)}
$$

### 1.2 Boundary Conditions — Simply Supported Beam

A simply supported beam imposes **two conditions at each end** (four in
total, consistent with a 4th-order ODE):

$$
\underbrace{w(0) = 0, \quad w(L) = 0}_{\text{Dirichlet: zero deflection}}
\qquad
\underbrace{w''(0) = 0, \quad w''(L) = 0}_{\text{Natural: zero bending moment}}
$$

### 1.3 Analytical Reference Solution

For uniform load $q_0$, the exact solution is:

$$
w(x) = \frac{q_0 L^4}{24\,EI}
\left( \frac{x}{L} - 2\frac{x^3}{L^3} + \frac{x^4}{L^4} \right),
\qquad
w_{\max} = w\!\left(\tfrac{L}{2}\right) = \frac{5 q_0 L^4}{384\,EI}
$$

$$
M(x) = \frac{q_0 x (L - x)}{2},
\qquad
M_{\max} = \frac{q_0 L^2}{8}
$$

These closed-form expressions are used exclusively for **validation** — the
PINN never sees them during training.

---

## 2. Non-Dimensionalization

Solving the equation in raw SI units is numerically hopeless: deflections are
of order $10^{-3}$ m while $EI$ may be of order $10^{6}$ N·m². We therefore
rescale the problem to $\mathcal{O}(1)$ quantities.

Define the dimensionless coordinate and deflection:

$$
\xi = \frac{x}{L} \in [0, 1],
\qquad
\bar{w}(\xi) = \frac{w(x)}{W_{\text{ref}}},
\qquad
W_{\text{ref}} = \frac{q_0 L^4}{EI}
$$

Substituting into the governing equation collapses **all physical parameters**
into a parameter-free form:

$$
\boxed{\ \frac{d^4 \bar{w}}{d\xi^4} = 1, \qquad \xi \in (0,1)\ }
$$

with boundary conditions:

$$
\bar{w}(0) = \bar{w}(1) = 0, \qquad \bar{w}''(0) = \bar{w}''(1) = 0
$$

**Consequences:**

1. **Train once, reuse forever.** The trained network is valid for *any*
   combination of $q_0$, $L$, $E$, $I$ — physical results are recovered by
   pure rescaling (Section 6).
2. The dimensionless solution is small but well-behaved:
   $\bar{w}_{\max} = 5/384 \approx 0.0130$.
3. The dimensionless bending moment is
   $\bar{M}(\xi) = -\bar{w}''(\xi)$, with physical scale
   $M_{\text{ref}} = q_0 L^2$.

---

## 3. PINN Methodology

### 3.1 Core Idea

A fully connected neural network $\mathcal{N}(\xi; \theta)$ serves as a
trial function for the solution. Its derivatives are computed **exactly**
(to machine precision) via automatic differentiation (AD), and the network
parameters $\theta$ are optimized so that the differential equation residual
and boundary conditions vanish on a set of collocation points. No labeled
data or mesh is required.

### 3.2 Hard Enforcement of Dirichlet BCs — The Ansatz

Instead of penalizing $\bar{w}(0)=\bar{w}(1)=0$ in the loss (soft
enforcement), we build them into the solution structure:

$$
\hat{w}(\xi) = \xi \, (1 - \xi) \, \mathcal{N}(\xi; \theta)
$$

The multiplier $\xi(1-\xi)$ vanishes identically at both ends, so the
Dirichlet conditions are satisfied **exactly, for any network weights**.
Benefits:

- Removes two competing loss terms → simpler loss landscape.
- No BC/PDE weighting trade-off for the deflection constraints.
- Faster, more stable convergence.

The **natural (moment) conditions** $\bar{w}''(0) = \bar{w}''(1) = 0$ involve
second derivatives and cannot be trivially hard-encoded with a low-order
polynomial multiplier without distorting the interior solution. They remain
in the loss as **soft constraints**.

### 3.3 Loss Function

$$
\mathcal{L}(\theta) =
\underbrace{\frac{1}{N} \sum_{i=1}^{N}
\left( \frac{d^4 \hat{w}}{d\xi^4}\bigg|_{\xi_i} - 1 \right)^{2}}_{\mathcal{L}_{\text{PDE}}}
\;+\;
\lambda_{\text{BC}}
\underbrace{\left[ \left(\hat{w}''(0)\right)^2 + \left(\hat{w}''(1)\right)^2 \right]}_{\mathcal{L}_{\text{BC, moment}}}
$$

where $\{\xi_i\}_{i=1}^N$ are collocation points in $(0,1)$ and
$\lambda_{\text{BC}}$ balances the two terms (default: $\lambda_{\text{BC}} = 1$;
the non-dimensionalization keeps both terms at comparable scales).

### 3.4 Fourth-Order Derivatives via Automatic Differentiation

This is the central technical challenge relative to Step 1 (which needed only
$u''$). The fourth derivative is obtained by **four nested AD calls**, each
with `create_graph=True` so the computational graph survives for the next
differentiation *and* for backpropagation through the loss:
```python
w   = ansatz(xi, net)                      # ŵ(ξ) = ξ(1−ξ)·N(ξ)
w1  = torch.autograd.grad(w,  xi, grad_outputs=torch.ones_like(w),
create_graph=True)[0]
w2  = torch.autograd.grad(w1, xi, grad_outputs=torch.ones_like(w1),
create_graph=True)[0]
w3  = torch.autograd.grad(w2, xi, grad_outputs=torch.ones_like(w2),
create_graph=True)[0]
w4  = torch.autograd.grad(w3, xi, grad_outputs=torch.ones_like(w3),
create_graph=True)[0]

**Practical implications:**

- **Precision.** Repeated differentiation amplifies round-off error. The
  entire model runs in `float64` (`torch.set_default_dtype(torch.float64)`).
- **Activation smoothness.** The activation must be at least $C^4$. We use
  $\tanh$; ReLU-family activations are unusable (their higher derivatives are
  zero or undefined).
- **Cost.** Each nested `grad` call roughly doubles graph size; memory and
  time per iteration are noticeably higher than in the 2nd-order bar problem.

### 3.5 Network Architecture

| Component | Choice |
|-----------|--------|
| Input | $\xi \in [0,1]$ (1 neuron) |
| Hidden layers | 4 layers × 32 neurons |
| Activation | $\tanh$ |
| Output | $\mathcal{N}(\xi)$ (1 neuron, then multiplied by $\xi(1-\xi)$) |
| Precision | `float64` |
| Initialization | Xavier/Glorot |

### 3.6 Two-Stage Training Strategy


1. **Adam (global exploration)** — e.g. 3,000–5,000 iterations at
   `lr = 1e-3`. Robust to poor initialization; navigates the non-convex loss
   landscape and finds the basin of the true solution.
2. **L-BFGS (local refinement)** — full-batch quasi-Newton polishing with
   `strong_wolfe` line search. Exploits the smoothness of the loss near the
   optimum and drives the residual toward machine precision
   ($\mathcal{L} \sim 10^{-12}$–$10^{-15}$ in `float64`).

The characteristic convergence signature is a plateau at the end of the Adam
phase followed by a **sharp, near-vertical drop** the moment L-BFGS takes
over — clearly visible in the training-history plot
(`loss_history.png`).

| Stage | Optimizer | Iterations | Learning rate | Purpose |
|-------|-----------|-----------|---------------|---------|
| 1 | Adam | 3,000–5,000 | 1e-3 | Global search |
| 2 | L-BFGS | ≤ 2,000 (early-stops) | 1.0 (line search) | High-precision convergence |

### 3.7 Collocation Points

- $N = 200$ points on $(0,1)$: uniform grid or Latin Hypercube sampling.
- Because the problem is 1-D and the source term is constant, a modest fixed
  set suffices; resampling per epoch is unnecessary here (it becomes relevant
  in Steps 3–4).

---

