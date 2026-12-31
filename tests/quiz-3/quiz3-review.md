# Quiz 3 — Concise Review Guide

## 1. Optimization basics

The optimization problem is
$$
\inf_{x\in\Omega}f(x)
$$
A constrained problem restricts $x$ to a feasible set, an unconstrained problem uses $\Omega=\mathbb R^d$

**Gradient descent (GD)**
$$
x_{t+1}=x_t-\eta_t\nabla f(x_t)
$$
**Gradient flow (GF)**

Continuous-time model, obtained using time $\tau=t\eta$
$$
\dot x_\tau=-\nabla f(x_\tau),
\qquad
\frac{d}{dt}f(x_t)=-\|\nabla f(x_t)\|^2
$$
**$L$-smoothness** controls changes in the gradient
$$
\|\nabla f(y)-\nabla f(x)\|\le L\|y-x\|
$$
##### **One-step loss descent**

For $0<\eta\le1/L$,
$$
f(x_{t+1})\le f(x_t)-\frac\eta2\|\nabla f(x_t)\|^2
$$



## 2. Non-convex convergence

Let $f_*:=\inf_x f(x)$ and $\Delta_0=f(x_0)-f_*$. Integrating the GF dissipation identity yields

$$
\min_{0\le s\le t}\|\nabla f(x_s)\|\le\sqrt{\frac{\Delta_0}{t}}
$$
For $L$-smooth $f$ and GD with $0<\eta\le1/L$, summing one-step descent gives
$$
\min_{0\le s<T}\|\nabla f(x_s)\|^2\le\frac{2\Delta_0}{\eta T}
$$
Thus the best-iterate gradient-norm is $O(T^{-1/2})$.

A stationary point satisfies $\nabla f(x)=0$ and may be a minimum, maximum, or saddle point. For differentiable convex functions, stationary points are global minima.



## 3. Quadratic objectives

For $f(x)=\lambda x^2/2$, $\lambda>0$,
$$
x_t=(1-\eta\lambda)^t x_0,
\qquad f(x_t)=(1-\eta\lambda)^{2t}f(x_0)
$$
| Step size                  | Behavior                             |
| -------------------------- | ------------------------------------ |
| $0<\eta<1/\lambda$         | Converges without sign changes       |
| $\eta=1/\lambda$           | Reaches zero in one step             |
| $1/\lambda<\eta<2/\lambda$ | Oscillates with decreasing magnitude |
| $\eta=2/\lambda$           | Alternates between $x_0$ and $-x_0$  |
| $\eta>2/\lambda$           | Diverges                             |

Oscillating iterates can still have decreasing loss.

For a positive-definite quadratic,
$$
f(x)=\frac12x^\top Hx,\qquad
H=\sum_{j=1}^d\lambda_j u_ju_j^\top,
\quad \lambda_1\ge\cdots\ge\lambda_d>0
$$
$$
x_t=(I-\eta H)^t x_0,
\qquad
\tilde x_j(t)=(1-\eta\lambda_j)^t\tilde x_j(0)
$$
The eigendirections evolve independently. Steep directions restrict the step size, while flat directions slow progress.

Convergence for every initial point requires
$$
0<\eta<\frac2{\lambda_1}
$$
The **condition number** is $\kappa=\lambda_1/\lambda_d$. 

The iteration complexity is $O(\kappa\log(1/\varepsilon))$. A large $\kappa$ implies slow convergence due to ill-conditioning.



## 4. Momentum

**Heavy-ball momentum (HBM)**
$$
x_{t+1}=x_t-\eta\nabla f(x_t)+\beta(x_t-x_{t-1})
$$
With $v_t=(x_t-x_{t-1})/\eta$,
$$
v_{t+1}=\beta v_t-\nabla f(x_t)
$$
Momentum retains past motion (aligned contributions accumulate, while alternating contributions can canceled).

Physical interpretation
$$
\ddot X=-\gamma\dot X-\nabla f(X)
$$
This is motion under a potential force and friction.

Total energy decreases
$$
J=f(X)+\frac12\|\dot X\|^2,
\qquad \frac{dJ}{dt}=-\gamma\|\dot X\|^2
$$
A smaller friction coefficient $γ$ leads to more pronounced oscillations.

Momentum can help the algorithm escape saddle points, local minima, and flat plateaus.

**Quadratic acceleration**

The standard complexity is $O(\sqrt\kappa\log(1/\varepsilon))$, improving the condition-number dependence from $\kappa$ to $\sqrt\kappa$.

**Nesterov momentum**
$$
y_t=x_t+\beta_t(x_t-x_{t-1}),\qquad
x_{t+1}=y_t-\eta\nabla f(y_t)
$$
HBM evaluates the gradient at $x_t$, Nesterov evaluates it at the **extrapolated point** $y_t$



## 5. Stochastic gradient descent

#### **Motivation**

GD evaluates all sample gradients, each step costs \(O(n)\) operations, which can be expensive when \(n\) is large.

SGD uses a small random batch as an efficient approximation to GD.

#### **Stochastic gradient descent**

$$
x_{t+1} =x_t-\eta_t\frac1B\sum_{j=1}^{B}\nabla f(x_t;w_{j,t})
$$
$\{w_{1,t}, . . . , w_{B,t}\}$ are i.i.d. samples, $\frac1B\sum_{j=1}^{B}\nabla f(x_t;w_{j,t})$ is the **minibatch gradient**, $B$ is the hyperparameter **batch size**.

#### **Learning-rate decay**

SGD converges when an appropriately decaying learning rate is used. In particular, SGD converges under condition
$$
\sum_t\eta_t=\infty,
\qquad
\frac{\sum_{t=0}^{T}\eta_t^2}{\sum_{t=0}^{T}\eta_t}\to0
$$
For example, $\eta_t=c/(t+1)$ with $0<c\le1/L$ satisfies both.

The dynamics of SGD consist of two distinct phases: a gradient-dominated phase, in which the function value decreases at rate $O(1/(ηT ))$; a noise-dominated phase, where the function value fluctuates around $O(ησ^2)$. In particular, the learning rate $η$ determines the balance between these two phases.

**Constant learning rate vs. learning rate decay** 

If we already know the total number of iterations $T$, choose $η = 1/\sqrt{T}$ , and SGD achieves the optimal $O(1/\sqrt{T})$ convergence rate. However, this depends on knowing $T$ in advance. A more practical and widely used approach is to employ a decaying learning rate, for example $η_t =  1/\sqrt{t}$ . This guarantees $O(\log t/\sqrt{t})$ for every t. 

#### **Expected one-step loss descent**

Assume $L$-smoothness, a finite lower bound, and
$$
\mathbb E[\xi_t\mid x_t]=0,\qquad
\mathbb E[\|\xi_t\|^2\mid x_t]\le\sigma^2
$$
For $0<\eta_t\le1/L$,
$$
\mathbb E[f(x_{t+1})\mid x_t]
\le f(x_t)-\frac{\eta_t}{2}\|\nabla f(x_t)\|^2
+\frac{L\eta_t^2\sigma^2}{2}
$$
The negative term is gradient-driven progress, the positive term is the noise penalty.

#### **Gradient-norm convergence bound**

$$
\min_{0\le t<T}\mathbb E\|\nabla f(x_t)\|^2
\le\frac{2\Delta_0+L\sigma^2\sum_{t=0}^{T-1}\eta_t^2}
{\sum_{t=0}^{T-1}\eta_t},
\qquad \Delta_0=f(x_0)-f_*
$$
For constant $\eta$, the bound becomes
$$
\frac{2\Delta_0}{T\eta}+L\sigma^2\eta
$$
The first term decreases with time, the second is a noise floor in the bound. Initially the gradient dominates, later noise can limit progress. Reduce the learning rate or increase batch size to improve precision.

**Quadratic behavior**

Apply SGD to $f(x)=\lambda x^2/2$. Assume additive noise with conditional mean zero and constant conditional variance $\sigma^2$. 

For constant $\eta$, let $a=1-\eta\lambda$
$$
x_{t+1}=ax_t-\eta\xi_t,
\qquad \mathbb E[x_t]=a^tx_0
$$
$$
\mathbb E[x_t^2]=a^{2t}x_0^2+\eta^2\sigma^2\sum_{r=0}^{t-1}a^{2r}
$$
For $0<\eta<2/\lambda$,
$$
\lim_{t\to\infty}\mathbb E[f(x_t)]
=\frac{\eta\sigma^2}{2(2-\eta\lambda)}
$$
The mean approaches the optimum, but persistent noise leaves nonzero variance and expected loss.

Smaller learning rates or larger batches lower this floor.



## 6. MLPs and activation functions

The two-layer perceptron is
$$
f_m(x;\theta)=\sum_{j=1}^m a_j\sigma(b_j\cdot x+c_j)=A\sigma(Bx+c)
$$
For input dimension $d$, width $m$, and output dimension $k$
$$
x\in\mathbb R^d,\quad B\in\mathbb R^{m\times d},\quad
c\in\mathbb R^m,\quad A\in\mathbb R^{k\times m}
$$
Here $a_j\in\mathbb R^k$, $b_j\in\mathbb R^d$, and $c_j\in\mathbb R$. The activation acts componentwise. The model has $md+m+km$ parameters.

An MLP composes affine maps and nonlinear activations. Without nonlinear activations, the composition remains affine. 

Depth counts successive layers; width describes hidden-layer size as well as the number of perceptrons in one layer.

Fixing $(b_j,c_j)$ and training only $a_j$ gives a random-feature model. Training all parameters lets the network learn its features.

| Activation      | Formula                     | Key property                          |
| --------------- | --------------------------- | ------------------------------------- |
| Sigmoid         | $1/(1+e^{-z})$              | $(0,1)$                               |
| Tanh            | $(e^z-e^{-z})/(e^z+e^{-z})$ | $(-1, 1)$                             |
| ReLU            | $\max(0,z)$                 | Piecewise linear, nonsmooth at zero   |
| Leaky ReLU      | $\max(az,z)$                | Small fixed negative-side slope $a>0$ |
| Parametric ReLU | $\max(az,z)$                | Learnable $a$                         |
| Softplus        | $\log(1+e^z)$               | Smooth ReLU-like function             |

Saturated sigmoid/tanh units have small derivatives, weakening training gradients, bad for training. 

ReLU's lack of smoothness can be unsuitable when higher derivatives are required.



## 7. Universal approximation

For compact $\Omega\subset\mathbb R^d$ and sigmoidal $\sigma$, i.e.
$$
\sigma(t)\to1\text{ as }t\to+\infty,
\qquad \sigma(t)\to0\text{ as }t\to-\infty
$$
For every $f \in C(\Omega)$ and $\varepsilon>0$, there exist a two-layer neural network $f_m(x;\theta)=\sum_{j=1}^m a_j\sigma(b_j\cdot x+c_j)$ such that
$$
\sup_{x\in\Omega}|f(x)-f_m(x;\theta)|\le\varepsilon
$$
Meaning: Two-layer networks can approximate any continuous function uniformly on a compact domain. 

Limitations: It does not guarantee a small network, successful generalization, or explain superiority over polynomial approximation (in high dimensions).
