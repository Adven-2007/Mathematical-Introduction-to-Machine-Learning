# Quiz 4 — Concise Review Guide

## Architecture

### 1. Perceptrons and MLPs

A perceptron predicts $\mathbf 1_{\{w^\top x+b>0\}}$. Its decision boundary is a hyperplane. **XOR** labels $(1,0),(0,1)$ positive and $(0,0),(1,1)$ negative. Both pairs have midpoint $(1/2,1/2)$, so no line strictly separates them.

A two-layer MLP with input dimension $d$, hidden width $m$ and output dimension $k$ is
$$
f(x)=A\sigma(Bx+c),\qquad B\in\mathbb R^{m\times d},\quad c\in\mathbb R^m,\quad A\in\mathbb R^{k\times m}.
$$
It has $md+m+km$ parameters. Each hidden layer applies an affine map followed by an elementwise activation. Without nonlinearities, the composition remains affine.

| Activation           | Formula and key property                                     |
| -------------------- | ------------------------------------------------------------ |
| Sigmoid and tanh     | $s(z)=1/(1+e^{-z})$, $\tanh z=2s(2z)-1$. Both saturate at both ends. |
| ReLU                 | $\max(0,z)$. Slope 1 for positive inputs, 0 for negative inputs. |
| Leaky ReLU and PReLU | $\max(az,z)$. The small negative-side slope is fixed in Leaky ReLU and learned in PReLU. |
| Softplus             | $\log(1+e^z)$, a smooth ReLU approximation.                  |
| GELU and SiLU        | $z\Phi(z)$ and $z\,s(\beta z)$. The input gates itself. $\Phi$ is the standard normal CDF. |

**Softmax** converts logits into class probabilities. Adding the same constant to every logit changes nothing, so subtracting the maximum improves numerical stability.
$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad \sum_i p_i=1,\qquad p_i/p_j=e^{z_i-z_j}.
$$

**Universal approximation.** For compact $\Omega\subset\mathbb R^d$, continuous sigmoidal $\sigma$ with limits 0 and 1 at $-\infty$ and $+\infty$, every $f\in C(\Omega)$ and $\varepsilon>0$ admit a finite width $m$ and parameters such that
$$
\sup_{x\in\Omega}\left|f(x)-\sum_{j=1}^m a_j\sigma(b_j^\top x+c_j)\right|\le\varepsilon.
$$
This is an existence guarantee. It gives no efficient width bound, training guarantee or generalization guarantee.



### 2. CNNs

A feature map has shape $W\times H\times C$. A standard convolution slides a local filter over space, reuses its weights at every location and sums across all input channels. For output channel $r$,
$$
y_r=b_r+\sum_{c=1}^{C_{\rm in}}x_c*w_{c,r}.
$$
At each location multiply matching entries of the patch and filter, then sum. Each output channel has its own filter and bias.

- **Parameters** for a dense convolution with biases total $(k_w k_h C_{\rm in}+1)C_{\rm out}$, independent of image size. A $3\times3$ layer from 3 to 6 channels has $162+6=168$ parameters.
- **Output size** along either axis is $\lfloor(n+2p-k)/s\rfloor+1$ for stride $s$, padding $p$ per side and no dilation. Valid convolution uses $p=0$. For odd $k$ and $s=1$, choose $p=(k-1)/2$ to preserve size.
- **Pooling** takes a local maximum or average per channel. A $2\times2$ window with stride 2 halves even spatial dimensions and preserves channel count. Stride-one convolution is translation equivariant away from boundaries. Pooling can reduce sensitivity to small shifts.



### 3. Skip connections and ResNets

A plain block outputs $h(x^\ell;\theta^\ell)$. A residual block adds an identity path:
$$
x^{\ell+1}=x^\ell+h(x^\ell;\theta^\ell),\qquad
\nabla_{x^\ell}E=(I+J_h)^\top\nabla_{x^{\ell+1}}E.
$$
Here $J_h$ is the Jacobian with respect to the input. Setting $h=0$ preserves the input. The identity term also carries gradients directly when $J_h$ is small. This helps optimization without guaranteeing stable gradients. If shapes differ, first match them on the skip path.



### 4. SSMs, RNNs and LSTMs

A state-space model summarizes history in $S_t=G_\theta(x_t,S_{t-1})$ and reads out $y_t=O_\theta(S_t)$. The same parameters serve every time step. A vanilla RNN uses
$$
h_t=\tanh(W_{hh}h_{t-1}+W_{hx}x_t+b_h),\qquad y_t=W_{yh}h_t+b_y.
$$
**Long-range dependence** is hard because each update can overwrite a fixed-size summary. Gradients also pass through a product of $k$ state Jacobians over $k$ steps. Repeated contraction or expansion can make them vanish or explode.

**LSTM** uses $S_t=(c_t,h_t)$. For $q\in\{f,i,o\}$, compute $q_t=s(W_qx_t+U_qh_{t-1}+b_q)$ elementwise. In the lecture's convention,
$$
c_t=f_t\odot c_{t-1}+i_t\odot\tanh(W_cx_t+U_ch_{t-1}+b_c),\qquad h_t=o_t\odot c_t.
$$
Forget, input and output gates control retention, writing and exposure. For $f_t\approx1$ and $i_t\approx0$, memory passes through nearly unchanged. The gates need not sum to one. Standard implementations often use $h_t=o_t\odot\tanh(c_t)$.



## Training 

### 5. Backpropagation

A computational graph records dependencies. Evaluate nodes in forward order and cache intermediate values. In reverse order, apply the chain rule and **sum contributions from all outgoing paths** at each shared node.

For one sample, $z^\ell=A^\ell x^{\ell-1}+b^\ell$, $x^\ell=\sigma(z^\ell)$ and $E=\ell(x^L,y)$. To keep the lecture's two gradient conventions distinct, use column vectors
$$
\delta^\ell=\nabla_{x^\ell}E,\qquad g^\ell=\nabla_{z^\ell}E=\delta^\ell\odot\sigma'(z^\ell).
$$
Start with $\delta^L=\nabla_{x^L}\ell(x^L,y)$. For $\ell=L,\ldots,1$ compute
$$
\nabla_{A^\ell}E=g^\ell(x^{\ell-1})^\top,\qquad
\nabla_{b^\ell}E=g^\ell,\qquad
\delta^{\ell-1}=(A^\ell)^\top g^\ell.
$$
For a linear output use derivative 1. Average sample gradients for a mean batch loss. Update parameters after backpropagation.

**Cost** for $L$ dense layers of width $m$ and batch size $B$ is $O(Bm^2L)$ for each pass. Each sample requires an $m\times m$ matrix operation per layer. Memory is $O(BmL+m^2L)$ for cached activations and parameters respectively. Samples and units allow parallel work, while successive layers depend on earlier results.



### 6. Vanishing and exploding gradients

Backpropagation multiplies layer Jacobians. Repeatedly multiplying by factors below or above one can shrink or amplify a signal exponentially. Sigmoid and tanh have near-zero slopes for large absolute inputs. ReLU avoids positive-side saturation but has zero slope on the negative side.

**Initialization** aims to keep signal scales stable. For independent zero-mean weights with fan-in $n_{\rm in}$ and fan-out $n_{\rm out}$:

| Scheme          | Weight variance              | Motivation                                                   |
| --------------- | ---------------------------- | ------------------------------------------------------------ |
| Xavier / Glorot | $2/(n_{\rm in}+n_{\rm out})$ | Balance forward and backward scales for nearly linear activations. |
| Kaiming–He      | $2/n_{\rm in}$               | ReLU removes half the second moment for symmetric preactivations. |

These are variances. Take square roots for standard deviations. Lecture 8 also gives LeCun variance $1/n_{\rm in}$, equal to Xavier for equal widths.

**Normalization** uses $\gamma(z-\mu)/\sqrt{v+\varepsilon}+\beta$ with learned scale and shift. For a $B\times H$ matrix, the distinction is which entries determine the mean and variance.

| Method    | Training                           | Inference                  |
| --------- | ---------------------------------- | -------------------------- |
| BatchNorm | Each feature across the batch      | Usually running statistics |
| LayerNorm | Across features within each sample | Same per-sample rule       |

**Gradient clipping** replaces $g$ by $g\min(1,\tau/\|g\|_2)$ for nonzero $g$. It caps large norms while preserving direction. It cannot restore vanished gradients.



### 7. Adaptive optimizers

Different coordinates may have very different gradient scales. Let $g_t$ be the current gradient and set $x_{t+1}=x_t-\eta d_t$. All powers, divisions and signs below act coordinate-wise. Initialize accumulators at zero.

| Method  | Update direction and memory                                  |
| ------- | ------------------------------------------------------------ |
| Adagrad | $v_t=v_{t-1}+g_t^2$, $d_t=g_t/(\sqrt{v_t}+\varepsilon)$. Frequent large gradients permanently reduce the effective step size. |
| Signum  | $m_t=\beta m_{t-1}+(1-\beta)g_t$, $d_t=\operatorname{sign}(m_t)$. Smooth first, then take the sign. |
| RMSProp | $v_t=\beta v_{t-1}+(1-\beta)g_t^2$, $d_t=g_t/(\sqrt{v_t}+\varepsilon)$. Old squared gradients fade. |
| Adam    | Combine momentum and RMS scaling with bias correction, as below. |

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$
$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
d_t=\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.
$$
Zero initialization biases early averages toward zero. At $t=1$, correction gives $\hat m_1=g_1$ and $\hat v_1=g_1^2$.



### 8. Generalization and regularization

**Generalization** concerns performance on unseen data. Several solutions may fit the training set equally well.

- **Coupled L2** adds $\lambda\|\theta\|^2/2$ to the loss, so the optimizer processes $g+\lambda\theta$. **Decoupled decay** applies $\theta^+=(1-\eta\lambda)\theta-\eta d(g)$ separately. They coincide for plain SGD with matching coefficients. Adam rescales the penalty inside its moments in the coupled case, so AdamW generally differs.
- **Dropout** randomly masks units during training. With keep probability $p$, inverted dropout uses $r\odot x/p$ for independent Bernoulli$(p)$ masks and leaves $x$ unchanged at test time. Equivalently, the lecture's unscaled training convention scales activations by $p$ at test time. Averaging nonlinear network predictions is only approximated by this substitution.
- **Early stopping** selects a checkpoint using validation performance before continued fitting harms generalization. Keep the test set separate.
- **Data augmentation** trains on transformations that preserve the target, encouraging robustness to those variations.
- **Implicit regularization** arises when initialization, GD or SGD noise favors some fitted solutions even without an explicit penalty.
- **Flat-minima hypothesis** suggests that solutions whose loss changes little under small parameter perturbations may generalize better. This is a hypothesis, and flatness depends on parameterization.



## Generative models

### 9. Distribution learning

Given independent samples $x_1,\ldots,x_n\sim ρ*$, learn a good approximation of distribution $ρ*$

- **Density estimation** estimate the **likelihood** function of $ρ*$
- **Generative modeling** seeks a model capable of **sampling** new $X\sim \rho$

Evaluating a likelihood and drawing a sample are different computational tasks. A normalizing flow supports both.



### 10. Representation and learning

- **Energy-based models** 

  Gibbs distribution $p_\theta(x)=e^{-V_\theta(x)}/Z_\theta$    

  Learning a distribution is reduced to learning the energy function $V_θ$

  The normalizing constant $Z_\theta=\int e^{-V_\theta(u)}du$ is called the partition function, which is hard to compute

  Sample from $p_θ$ using MCMC is extremely slow in high dimensions

- **Transform-based models**

  Pushforward distribution

  Let $Z\sim Q$ be a simple distribution and apply $X=G_\theta(Z)$, so $P_\theta=\operatorname{Law}(X)$

  $G : R^D → R^d$ is a transform, also called generator, learning $P$ is reduced to learn a generator $G$

  - We can use neural networks to parameterize $G$

  When $D ≪ d$, generator can produce a singular distribution with no density function

  In particular, $P$ concentrates on a $D$-dimensional sub-manifold, Supp(P) = Range(G)

  It is fast to draw samples from $P$

**Normalizing flows** use invertible differentiable transforms of equal dimension with tractable Jacobian determinants. For $z=G_\theta^{-1}(x)$ and base density $q$,
$$
p_\theta(x)=q(z)|\det J_{G_\theta^{-1}}(x)|
=\frac{q(z)}{|\det J_{G_\theta}(z)|}.
$$
Expansion lowers density because probability mass is conserved. For a composition, log absolute determinants add.

**Training** specifies how to compare the model with data.

- **Strong form (MLE).** Evaluate the model density at observations and minimize $-\frac1n\sum_i\log p_\theta(x_i)$. At population level, minimizing expected negative log-likelihood minimizes $\mathrm{KL}(P_*\Vert P_\theta)$ when the densities and entropy are well defined.
- **Weak form (test functions).** Compare expectations using
$$
\min_\theta\sup_{f\in\mathcal F}
\left[\frac1n\sum_{i=1}^n f(x_i)-\mathbb E_{X\sim P_\theta}f(X)\right].
$$
The inner problem finds a test exposing a discrepancy. Training reduces that discrepancy. Both expectations can be estimated from samples. The class matters. Linear tests alone may miss differences in variance, while all 1-Lipschitz tests give the Wasserstein-1 distance for distributions with finite first moments.