# Quiz 2 Review Topics

## 1. Kernels and Random Features

### Feature maps and positive semidefinite Gram matrices

A natural extension to represent nonlinear functions is to consider 
$$
f(x;\beta)=\sum_{j=1}^{m}\beta_j\phi_j(x)
$$
where $\{\phi_j\}$ are nonlinear basis functions, often called **features**.

Kernel methods provide a framework to more general, possibly infinite dimensional feature spaces.

The feature vectors themselves are never needed explicitly, only their pairwise inner products are required, this is called the **kernel trick**.

A **feature map** is a mapping $\phi : \mathcal X \to \mathcal H$ , from input space to **feature space** (Hilbert space, may be infinite-dimensional).

Algorithms that originally act on raw inputs $x ∈ \mathcal X$ can equivalently operate on their images $\phi(x) ∈ \mathcal H$, transforming nonlinear relations into linear ones.

A **feature map** is given by 
$$
\phi(\mathbf{x})
=
\bigl(\phi_1(\mathbf{x}),\phi_2(\mathbf{x}),\ldots,\phi_m(\mathbf{x})\bigr)^\top
\in\mathbb{R}^m
$$
A function $k : \mathcal X  \times \mathcal X \to \mathbb{R}$ is called a **kernel** if there exists a feature map $\phi : \mathcal X → \mathcal H$ such that 
$$
k(\mathbf{x},\mathbf{x}')
=
\langle\phi(\mathbf{x}),\phi(\mathbf{x}')\rangle,
\qquad
\forall\,\mathbf{x},\mathbf{x}'\in\mathcal{X}
$$

- Measuring the similarity between two inputs by using the inner product of their feature representations.

Denote the matrix $K ∈ \mathbb{R}^{n×n}$ with $K_{ij}=k(x_i,x_j)$ as **Gram matrix**, K is always positive semidefinite (PSD).

PSD is not only necessary for $K$ to be a kernel but also sufficient.

### Representer theorem

For a loss depending only on training predictions and a regularizer nondecreasing in the parameter norm, there exists an optimal solution of the form

$$
\widehat\beta=\sum_{i=1}^n\alpha_i\phi(x_i),
\qquad
\widehat f(x)=\sum_{i=1}^n\alpha_i k(x_i,x).
$$

The idea is to decompose $\beta=\beta_\parallel+\beta_\perp$ relative to the span of the training features. The orthogonal component does not affect any training prediction, while removing it cannot increase the norm penalty. Thus an infinite-dimensional optimization can be reduced to finitely many coefficients.

**Precision:** A merely nondecreasing penalty guarantees that a minimizer in the span exists. With a strictly increasing norm penalty, every minimizer has zero orthogonal component.

### Kernel ridge regression

Starting from the lecture's normalization,

$$
\min_\beta\frac1{2n}\sum_i
\bigl(\langle\beta,\phi(x_i)\rangle-y_i\bigr)^2
+\frac\lambda2\|\beta\|_{\mathcal H}^2,
$$

the representer form gives

$$
\min_\alpha\frac1{2n}\|K\alpha-y\|_2^2
+\frac\lambda2\alpha^\top K\alpha.
$$

A canonical solution and its prediction are

$$
\boxed{\widehat\alpha=(K+n\lambda I)^{-1}y},
\qquad
\widehat f(x)=k_x^\top\widehat\alpha,
$$

where $k_x=(k(x_1,x),\ldots,k(x_n,x))^\top$. For $\lambda>0$, $K+n\lambda I$ is positive definite even if $K$ is singular. When $K$ is singular, different coefficient vectors can represent the same function.

**Remember:** The regularizer is $\alpha^\top K\alpha$, not generally $\|\alpha\|^2$. The inverse contains $n\lambda$ because the loss is normalized by $1/(2n)$.

### Random features

If a kernel has the representation

$$
k(x,x')=\mathbb E_{\omega\sim\pi}
[\varphi(x;\omega)\varphi(x';\omega)],
$$

independent draws $\omega_1,\ldots,\omega_m$ give the approximation

$$
\widehat k_m(x,x')=\frac1m\sum_{j=1}^m
\varphi(x;\omega_j)\varphi(x';\omega_j).
$$

This is the inner product of finite-dimensional features

$$
\psi_m(x)=\frac1{\sqrt m}
\bigl(\varphi(x;\omega_1),\ldots,\varphi(x;\omega_m)\bigr)^\top.
$$

For a fixed input pair and finite variance, Monte Carlo mean squared error is $O(m^{-1})$, and root mean squared error is $O(m^{-1/2})$.



## 2. Probabilistic Classification

### Softmax

Given class scores $z_1,\ldots,z_C$, softmax produces a probability distribution:

$$
q_j=\frac{e^{z_j/T}}{\sum_{r=1}^C e^{z_r/T}},\qquad T>0
$$

- The probabilities are positive and sum to one.

- Lower temperature makes the distribution sharper; higher temperature makes it more uniform. 
  - As $T\to0$, probability concentrates on the maximizing scores, a unique maximum gives a one-hot limit.

### MLE

For independent labeled observations, maximizing conditional likelihood is equivalent to minimizing negative log-likelihood,

$$
\max_\theta\prod_{i=1}^n q_{y_i}(x_i;\theta)
\iff
\min_\theta-\frac1n\sum_{i=1}^n\log q_{y_i}(x_i;\theta)
$$

### Cross-entropy and KL divergence

For a distribution $p, q$, the cross-entropy and KL divergence is defined as

$$
H(p,q)=-\sum_jp_j\log q_j
$$

$$
D_{\mathrm{KL}}(p\|q)
=\sum_jp_j\log\frac{p_j}{q_j}
=H(p,q)-H(p)
$$



## 3. SVM and Margin-Based Losses

### Geometric margins

Consider binary classification with labels $y_i\in\{-1,1\}$ and a linear decision function

$$
f_\theta(x)=w^\top x+b,\qquad \theta=(w,b).
$$

The decision boundary is the hyperplane

$$
H_\theta=\{x\in\mathbb R^d:w^\top x+b=0\}.
$$

The distance from a point $x$ to this hyperplane is

$$
d(x;H_\theta)
=
\inf_{x'\in H_\theta}\|x-x'\|_2
=
\frac{|w^\top x+b|}{\|w\|_2}.
$$

This distance is the **geometric margin**. 

A larger margin allows larger input perturbations without changing the classification.

### Hard-margin SVM

Assume the training data are linearly separable:

$$
y_i(w^\top x_i+b)>0,\qquad \forall i\in[n].
$$

Among separating hyperplanes, hard-margin SVM maximizes the smallest geometric margin:

$$
\max_\theta\min_{i\in[n]}d(x_i;H_\theta)
\quad
\text{s.t.}\quad
y_i(w^\top x_i+b)>0,\qquad \forall i\in[n].
\tag{7}
$$

The minimum margin measures the confidence of the most vulnerable training point. 

### Equivalent minimum-norm formulation

For correctly classified samples,

$$
d(x_i;H_\theta)
=
\frac{y_i(w^\top x_i+b)}{\|w\|_2}.
$$

Let $t=\min_i d(x_i;H_\theta)$. The max-margin problem becomes

$$
\max_{w,b,t>0}t
\quad
\text{s.t.}\quad
\frac{y_i(w^\top x_i+b)}{\|w\|_2}\ge t,
\qquad \forall i.
$$

Define the rescaled parameters

$$
\widetilde w=\frac{w}{t\|w\|_2},
\qquad
\widetilde b=\frac{b}{t\|w\|_2}.
$$

Then

$$
y_i(\widetilde w^\top x_i+\widetilde b)\ge1,
\qquad
\|\widetilde w\|_2=\frac1t.
$$

Therefore, maximizing the margin is equivalent to minimizing the squared norm:

$$
\boxed{
\min_{w\in\mathbb R^d,\;b\in\mathbb R}\|w\|_2^2
\quad
\text{s.t.}\quad
y_i(w^\top x_i+b)\ge1,\qquad \forall i\in[n].
}
\tag{8}
$$

This is a convex optimization problem.

### Support vectors

Let $(\widehat w,\widehat b)$ solve the hard-margin problem. The two margin boundaries are

$$
H_+=\{x:\widehat w^\top x+\widehat b=1\},
\qquad
H_-=\{x:\widehat w^\top x+\widehat b=-1\}
$$

Their distance from the decision boundary is

$$
d(H_\pm,H_{\widehat\theta})
=
\frac1{\|\widehat w\|_2}
$$

Training points on the margin boundaries satisfy

$$
y_i(\widehat w^\top x_i+\widehat b)=1
$$

and are called **support vectors**. 

The number of support vectors is a measure of effective model complexity.

**Fewer support vectors $\to$ low-complexity $\to$ better generalization**.

### Soft-margin SVM

When the data are not perfectly separable, introduce **slack variables** $\xi_i \geq 0$ to allow margin violations for the i-th sample

$$
\begin{aligned}
\min_{f\in\mathcal F,\;\xi\in\mathbb R^n}
&\quad
\lambda\Omega(f)+\frac1n\sum_{i=1}^n\xi_i\\
\text{s.t.}
&\quad y_if(x_i)\ge1-\xi_i , \quad i\in[n]

\end{aligned}
\tag{10}
$$

The **hinge loss** is
$$
\ell(z) = \max (0, 1-z)
$$

Substituting this into the objective gives

$$
\boxed{
\min_{f\in\mathcal F}
\frac1n\sum_{i=1}^n\ell(y_if(x_i))
+\lambda\Omega(f)
}
$$

If the margin is below one, hinge loss imposes a linear penalty. If the margin is at least one, the penalty is zero.

### Surrogate losses

The lecture introduces the following alternatives:

| Loss               | Formula          |
| ------------------ | ---------------- |
| Squared hinge loss | $\max(0,1-z)^2$  |
| Exponential loss   | $e^{-z}$         |
| Logistic loss      | $\log(1+e^{-z})$ |

Logistic loss corresponds to binary softmax classification and satisfies

$$
\ell_{\mathrm{logistic}}(z)\approx
\begin{cases}
e^{-z}, & z\gg1\\
-z, & z\ll-1
\end{cases}
$$



## 4. Density Estimation

- Histograms and kernel density estimation (KDE)
- Bandwidth and the bias–variance trade-off
- Optimal bandwidth, error rates, and dimensionality

### Histograms and KDE

For $B_j$ of side length $h$ in $d$ dimensions, containing $n_j$ of the $n$ samples, the **histogram density** is

$$
\widehat\rho_h(x)=\frac{n_j}{nh^d},\qquad x\in B_j
$$

The count fraction $n_j/n$ estimates probability mass. Dividing by volume turns it into density.

Assume a nonnegative, normalized, symmetric smoothing kernel: $K\ge0$ , $\int K=1$ , $K(u)=K(-u)$.

KDE replaces each sample with a localized bump:

$$
\boxed{\widehat\rho_h(x)=\frac1{nh^d}\sum_{i=1}^n
K\!\left(\frac{x-x_i}{h}\right)}.
$$

### Bandwidth

Small $h$ gives narrow peaks, low smoothing bias, and high variance.

Large $h$ reduces variance but introduces smoothing bias and may merge distinct modes.

### Optimal Bandwidth and Error Rates

Writing $\rho_h=\mathbb E[\widehat\rho_h]$, the standard **bias-variance** decomposition is

$$
\mathbb E[(\widehat\rho_h-\rho^*)^2]
=\operatorname{Var}(\widehat\rho_h)+(\rho_h-\rho^*)^2
$$

The squared bias is $O(h^4)$ , and the variance is of order $1/(nh^d)$ , so

$$
\operatorname{MSE}(h)\lesssim Ah^4+\frac{B}{nh^d}.
$$

Therefore, 

$$
\boxed{h_{\mathrm{opt}}= O(n^{-1/(d+4)})}
\\
\boxed{\operatorname{MSE}_{\mathrm{opt}}=O(n^{-4/(d+4)})}
$$



## 5. PCA and Autoencoders

### Centering and Covariance

Define

$$
\bar x=\frac1n\sum_i x_i,
\qquad
\widehat\Sigma=\frac1n\sum_i(x_i-\bar x)(x_i-\bar x)^\top
$$

Centering removes the mean contribution. Without it, the second-moment matrix equals $\widehat\Sigma+\bar x\bar x^\top$. Using $1/(n-1)$ instead of $1/n$ rescales eigenvalues but leaves eigenvector directions unchanged.

The projected variance along a unit vector $w$ is $w^\top\widehat\Sigma w$. Thus

$$
\boxed{w_1\in\arg\max_{\|w\|=1}w^\top\widehat\Sigma w}.
$$

The Lagrangian condition is $\widehat\Sigma w=\lambda w$. PC1 is a unit eigenvector corresponding to the largest eigenvalue. Unit normalization prevents arbitrary scaling. The sign is irrelevant; repeated largest eigenvalues allow multiple optimal directions.

### Reconstruction and explained variance

For $W^\top W=I_k$, the code and reconstruction are

$$
z_i=W^\top(x_i-\bar x),
\qquad
\widehat x_i=\bar x+WW^\top(x_i-\bar x).
$$

Orthogonal projection gives

$$
\boxed{
\frac1n\sum_i\|x_i-\widehat x_i\|^2
=\operatorname{tr}(\widehat\Sigma)
-\operatorname{tr}(W^\top\widehat\Sigma W).
}
$$

Since total variance is fixed, minimizing reconstruction error equals maximizing retained variance. If $\lambda_1\ge\cdots\ge\lambda_d$, keep the top $k$ eigenvectors:

$$
\text{retained variance}=\sum_{j=1}^k\lambda_j,
\qquad
\text{minimum average reconstruction error}=\sum_{j=k+1}^d\lambda_j.
$$

For example, $\widehat\Sigma=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ has eigenvalues $3,1$. PC1 is $(1,1)^\top/\sqrt2$, retaining $3/4$ of total variance, with one-dimensional average reconstruction error $1$.

### Autoencoders

An autoencoder combines an encoder $f:\mathbb R^d\to\mathbb R^k$ and a decoder $g:\mathbb R^k\to\mathbb R^d$:

$$
x\longmapsto f(x)\longmapsto g(f(x)),
\qquad
\min_{f,g}\sum_i\|x_i-g(f(x_i))\|^2
$$

$\{z_i = f (x_i)\}$ are called the **latent codes**, the corresponding $\mathbb{R}^k$ with $k ≪ d$ is called the **latent space**.

If we choose $f(x) = V^\top x$, $g(z) = Uz$, and $d(x, \tilde{x}) = \lVert x - \tilde{x} \rVert_2$, it recovers the standard PCA.

Autoencoder is more powerful than PCA since we can parameterize $f, g$ using general nonlinear functions, such as deep neural networks.



## 6. Random Projection

Let $W\in\mathbb R^{k\times d}$ have independent $N(0,1)$ entries. Define

$$
 f_W(x)=\frac1{\sqrt k}Wx
$$

The normalization preserves squared norms in expectation:

$$
\mathbb E\|f_W(x)\|^2
=\frac1k\sum_{r=1}^k\mathbb E[(w_r^\top x)^2]
=\|x\|^2.
$$

The Johnson–Lindenstrauss result strengthens expectation preservation to a high-probability statement. For a fixed collection of $n$ vectors, the lecture gives the sufficient norm-preservation bound

$$
k\ge\frac{6\log(2n/\delta)}{\varepsilon^2}.
$$

Applying it to the at most $n^2$ difference vectors $x_i-x_j$ gives a sufficient pairwise bound

$$
\boxed{k\ge\frac{6\log(2n^2/\delta)}{\varepsilon^2}}.
$$

With probability at least $1-\delta$, all pairwise squared distances satisfy

$$
(1-\varepsilon)\|x_i-x_j\|^2
\le\|f_W(x_i)-f_W(x_j)\|^2
\le(1+\varepsilon)\|x_i-x_j\|^2
$$





## 7. Clustering and Latent-Variable Models

### $k$-means

The k-means algorithm is based on minimizing the intra-cluster distances.

Assume that we intend to break the data into K clusters, the value of $K$ needs to be specified beforehand.

The objective function is defined to be
$$
I_1(C_1,C_2,\cdots,C_K)
=
\frac{1}{2}\sum_{k=1}^{K}\frac{1}{|C_k|}
\sum_{\mathbf{x}_i,\mathbf{x}_j\in C_k}
\|\mathbf{x}_i-\mathbf{x}_j\|^2
\tag{38}
$$

 Let

$$
\alpha_k
=
\frac{1}{|C_k|}
\sum_{\mathbf{x}_j\in C_k}\mathbf{x}_j
\tag{39}
$$

be the center of the cluster $C_k$. 

A second natural objective function is given by
$$
I_2(C_1,C_2,\cdots,C_K)
=
\sum_{k=1}^{K}\sum_{\mathbf{x}_i\in C_k}
\|\mathbf{x}_i-\alpha_k\|^2
\tag{40}
$$
The two are the same, $I_1 = I_2$

The k-means algorithm alternates between **assignment step** : assigning each point to the nearest center and **update step** : updating each center to its assigned points' mean.

$$
z_i\in\arg\min_k\|x_i-\mu_k\|^2,
\qquad
\mu_k=\frac1{|C_k|}\sum_{i\in C_k}x_i
$$

The k-means algorithm works well when underlying data has some linear structure.

### Mixture models

The **Gaussian mixture model (GMM)** assumes that the data are generated from the distribution 
$$
p(\mathbf{x})
=
\sum_{k=1}^{K}
\pi_k\,\mathcal{N}(\mathbf{x}\mid\mu_k,\Sigma_k)
$$

- $\sum_{k=1}^{K}\pi_k=1$ and $\pi_k\geq 0$.

- $\pi_k$ and $\mathcal{N}(\cdot\mid\mu_k,\Sigma_k)$ denote the weight and distribution for the $k$-th component in the mixture.
- Draw samples: 
  - Randomly sample a $z ∈ \{1, . . . , K\}$ with the probability distribution $p(z = k) = π_k$.
  - Generate a sample from the z-th component $\mathcal{N}(\cdot\mid\mu_k,\Sigma_k)$

### Posterior probabilities

In GMM, the **soft label** is the posterior probability of $z$ for a given $\mathbf{x}$

$$
\begin{aligned}
\gamma_{\mathbf{x}}(k)
&= p(z=k\mid\mathbf{x})
= \frac{p(\mathbf{x}\mid z=k)p(z=k)}{p(\mathbf{x})}\\
&= \frac{\pi_k\phi(\mathbf{x};\mu_k,\Sigma_k)}
{\displaystyle\sum_{z=1}^{K}\pi_z\phi(\mathbf{x};\mu_z,\Sigma_z)}
\end{aligned}
$$
Use MLE for GMM to estimate the mixture model from a finite sample
$$
L(\theta)
=
\log\prod_{i=1}^{n}p(x_i\mid\theta)
=
\sum_{i=1}^{n}\log\left(
\sum_{k=1}^{K}
\pi_k\frac{1}{\sqrt{2\pi\sigma_k}}
e^{-\frac{(x_i-\mu_k)^2}{2\sigma_k}}
\right)
$$
If we pretend that the $γ_{x_i}(k)$’s are known, the MLE estimator is given by
$$
\begin{aligned}
\hat{\mu}_k
&=
\frac{\sum_{i=1}^{n}\gamma_{x_i}(k)x_i}
{\sum_{i=1}^{n}\gamma_{x_i}(k)}
=
\frac{1}{N_k}\sum_{i=1}^{n}\gamma_{x_i}(k)x_i\\[6pt]
\hat{\sigma}_k
&=
\frac{1}{N_k}\sum_{i=1}^{n}
\gamma_{x_i}(k)(x_i-\hat{\mu}_k)^2
\end{aligned}
$$

- $N_k = \sum_{i=1}^{n}\gamma_{x_i}(k)$ is the effective number of points assigned to the k-th cluster.

To estimate the mixture proportion $\{π_k\}$, consider the augmented Lagrangian
$$
J=L(\theta)-\lambda\left(\sum_{k=1}^{K}\pi_k-1\right)
$$

By applying 
$$
\frac{\partial J}{\partial\pi_k}=0, \qquad \sum_{k=1}^{K}\pi_k = 1
$$
Hence, we have 
$$
\pi_k=\frac{N_k}{n}
$$
We can use the **Expectation-Maximization (EM) algorithm** to solve the soft labels.