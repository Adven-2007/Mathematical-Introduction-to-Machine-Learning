# Quiz 1 review topics

### Supervised learning and ERM

> The roles of data, models, loss functions, and optimization objectives
>
> Empirical risk minimization
>
> Parameters versus hyperparameters

In **supervised learning**, the goal is to approximate an unknown target function \(f^*\) using labeled training data \(S=\{(x_i,y_i)\}_{i=1}^n\).

A **model class** \(\mathcal F_m=\{f_\theta:\theta\in\mathbb R^m\}\) specifies the candidate functions, while a **loss function** \(\ell\) measures prediction errors.

**Empirical Risk Minimization (ERM)** learns the model by minimizing the average training loss, possibly with regularization:

\[ \boxed{ \hat\theta=\arg\min_\theta \left[ \frac1n\sum_{i=1}^n\ell(f_\theta(x_i),y_i) +\lambda r(\theta) \right]. } \]

**Parameters** \(\theta\) are learned through optimization, whereas **hyperparameters**, such as the regularization strength \(\lambda\), are typically chosen separately to control the learning procedure.

The ultimate goal is **good generalization to unseen data**, rather than merely minimizing the training error.



### Data splits and evaluation

> The roles of training, validation, and test sets
>
> Hyperparameter selection
>
> The consequences of reusing test data for model selection

In supervised learning, data are typically divided into **training, validation, and test sets**, each serving a distinct purpose.

- **Training set:** Used to learn model parameters by minimizing empirical risk.
- **Validation set:** Used to select hyperparameters and compare candidate models based on their performance on unseen data.
- **Test set:** Used only for the final evaluation of the selected model's generalization ability.

**Hyperparameter selection** aims to identify the configuration that performs best on the validation set.

**Reusing test data for model selection** introduces selection bias, since the selected model is no longer independent of the test set. Consequently, the test error may become an overly optimistic estimate of the true generalization error.

\[ \boxed{ \text{Training}\rightarrow\text{Model Selection (Validation)} \rightarrow\text{Final Evaluation (Test)} } \]

*Note: Lecture 1 explicitly discusses training and independent test sets, but does not separately develop the validation-set framework. The validation-related points above are supplementary.*



### Test error as a Monte Carlo estimate

> Why test error can reliably estimate population error 
>
> The role of independent sampling

For a fixed model \(f_\theta\), the **population error (generalization error)** is

\[ E_{\mathrm{ge}}(\theta) =\mathbb E_{x\sim\rho} [\ell(f_\theta(x),f^*(x))]. \]

The **test error** is a Monte Carlo estimate of this expectation:

\[ E_{\mathrm{te}}(\theta) =\frac1{n_{\mathrm{te}}} \sum_{j=1}^{n_{\mathrm{te}}} \ell(f_\theta(\tilde x_j),f^*(\tilde x_j)). \]

If the test samples are **i.i.d.** and independent of the model, then the test error is an unbiased estimator of the population error, with

\[ \boxed{ \mathbb E\left[ (E_{\mathrm{te}}-E_{\mathrm{ge}})^2 \right] =\frac{\operatorname{Var}(Z)}{n_{\mathrm{te}}} =O(n_{\mathrm{te}}^{-1}), } \]

where \(Z=\ell(f_\theta(X),f^*(X))\) has finite variance.

Thus, the estimation error decreases at a rate of \(O(n_{\mathrm{te}}^{-1/2})\) in root mean square.

**Independence is crucial:** test data must be independent of the learned model to ensure reliable evaluation. Training data do not satisfy this condition because they are used to determine the model parameters.



### Approximation, Estimation Errors and Generalization

> The error decomposition and the source of each term
>
> Their relationship to model complexity and sample size
>
> The U-shaped curve

Let \(f_{\theta^*}\) be the best approximation to the target function \(f^*\) within the hypothesis space \(\mathcal F_m\), and let \(f_{\hat\theta}\) be the learned model.

The **error decomposition** is

\[ \boxed{ \underbrace{f^*-f_{\hat\theta}}_{\text{Generalization}} = \underbrace{f^*-f_{\theta^*}}_{\text{Approximation}} + \underbrace{f_{\theta^*}-f_{\hat\theta}}_{\text{Estimation}} } \]

**Approximation error** arises from the limited expressive power of the hypothesis space. It generally decreases as model complexity increases and is independent of sample size.

**Estimation error** arises from the uncertainty of learning with finite samples, including the selection of poorly generalizing models and overfitting to noise. It generally decreases with sample size but may increase with model complexity.

The **approximation–estimation trade-off** explains the classical U-shaped generalization curve: increasing model complexity initially reduces generalization error by improving approximation, but excessive complexity may increase estimation error and lead to overfitting.

Thus, good generalization requires balancing model complexity against the available training data.

\[ \boxed{ \text{Underfitting} \;\longrightarrow\; \text{Optimal Complexity} \;\longrightarrow\; \text{Overfitting} } \]

*Note: The U-shaped curve is a classical picture, not a universal law; modern models may exhibit double descent.*



### Piecewise-Constant Models and the Curse of Dimensionality

> The approximation error calculation from the lectures
>
> The roles of smoothness, grid resolution, and dimension

Consider approximating a target function \(f^*:[0,1]^d\to\mathbb R\) by a **piecewise-constant model** on a uniform grid with \(K\) subdivisions along each coordinate.

The grid contains \(m=K^d\) cells, each with side length \(h=1/K\).

Assume \(f^*\) is **Lipschitz continuous**:

\[ |f^*(x)-f^*(y)|\le L\|x-y\|_2. \]

Within each cell, approximate \(f^*\) by its value at a representative point. The approximation error satisfies

\[ \boxed{ \|f^*-f_m\|_\infty \le L\sqrt d\,h =L\sqrt d\,m^{-1/d}. } \]

Thus, **greater smoothness** (smaller \(L\)) and **finer grid resolution** (smaller \(h\)) improve approximation accuracy.

However, achieving an error at most \(\varepsilon\) requires

\[ \boxed{ m\ge\left(\frac{L\sqrt d}{\varepsilon}\right)^d. } \]

This exponential dependence on dimension is the **curse of dimensionality**: the number of model parameters required for a fixed accuracy grows exponentially with \(d\).

**Key takeaway:** The approximation rate \(m^{-1/d}\) deteriorates rapidly as dimension increases, making uniform-grid methods inefficient in high-dimensional spaces.

*This is the standard Lipschitz-based calculation. I could not verify the exact assumptions and constants used in your lecture notes, so the derivation above should be treated as a supplementary formulation rather than a confirmed reproduction of the lecture.*



### Ordinary Least Squares (OLS)

> The objective, normal equations, closed-form solution, and conditions for uniqueness

**Ordinary Least Squares (OLS)** estimates the parameters of a linear model by minimizing the sum of squared residuals.

Given a design matrix \(X\in\mathbb R^{n\times d}\) and observations \(y\in\mathbb R^n\), the **optimization objective** is

\[ \boxed{\hat\theta=\arg\min_{\theta\in\mathbb R^d}\|X\theta-y\|_2^2.} \]

Setting the gradient to zero yields the **normal equations**:

\[ \boxed{X^\top X\hat\theta=X^\top y.} \]

If \(X\) has **full column rank**, then \(X^\top X\) is invertible, giving the unique **closed-form solution**:

\[ \boxed{\hat\theta=(X^\top X)^{-1}X^\top y.} \]

If \(X\) is rank-deficient, the minimizer is not unique. However, the **Moore–Penrose pseudoinverse** provides the minimum-norm solution:

\[ \hat\theta=X^+y. \]

**Key takeaway:** OLS always admits a minimizer, but its uniqueness is equivalent to \(X\) having full column rank:

\[ \boxed{\operatorname{rank}(X)=d\iff\text{Unique OLS solution}.} \]

*This is a standard OLS summary; I have not verified it against the specific lecture notes.*



### Ridge Regression

> The regularized objective and closed-form solution
>
> The role of λ
>
> How the amount of training data affects the need for regularization

**Ridge regression** extends ordinary least squares by adding an \(L^2\) regularization term to penalize large model parameters.

Given \(X\in\mathbb R^{n\times d}\), \(y\in\mathbb R^n\), and \(\lambda>0\), the **regularized objective** is

\[ \boxed{ \hat\theta_\lambda =\arg\min_{\theta\in\mathbb R^d} \left\{ \frac1n\|X\theta-y\|_2^2 +\lambda\|\theta\|_2^2 \right\}. } \]

Setting the gradient to zero yields the unique **closed-form solution**:

\[ \boxed{ \hat\theta_\lambda =(X^\top X+n\lambda I)^{-1}X^\top y. } \]

The **regularization parameter** \(\lambda\) controls the trade-off between fitting the training data and penalizing model complexity. A larger \(\lambda\) produces stronger parameter shrinkage, typically reducing variance but increasing bias.

**The amount of training data affects the need for regularization:** with limited data, stronger regularization may be necessary to prevent overfitting. As the sample size increases, estimation uncertainty generally decreases, so weaker regularization may suffice.

\[ \boxed{ \text{More Data} \;\Longrightarrow\; \text{Less Estimation Uncertainty} \;\Longrightarrow\; \text{Potentially Less Regularization} } \]

**Key takeaway:** Ridge regression improves stability and can enhance generalization by controlling parameter magnitude, particularly when data are scarce or features are highly correlated.

*Note: This uses the normalized objective \(\frac1n\|X\theta-y\|^2+\lambda\|\theta\|^2\). Without the factor \(1/n\), the closed-form solution instead contains \(\lambda I\).*



### Bias–Variance Analysis of Ridge Regression

> The bias–variance decomposition of parameter estimation error and the simple calculation covered in class
>
> The effects of regularization and noise
>
> The effects of large and small eigenvalues require only qualitative understanding

Assume the linear regression model

\[ y=X\theta^*+\varepsilon, \qquad \mathbb E[\varepsilon]=0,\quad \operatorname{Cov}(\varepsilon)=\sigma^2I. \]

For fixed \(X\), the **ridge estimator** is

\[ \hat\theta_\lambda =(X^\top X+n\lambda I)^{-1}X^\top y. \]

The **mean squared parameter estimation error** admits the bias–variance decomposition:

\[ \boxed{ \mathbb E\|\hat\theta_\lambda-\theta^*\|^2 = \underbrace{\|\mathbb E[\hat\theta_\lambda]-\theta^*\|^2}_{\text{Bias}^2} + \underbrace{\mathbb E\|\hat\theta_\lambda-\mathbb E[\hat\theta_\lambda]\|^2}_{\text{Variance}}. } \]

Substituting the linear model gives

\[ \hat\theta_\lambda-\theta^* = -\underbrace{n\lambda(X^\top X+n\lambda I)^{-1}\theta^*}_{\text{Bias term}} + \underbrace{(X^\top X+n\lambda I)^{-1}X^\top\varepsilon}_{\text{Random term}}. \]

Consequently,

\[ \boxed{ \begin{aligned} \text{Bias}^2 &=\left\|n\lambda(X^\top X+n\lambda I)^{-1}\theta^*\right\|^2,\\[2mm] \text{Variance} &=\sigma^2\operatorname{tr} \left[X^\top X(X^\top X+n\lambda I)^{-2}\right]. \end{aligned} } \]

**Effects of regularization and noise:** Increasing \(\lambda\) generally increases squared bias but decreases variance. Increasing the noise variance \(\sigma^2\) increases the estimator's variance without changing its bias.

**Role of eigenvalues:** Large eigenvalues of \(X^\top X\) correspond to well-determined directions, where estimation is relatively stable. Small eigenvalues correspond to poorly determined directions, where noise can cause large estimation errors; ridge regularization stabilizes these directions by shrinking their coefficients.

**Key takeaway:** Ridge regression improves estimation stability through a **bias–variance trade-off**:

\[ \boxed{ \text{Stronger Regularization} \;\Longrightarrow\; \text{Higher Bias, Lower Variance}. } \]

The optimal regularization strength balances these two contributions to minimize total estimation error.

*This is the standard fixed-design calculation. I have not verified whether it exactly matches the simplified calculation used in your class.*



### Sparse Modeling

> The motivation for sparsity
>
> Comparison of ℓ0, ℓ1, and squared ℓ2 penalties
>
> The geometric intuition behind sparsity induced by ℓ1 regularization

**Sparse modeling** seeks solutions in which only a small number of parameters are nonzero. Sparsity is motivated by the assumption that only a few features are truly relevant, improving interpretability, feature selection, and potentially generalization.

Consider the regularized objective

\[ \boxed{ \min_{\theta}\left\{ \frac1n\|X\theta-y\|_2^2+\lambda r(\theta) \right\}. } \]

Three common penalties are:

| Penalty            | Definition                            | Main property                                                |
| ------------------ | ------------------------------------- | ------------------------------------------------------------ |
| \(\ell_0\)         | \(\|\theta\|_0=\#\{j:\theta_j\ne0\}\) | Directly penalizes the number of nonzero coefficients, but leads to nonconvex optimization. |
| \(\ell_1\)         | (\|\theta\|_1=\sum_j                  | \theta_j                                                     |
| Squared \(\ell_2\) | \(\|\theta\|_2^2=\sum_j\theta_j^2\)   | Shrinks coefficients continuously but generally does not make them exactly zero (**Ridge**). |

**Geometric intuition:** The constrained form of \(\ell_1\) regularization has a diamond-shaped feasible region in two dimensions, with corners lying on the coordinate axes. Since the elliptical contours of the least-squares loss often first touch this region at a corner, the optimal solution frequently has zero coordinates.

In contrast, the smooth, spherical constraint associated with \(\ell_2\) regularization typically produces nonzero coefficients.

\[ \boxed{ \ell_1\text{ promotes sparsity, whereas }\ell_2^2\text{ promotes shrinkage.} } \]

**Key takeaway:** \(\ell_1\) regularization provides a computationally tractable convex alternative to \(\ell_0\) penalization while encouraging automatic feature selection.



### Soft-Thresholding

> The one-dimensional Lasso solution and its derivation
>
> Exact zeros under ℓ1 regularization versus shrinkage under squared ℓ2 regularization

Consider the **one-dimensional Lasso problem**:

\[ \boxed{ \hat\theta=\arg\min_{\theta\in\mathbb R} \left\{\frac12(\theta-a)^2+\lambda|\theta|\right\}, \qquad \lambda>0. } \]

**Derivation:** Since \(|\theta|\) is not differentiable at zero, we consider three cases.

- **If \(\theta>0\):** The first-order condition gives \(\theta-a+\lambda=0\), hence \(\theta=a-\lambda\), valid when \(a>\lambda\).
- **If \(\theta<0\):** Similarly, \(\theta-a-\lambda=0\), hence \(\theta=a+\lambda\), valid when \(a<-\lambda\).
- **If \(\theta=0\):** The subgradient optimality condition is \(0\in-a+\lambda[-1,1]\), equivalent to \(|a|\le\lambda\).

Therefore, the unique minimizer is the **soft-thresholding operator**:

\[ \boxed{ \hat\theta=S_\lambda(a)= \begin{cases} a-\lambda,&a>\lambda,\\ 0,&|a|\le\lambda,\\ a+\lambda,&a<-\lambda. \end{cases} } \]

Equivalently,

\[ \boxed{S_\lambda(a)=\operatorname{sign}(a)(|a|-\lambda)_+.} \]

**Comparison with squared \(\ell_2\) regularization:** For the corresponding Ridge problem,

\[ \min_\theta\left\{\frac12(\theta-a)^2+\lambda\theta^2\right\}, \]

the unique solution is

\[ \boxed{\hat\theta_{\mathrm{ridge}}=\frac{a}{1+2\lambda}.} \]

Thus, **Lasso produces exact zeros** whenever \(|a|\le\lambda\), whereas **Ridge continuously shrinks coefficients** toward zero without making them exactly zero unless \(a=0\).

**Key takeaway:** The nondifferentiability of the \(\ell_1\) penalty at zero enables exact sparsity, while the smooth squared \(\ell_2\) penalty produces shrinkage without sparsity.