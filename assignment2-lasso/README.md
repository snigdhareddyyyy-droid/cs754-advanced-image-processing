# Assignment 2: The LASSO

| Question | Code |
|---|---|
| 1. Proof of the RIP recovery theorem | Written answer |
| 2a. Denoising | [denoise_dct.m](denoise_dct.m) |
| 2b, 2c. Patches from compressive measurements | [compressive_patches.m](compressive_patches.m) |
| 2d. Convergence of coordinate descent | Written answer |
| 3. Comparing two kinds of theorem | Written answer |
| 4. Robust regression and the LASSO | Written answer |

## Question 1: Proof of the RIP recovery theorem

### Problem

Justify each step in the proof of Theorem 1.2 of Candès, *The restricted isometry property and its implications for compressed sensing* (2008). It bounds the error of

$$x^\ast = \arg\min_{z} \lVert z \rVert_1 \quad \text{subject to} \quad \lVert y - \Phi z \rVert_2 \le \varepsilon$$

where $y = \Phi x + z_0$ with $\lVert z_0 \rVert_2 \le \varepsilon$, assuming $\delta_{2s} < \sqrt{2} - 1$.

### Notation

- $h = x^\ast - x$ is the error.
- $T_0$ holds the $s$ largest entries of $x$. $T_1$ holds the $s$ largest entries of $h$ outside $T_0$, $T_2$ the next $s$, and so on.
- $h_T$ is $h$ restricted to $T$, and $e_0 = s^{-1/2} \lVert x_{T_0^c} \rVert_1$ measures how far $x$ is from being $s$-sparse.

### Solution

**1. The error is nearly invisible to Φ.** Both $x$ and $x^\ast$ satisfy the constraint, so by the triangle inequality

$$\lVert \Phi h \rVert_2 \le \lVert \Phi x^\ast - y \rVert_2 + \lVert y - \Phi x \rVert_2 \le 2\varepsilon$$

**2. The far tail is small.** Every entry of $h_{T_j}$ is at most the average size of the entries of $h_{T_{j-1}}$, so

$$\lVert h_{T_j} \rVert_2 \le \sqrt{s}\thinspace \lVert h_{T_j} \rVert_\infty \le s^{-1/2} \lVert h_{T_{j-1}} \rVert_1$$

Summing over $j \ge 2$ and using the triangle inequality,

$$\lVert h_{(T_0 \cup T_1)^c} \rVert_2 \le \sum_{j \ge 2} \lVert h_{T_j} \rVert_2 \le s^{-1/2} \lVert h_{T_0^c} \rVert_1$$

**3. Minimality limits the tail.** Since $x^\ast = x + h$ has the smallest $\ell_1$ norm, the reverse triangle inequality on $T_0$ and $T_0^c$ gives

$$\lVert x \rVert_1 \ge \lVert x + h \rVert_1 \ge \lVert x_{T_0} \rVert_1 - \lVert h_{T_0} \rVert_1 + \lVert h_{T_0^c} \rVert_1 - \lVert x_{T_0^c} \rVert_1$$

Substituting $\lVert x \rVert_1 = \lVert x_{T_0} \rVert_1 + \lVert x_{T_0^c} \rVert_1$ and rearranging,

$$\lVert h_{T_0^c} \rVert_1 \le \lVert h_{T_0} \rVert_1 + 2 \lVert x_{T_0^c} \rVert_1$$

**4. The tail is controlled by the head.** Combine steps 2 and 3 with the Cauchy–Schwarz bound $\lVert h_{T_0} \rVert_1 \le \sqrt{s}\thinspace \lVert h_{T_0} \rVert_2$:

$$\lVert h_{(T_0 \cup T_1)^c} \rVert_2 \le \lVert h_{T_0} \rVert_2 + 2e_0$$

**5. The RIP bounds the head.** Write $\Phi h_{T_0 \cup T_1} = \Phi h - \sum_{j \ge 2} \Phi h_{T_j}$ and take the inner product with $\Phi h_{T_0 \cup T_1}$.

- By Cauchy–Schwarz, step 1 and the RIP, $|\langle \Phi h_{T_0 \cup T_1}, \Phi h \rangle| \le 2\varepsilon \sqrt{1 + \delta_{2s}}\thinspace \lVert h_{T_0 \cup T_1} \rVert_2$.
- The RIP makes vectors with disjoint supports nearly orthogonal: $|\langle \Phi h_{T_0}, \Phi h_{T_j} \rangle| \le \delta_{2s} \lVert h_{T_0} \rVert_2 \lVert h_{T_j} \rVert_2$, and the same holds for $T_1$.
- Since $(a+b)^2 \le 2(a^2+b^2)$, we have $\lVert h_{T_0} \rVert_2 + \lVert h_{T_1} \rVert_2 \le \sqrt{2}\thinspace \lVert h_{T_0 \cup T_1} \rVert_2$.

Together with the lower RIP bound $(1 - \delta_{2s}) \lVert h_{T_0 \cup T_1} \rVert_2^2 \le \lVert \Phi h_{T_0 \cup T_1} \rVert_2^2$ and step 2, dividing by $\lVert h_{T_0 \cup T_1} \rVert_2$ gives

$$\lVert h_{T_0 \cup T_1} \rVert_2 \le \alpha \varepsilon + \rho\thinspace s^{-1/2} \lVert h_{T_0^c} \rVert_1, \qquad \alpha = \frac{2\sqrt{1+\delta_{2s}}}{1-\delta_{2s}}, \quad \rho = \frac{\sqrt{2}\thinspace \delta_{2s}}{1-\delta_{2s}}$$

**6. Solve for the head.** Step 3 gives $s^{-1/2} \lVert h_{T_0^c} \rVert_1 \le \lVert h_{T_0 \cup T_1} \rVert_2 + 2e_0$. The condition $\delta_{2s} < \sqrt{2} - 1$ is exactly what makes $\rho < 1$, so the terms can be collected:

$$\lVert h_{T_0 \cup T_1} \rVert_2 \le \frac{\alpha \varepsilon + 2\rho e_0}{1 - \rho}$$

**7. Total error.** Adding the head and the tail from step 4,

$$\lVert h \rVert_2 \le 2 \lVert h_{T_0 \cup T_1} \rVert_2 + 2e_0 \le \frac{2}{1-\rho}\left(\alpha \varepsilon + (1+\rho) e_0\right)$$

**8. Noiseless case in the ℓ1 norm.** When $\varepsilon = 0$, step 5 and Cauchy–Schwarz give $\lVert h_{T_0} \rVert_1 \le \rho \lVert h_{T_0^c} \rVert_1$. With step 3,

$$\lVert h_{T_0^c} \rVert_1 \le \frac{2}{1-\rho} \lVert x_{T_0^c} \rVert_1, \qquad \lVert h \rVert_1 \le \frac{2(1+\rho)}{1-\rho} \lVert x_{T_0^c} \rVert_1$$

So if $x$ is exactly $s$-sparse and there is no noise, recovery is exact.

## Question 2a: Denoising

### Problem

Add Gaussian noise of variance 4 to the Barbara image. Remove it using the fact that $8 \times 8$ patches of natural images are nearly sparse in the 2D-DCT basis $U$.

### Solution

For each overlapping noisy patch $y$, solve the LASSO and average the results:

$$\min_\theta \tfrac12 \lVert y - U\theta \rVert_2^2 + \lambda \lVert \theta \rVert_1$$

[ISTA](../common/lasso_ista.m) repeats a gradient step on the first term followed by soft thresholding. Here $U$ is orthonormal, so ISTA with step size 1 finishes in one iteration: threshold $U^\top y$ by $\lambda$. The script checks that iterating gives the same answer.

### Results

| Method | RMSE |
|---|---|
| Noisy image | 0.0146 |
| ISTA, λ = 1 | 0.0129 |
| ISTA, λ = 1.25 (best) | 0.0128 |
| Hard threshold at 3σ | **0.0124** |

![Denoising results](results/denoising.png)

Hard thresholding does slightly better because it leaves large coefficients alone, while soft thresholding shrinks them all. The noise is mild, so the differences are small.

## Questions 2b and 2c: Patches from compressive measurements

### Problem

Observe each $8 \times 8$ patch only through 32 Gaussian measurements, $y = \Phi x$, where the entries of $\Phi$ are drawn from $N(0,1)$. Reconstruct Barbara and the top-left $256 \times 256$ part of Goldhill with $\lambda = 1$, using ISTA and then cyclic coordinate descent.

### Solution

Both methods minimise the same function, with $A = \Phi U$:

$$\min_\theta \tfrac12 \lVert y - A\theta \rVert_2^2 + \lambda \lVert \theta \rVert_1$$

- **ISTA** uses step size $1/L$, where $L$ is the largest eigenvalue of $A^\top A$. This is the largest step for which the standard convergence proof holds.
- **[Coordinate descent](../common/lasso_cd.m)** minimises over one coefficient at a time, cycling through them. With $r_j$ the residual when coefficient $j$ is left out, $\theta_j = S_\lambda(a_j^\top r_j) / \lVert a_j \rVert^2$.

**Warm starts matter.** Pixel values go up to 255, so $\lambda = 1$ is tiny. Starting from zero, ISTA first fits $y$ with a dense vector, and then each step can shrink it only slightly. After 200 iterations the patch error is still 0.71. [Solving a sequence](../common/lasso_path.m) of 40 problems from large λ down to 1, each starting from the last solution, avoids this.

### Results

| Image | ISTA | Coordinate descent |
|---|---|---|
| Barbara | 0.0447 | 0.0442 |
| Goldhill | 0.0316 | 0.0313 |

The two objective values agree to within 0.1%, as they should. With half as many measurements as pixels, most of the image is recovered. The loss is mainly in fine texture, such as the stripes on the scarf, which is less sparse in the DCT.

![Barbara](results/compressive_barbara.png)
![Goldhill](results/compressive_goldhill.png)

## Question 2d: Convergence of coordinate descent

### Problem

When is cyclic coordinate descent guaranteed to converge for the LASSO?

### Answer

It converges when the objective is a **smooth convex function plus a separable convex function**, and each one-dimensional step has a unique minimiser (Tseng, 2001). The LASSO fits:

- the squared loss is convex and differentiable;
- the penalty $\lVert \theta \rVert_1 = \sum_j |\theta_j|$ is a sum of convex functions of single coordinates;
- each coordinate problem is strictly convex if no column of $A$ is zero.

For such functions, a point that cannot be improved along any single coordinate is a global minimum. Separability is essential: with a penalty such as $\sum_j |\theta_j - \theta_{j-1}|$ (the fused LASSO), coordinate descent can get stuck at a point that is not optimal.

The minimum value reached is always the global one. The minimiser itself is unique only under extra conditions, such as $A$ having full column rank or its columns being in general position.

## Question 3: Comparing two kinds of theorem

### Problem

Compare the theorem from the paper in [assignment 1, question 2](../assignment1-greedy-recovery#question-2-neural-networks-for-compressed-sensing) with Theorem 3 from class.

### Answer

| | Paper: generalisation bound | Theorem 3 |
|---|---|---|
| What it bounds | Gap between a network's average error on training data and on new data | Reconstruction error of each signal |
| Assumptions | Training samples drawn from the same distribution as test signals | Sensing matrix satisfies the RIP |
| Kind of statement | Average case, with high probability | Worst case, for every signal |

**Advantages of the paper's result.** It covers learned reconstruction, and the sparsifying dictionary does not have to be known in advance. It needs no RIP, which is hard to verify. It shows that depth costs only a logarithmic factor.

**Advantages of Theorem 3.** It bounds the actual reconstruction error, whereas a small generalisation gap says nothing if the training error itself is large. It needs no training data, holds for every signal, and shows directly how the error depends on noise and on how sparse the signal is.

## Question 4: Robust regression and the LASSO

### Problem

This is exercise 2.10 of *Statistical Learning with Sparsity*. Suppose the columns of $X$ may be perturbed by $\Delta = (\delta_1, \dots, \delta_p)$ with $\lVert \delta_j \rVert_2 \le c_j$, and we want the best $\beta$ for the worst perturbation:

$$\min_\beta \max_{\Delta} \lVert y - (X + \Delta)\beta \rVert_2$$

Relate this to the LASSO.

### Solution

Let $r = y - X\beta$. For any allowed perturbation, the triangle inequality gives

$$\Big\lVert r - \sum_j \beta_j \delta_j \Big\rVert_2 \le \lVert r \rVert_2 + \sum_j c_j |\beta_j|$$

Equality holds for $\delta_j = -c_j\thinspace \mathrm{sign}(\beta_j)\thinspace r / \lVert r \rVert_2$ (or any fixed unit vector in place of $r / \lVert r \rVert_2$ if $r = 0$). So the problem is **exactly**

$$\min_\beta \lVert y - X\beta \rVert_2 + \sum_j c_j |\beta_j|$$

This is the square-root LASSO, because the residual norm is not squared. Squaring the inner objective does not change the minimiser, since squaring is increasing for nonnegative numbers. But $(\lVert r \rVert_2 + \sum_j c_j|\beta_j|)^2$ is not the same as $\lVert r \rVert_2^2 + \sum_j c_j|\beta_j|$, so the link to the usual LASSO needs one more step.

Let $\hat\beta$ be a solution with residual $\hat r \ne 0$. Its optimality condition is $x_j^\top \hat r / \lVert \hat r \rVert_2 = c_j s_j$, where $s_j$ is a subgradient of $|\hat\beta_j|$. Multiplying by $\lVert \hat r \rVert_2 / N$ gives the optimality condition of

$$\min_\beta \frac{1}{2N} \lVert y - X\beta \rVert_2^2 + \sum_j \lambda_j |\beta_j|, \qquad \lambda_j = \frac{c_j \lVert \hat r \rVert_2}{N}$$

So the robust solution is also a weighted LASSO solution, with weights that depend on the data through $\lVert \hat r \rVert_2$. With all $c_j$ equal, it is a point on the ordinary LASSO path. This gives another reading of the $\ell_1$ penalty: it protects against errors in the features.
