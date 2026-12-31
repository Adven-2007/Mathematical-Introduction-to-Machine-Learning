# Homework 6

## Part 1: Understand the forward pass

### (1)

| Tensor | Shape |
|---|---|
| Input embeddings | \(B\times T\times d=4 \times 256 \times 256\) |
| \(Q,K,V\) before splitting into heads | \(B\times T\times d=4 \times 256 \times 256\) |
| \(Q,K,V\) after splitting into heads | \(B\times H\times T\times \frac{d}{H}=4 \times 4 \times 256 \times 64\) |
| Attention scores for one head | \(B\times T\times T = 4\times 256 \times 256\) |
| Concatenated head outputs | \(B\times T\times d=4 \times 256 \times 256\) |
| FFN hidden states | \(B\times T\times d_{\mathrm{ff}} =4\times 256 \times 1024\) |
| Logits | \(B\times T\times V=4\times 256 \times 8192\) |

- $W_Q$ maps each token state to a query, meaning what it looks for.
- $W_K$ maps it to a key, meaning what it offers for matching.
- $W_V$ maps it to a value, meaning the content that is aggregated. 
- After the heads are concatenated, \(W_O\) mixes their outputs and projects them back to dimension \(d\).

### (2)

- In attention

  For each query position \(i\), softmax is applied over positions \(j\le i\), with $\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_{j'\le i}\exp(s_{ij'})},
  \;
  o_i=\sum_{j\le i}\alpha_{ij}v_j$

  - The weights are nonnegative and sum to one. 

- In next-token prediction

  Softmax is applied over the \(V\) vocabulary logits to obtain \(p(v\mid u_0,\ldots,u_i)\)

  - The cross-entropy loss is \(-\log p(u_{i+1}\mid u_0,\ldots,u_i)\)

For independent zero-mean, unit-variance \(q_j,k_j\in\mathbb R^{d_h}\), their dot product has variance \(d_h\). 

Dividing by \(\sqrt{d_h}\) keeps the scores at order-one scale, preventing softmax saturation and vanishing gradients.

### (3)

For \((u_0,u_1,u_2,u_3)\), the input is \((u_0,u_1,u_2)\) and the target is \((u_1,u_2,u_3)\).

The causal mask sets \(s_{ij}=-\infty\) for \(j>i\) before softmax. Thus position \(i\) can attend only to positions \(j\le i\), and future positions receive zero attention weight. This prevents information leakage while allowing all positions to be computed in parallel.

For position \(i\), RoPE rotates the query and key of each head by \(R_i\): \(q^{\prime}_i=R_iq_i\), \(k^{\prime}_j=R_jk_j\). 

Hence, $q_i^{\prime\top}k_j^{\prime}=q_i^{\top}R_i^{\top}R_jk_j=q_i^{\top}R_{j-i}k_j$

RoPE makes each attention score depend on the relative offset \(j-i\) between two tokens, rather than adding an independent position vector to the content.

### (4)

| Component | Trainable parameters |
|---|:---|
| Token embedding \(E\) | \(Vd=8192\cdot256=2097152\) |
| Attention RMSNorm | \(d=256\) |
| \(W_Q,W_K,W_V,W_O\) | \(4d^2=262144\) |
| FFN RMSNorm | \(d=256\) |
| FFN \(W_1,W_2\) | \(2dd_{\mathrm{ff}}=524288\) |
| One layer total | \(786944\) |
| Two layers total | \(1573888\) |
| Final RMSNorm | \(d=256\) |
| Total | \(3671296\) |

With a separate untied output projection, there would be an extra \(d\times V\) matrix, i.e. \(256\cdot8192=2097152\) parameters. Tying the output projection to \(E\) reuses the same \(V\times d\) matrix and it is counted once. The total drops from \(5768448\) to \(3671296\), saving \(2097152\) parameters.



## Part 2: Train the model

### (1)

**Baseline setup**

- Optimizer: AdamW, \(\beta_1=0.9\), \(\beta_2=0.95\), \(\epsilon=10^{-8}\), decoupled weight decay \(0.1\).
- Learning rate: peak \(0.001\); 5% linear warmup, then cosine decay to zero.
- Batch: global batch of 4 sequences per update, using four one-sequence micro-batches.
- Initialization: \(\mathcal N(0,0.02)\) for embeddings and linear weights; RMSNorm scales of one.
- Stability: gradient-norm clipping at \(1.0\); random seed \(42\).
- Training budget: one epoch.

**Baseline loss curves**

<img src="figures/part2_baseline_loss.png" alt="Baseline training and validation cross-entropy loss" width="85%">

Figure 1: Baseline training and validation CE versus cumulative training tokens. Light blue shows the per-update training loss, dark blue its EMA, and orange the validation loss. 

Both fall from about 9.06 to 5.23 and 5.25. 

Their shapes are similar and the gap is small, indicating no clear overfitting.

### (2)

**Attention map**

<img src="figures/part2_attention_map.png" alt="Baseline attention map for layer 2, head 2" width="65%">

Figure 2: Post-softmax attention of the baseline's second layer, second head on a 25-token validation sentence. Rows are queries and columns are keys. Colors show attention weights; `·` marks a leading space. The blank upper triangle is masked.

- The selected head has a strong local bias.

  On average across all query positions, it assigns attention weight 0.336 to the immediately previous token and 0.198 to itself.

- The head is not limited to the immediately preceding token.

Overall, this head combines a clear preference for recent context with attention to a few earlier anchor positions.



## Part 3: Compare learning rate schedules

### (1)

<img src="figures/part3_schedule_comparison.png" alt="Training and validation loss for cosine and WSD" width="85%">

Figure 3: Training loss on the left and validation loss on the right for warmup + cosine and WSD. Training curves use EMA smoothing.

### (2)

- The largest absolute difference occurs at the final evaluation.

  WSD reaches 5.1350 versus 5.2495 for cosine, a difference of 0.1145. 

- The late decay allows the WSD model to settle and overtake cosine at the final evaluation.

  WSD keeps a high learning rate for longer and then cools down rapidly. The high-rate phase drives continued optimization, while the final decay reduces noise and lets the model converge.

  Cosine decays too early, so its updates are smoother at first but its late steps are too small to make further progress.



## Part 4: Compare optimizers

### (1)

<img src="figures/part4_optimizer_comparison.png" alt="Training and validation loss for AdamW and SGD" width="85%">

Figure 4: Training loss in the left column and validation loss in the right column for AdamW and SGD with momentum 0.9. Each curve corresponds to a different peak learning rate. Training curves use **EMA smoothing**.

### (2)

AdamW's training and validation curves decrease faster and stay mostly below SGD's throughout training.

AdamW adapts the step size for each parameter separately, so parameters with consistently large gradients do not oscillate from overly large updates, while parameters with small gradients do not progress too slowly. SGD uses the same learning rate for all parameters and is generally slower on networks whose parameters have different gradient scales.

But the comparison is not a clean isolation of that effect. Because weight decay is applied with coefficient 0.1 to both optimizers while SGD uses much larger learning rates, its effective weight decay per step is much stronger. The limited one-epoch budget and the SGD grid ending at its best tested value may also favor AdamW.



## Part 5: Compare models with and without RoPE

### (1)

<img src="figures/part5_rope_comparison.png" alt="Training and validation loss with and without RoPE" width="85%">

Figure 5: Training loss on the left and validation loss on the right with and without RoPE. Training curves use **EMA smoothing**.

### (2)

- Throughout training, including validation, the curve with RoPE stays mostly below the curve without RoPE.

  RoPE provides attention with explicit relative-position and distance information, which this task needs in order to exploit word order and local context.

  With RoPE, Q and K are rotated according to their token positions. The relative distance between two tokens changes their dot-product score, making it easier for the model to learn patterns such as what the previous token is and which tokens are close together. Without RoPE, attention scores are computed solely from content similarity.

- The two curves are close at the beginning, and the gap widens as training proceeds.

  At the start of training, the two models have parameters close to random initialization and make little use of positional relations, so the gap between their curves is small.

  As the parameters are updated, further reducing the loss requires the model to exploit word order and relative-distance information more heavily. With RoPE, this information enters the Q–K dot product directly; without RoPE, the model can only infer position implicitly from content and the causal structure. Therefore, the gap widens as training proceeds.
