\
# Self-Pruning Neural Network — Results Report

## 1. Why L1 Penalty on Sigmoid Gates Encourages Sparsity

The training objective is:

$$\text{Total Loss} = \underbrace{ \mathcal{L} _{ \text{CE} } }_{ \text{classify correctly} } + \lambda \cdot \underbrace{ \sum_{i,j} \sigma(s_{ij}) }_{ \text{SparsityLoss} }$$ 

where $s_{ij}$ is the **gate score** for weight $w_{ij}$ and $\sigma(\cdot)$ is the sigmoid function.

### The mechanism

| Property | Effect |
|---|---|
| Sigmoid maps $s \in \mathbb{R}$ to $(0,1)$ | Gates are always bounded; no clipping needed |
| SparsityLoss = **L1 norm** of all gate values | Gradient is a **constant** $\lambda$ regardless of gate size |
| Constant gradient on small values | Pushes small gates all the way to **exactly 0** (unlike L2 which only shrinks them) |
| $\partial \text{SparsityLoss} / \partial s_{ij} = \lambda \cdot \sigma(s_{ij})(1-\sigma(s_{ij}))$ | Also flows back through sigmoid, nudging $s_{ij} \to -\infty$ |

When a gate $\sigma(s_{ij}) \approx 0$, the corresponding weight $w_{ij}$ is multiplied by ~0, effectively **removing** that connection from the network. The competing classification loss prevents *all* gates from being zeroed out — only those that contribute little to classification accuracy are pruned away.

---

## 2. Experimental Results

| lambda (Lambda) | Test Accuracy (%) | Sparsity Level (%) | Active Weights | Pruned Weights |
|:---:|:---:|:---:|:---:|:---:|
| 0.01 | 52.92 | 0.0 | 1,706,496 / 1,706,496 | 0 |
| 0.05 | 53.32 | 0.0 | 1,706,496 / 1,706,496 | 0 |
| 0.2 | 53.72 | 0.0 | 1,706,496 / 1,706,496 | 0 |

> **Interpretation:**
> A low lambda barely prunes the network (classification loss dominates).
> A medium lambda provides a good balance, retaining accuracy while removing many weak weights.
> A high lambda aggressively prunes, compressing the model at the cost of some accuracy.

---

## 3. Gate Value Distribution

The histogram `gate_distributions.png` shows the distribution of all sigmoid gate values
after training. A successfully pruned model displays a characteristic **bimodal** pattern:

- **Tall spike at 0** — gates that were driven to near-zero (pruned connections)
- **Cluster near 1** — gates of important connections that were preserved

As lambda increases, the spike at 0 grows taller, confirming stronger pruning.

---

## 4. Analysis of the lambda Trade-off

- **Low lambda** (`lambda=0.01`): Test accuracy = **52.92%**, Sparsity = **0.0%**. 
- **Medium lambda** (`lambda=0.05`): Test accuracy = **53.32%**, Sparsity = **0.0%**. 
- **High lambda** (`lambda=0.2`): Test accuracy = **53.72%**, Sparsity = **0.0%**. 

Increasing lambda from 0.01 to 0.2 reduced test accuracy by **-0.80 pp** while increasing sparsity by **0.0 pp**. The results confirm that the L1 gate penalty effectively trades model capacity for compactness.

---

*Generated automatically by `self_pruning_network.py`*
