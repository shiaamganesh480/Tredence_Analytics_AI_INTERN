# Self-Pruning Neural Network (CIFAR-10)

This repository contains the implementation of a "Self-Pruning" Neural Network that learns to dynamically remove its own connections during training using a gated-weight mechanism and L1 sparsity regularization.

## Project Structure
- `shi.py`: Main script containing the `PrunableLinear` layer, network definition, and training/evaluation loops.
- `report.md`: A detailed report explaining the sparsity mechanism and summarizing experimental results.
- `results.json`: Raw results (accuracy, sparsity) for different lambda values.
- `gate_distributions.png`: Histograms showing the distribution of learned gate values.
- `training_curves.png`: Loss curves for classification and total loss.
- `sparsity_accuracy_tradeoff.png`: Visualization of the trade-off between model compactness and accuracy.

## Implementation Highlights
1. **Custom Prunable Layer**: Weights are multiplied by a sigmoid-activated learnable "gate" parameter.
2. **Sparsity Penalty**: An L1 norm penalty is applied to the gates, forcing non-essential connections towards zero.
3. **Automated Analysis**: The script automatically compares multiple lambda values and generates visual and textual reports.

## How to Run
Ensure you have PyTorch, torchvision, and Matplotlib installed.
```bash
python shi.py
```

## Results Summary
The network effectively identifies weak connections. By increasing the regularization parameter (lambda), the network can be made significantly sparser at a modest cost to test accuracy.
