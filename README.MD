# SNN Train Masking: Temporary Conversion of ANNs to SNNs during Training

**Paper**: _The Two Worlds Finally Meet: Temporary Conversion of ANNs to SNNs in Training Time_  
**Author**: Simone Greco  
**Company**: [NeuralLead](https://www.neurallead.com)  
**Contact**: research@neurallead.com

---

## Abstract

Artificial Neural Networks (ANNs) and Spiking Neural Networks (SNNs) are traditionally considered incompatible—ANNs operate with continuous activations and backpropagation, while SNNs use event-based spike dynamics and local learning rules (like STDP).  
**SNN Train Masking** is a novel methodology that temporarily transforms ANN activations into spike trains during training, enabling the application of SNN rules (Reward-STDP, homeostasis) without changing inference behavior. This approach enables cross-domain training and opens the way for hybrid ANN↔SNN pipelines.

---

## Directory Structure

```
.
├── main_or.py           # Runs SNN Train Masking on the OR task
├── main_xor.py          # Runs SNN Train Masking on the XOR task
├── plot_system.py       # Utility for producing training/validation plots
├── reward_stdp_fast.py  # Implementation of Reward-STDP learning rule
└── SNNTrainingMask.py   # Core SNN Train Masking logic and homeostasis
```

---

## Installation & Requirements

- Python 3.11.11
- PyTorch >= 2.8.0+cu126
- Nvidia GPU recommended

Install dependencies:
```bash
pip install torch matplotlib
```

---

## Usage

**Train on OR logic task**  
```bash
python main_or.py
```
**Train on XOR logic task**  
```bash
python main_xor.py
```
**Plot results:**  
```bash
python plot_system.py
```

Activations supported: `Sigmoid`, `ReLU`, `Tanh`, and mixed-layer configurations. Both main scripts report training loss and final predictions, demonstrating the efficacy of the SNN Train Masking technique.

---

## Method Overview

### 1. Temporary Conversion (SNN Train Masking)
- ANN activations are mapped to deterministic or probabilistic spike trains (temporal encoding) within a fixed window.
- During training, classical forward passes are preserved but weight updates use spike-timing-driven rules (Reward-STDP).

### 2. Reward-Modulated STDP
- Synaptic updates follow spike timing difference and are modulated by task feedback (global reward based on target-output error).

### 3. Homeostatic Plasticity  
- After STDP updates, homeostasis ensures neurons maintain target minimum and maximum spike rates, avoiding "dead neurons".

### 4. Evaluation Tasks  
- **OR** and **XOR** logic tables, simple tabular datasets for demonstration.
- Network architecture: feedforward (2-32-1 neurons).
- Training: 
   - OR: 1000 epochs
   - XOR: 2000 epochs
   - Batch size: 1
   - Updates at epoch end.
- Learning rate: `0.01`
- SNN Masking: 50 timesteps per batch.

---

## Results (Sample)

| Task   | Activ. | Final Loss | Predictions         | Accuracy |
|--------|--------|------------|--------------------|----------|
| OR     | Sigmoid|   ~0.24    | [0.0, 1.0, 1.0, 1.0] | 100%     |
| OR     | ReLU   |  <0.001    | [0.0, 1.0, 1.0, 1.0] | 100%     |
| OR     | Tanh   |   ~0.025   | [0.0, 1.0, 1.0, 1.0] | 100%     |
| XOR    | Sigmoid|   ~1.97    | [0.0, 1.0, 1.0, 0.0] | 100%     |
| XOR    | ReLU   | <1e-5      | [0.0, 1.0, 1.0, 0.0] | 100%     |
| XOR    | Tanh   |   ~0.21    | [0.0, 1.0, 1.0, 0.0] | 100%     |

_See scripts for full logs on initialization, convergence and prediction details._

---

## What is "SNN Train Masking"?

- **Training:** Spike conversion & SNN rules are only applied during the weight update phase.
- **Inference:** Standard ANN inference is preserved. Optionally, convert output to spike trains for hybrid ANN↔SNN interfaces.
- **Hybridization:** Enables a seamless interface between "digital" ANNs and event-based SNNs, at both training and inference.

---

## Future Work

- Extending to more complex models (CNNs, Transformers, Reinforcement Learning agents).
- Applying to online learning in robotics or real-time environments.
- Development of bidirectional hybrid pipelines for neuromorphic hardware and classical systems.

---

## Citation

If you use this work, please cite:
```
Greco, Simone (2025). The Two Worlds Finally Meet: Temporary Conversion of ANNs to SNNs in Training Time. NeuralLead.
```

---

## References

- Maass, W. (1997). Networks of spiking neurons: The third generation of neural network models. Neural Networks.
- Ponulak & Kasiński, (2010). Supervised learning in spiking neural networks with ReSuMe: sequence learning, classification, and spike shifting. Neural Computation.
- Bi & Poo (1998). Synaptic modifications in cultured hippocampal neurons: Dependence on spike timing, synaptic strength, and cell type. J Neurosci.

---

## License

Distributed under the BSD 3 License.