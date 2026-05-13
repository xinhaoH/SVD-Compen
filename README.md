<div align="center">
<h1>Decomper</h1>
<h3>
[ICML 2026] Representation Drift Compensation: A Near-Zero Inference Cost Enhancement for LLM Decomposition
<h3>
</div>

<p align="center">
<img width="100%" alt="image" src="overview.png">    
</p>


## File Map

```text
.
├── playground.sh          # Launch script
├── playground_llama.py    # LLaMA model driver
├── playground_opt.py      # OPT model driver
├── utils.py               # Shared utilities
├── helper.py              # Helper classes for model handling
└── hook.py                # Forward-pass hooks
```

## Installation

```bash
pip install torch transformers datasets lm-eval tqdm matplotlib numpy pandas click
```

## Quick Start

```bash
./playground.sh
```

## Data Paths

Several hard-coded paths are used inside the scripts; adapt them to your environment before running:

* Path to save SVD decomposition results  
* Path to save hidden-state caches
