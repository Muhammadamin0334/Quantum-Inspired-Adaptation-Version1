# Quantum-Inspired Adaptation Version 1

This repository contains a standalone GPU training script for attaching a
quantum-inspired reservoir and Grover-style adapter to a frozen causal language
model.

## Run

Install the runtime dependencies, then run:

```bash
pip install torch datasets transformers tqdm
python quantum_reservoir_grover_adapter.py
```

The script trains on Alpaca-style public data (falling back to Databricks Dolly),
supports fp16 or bfloat16 on CUDA where available, and writes:

- `q_reservoir_grover_adapters.pt`
- `grover_run_metrics.json`

## Google Colab

Open `colab_finetune.ipynb` in Google Colab. The notebook will:

1. Clone this repository.
2. Install the Python dependencies.
3. Select GPU runtime and set up the environment.
4. Run `quantum_reservoir_grover_adapter.py`.

In Colab, use **Runtime → Change runtime type → T4 GPU** before starting.
Because the repository is public, the notebook can clone it without a GitHub
token.

## Windows executable

Run the **Build Windows executable** GitHub Actions workflow, or run locally on
Windows:

```bat
python -m pip install -r requirements.txt
python -m pip install pyinstaller
pyinstaller --clean --noconfirm build_windows.spec
```

The downloadable executable is written to `dist\QuantumReservoirGroverAdapter.exe`.
This bundles the application into one executable, but it does not guarantee
that a determined person cannot reverse-engineer or recover its behavior.
