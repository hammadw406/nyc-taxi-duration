# NYC Yellow Taxi Trip Duration Prediction

CS281 Artificial Intelligence Lab, Open Ended Lab II.

We predict how many minutes a taxi trip will take, using only information known at pickup. The data is the full 2024 set of NYC TLC Yellow Taxi records (about 40 million rows).

- **Split by time:** train January to October, validation November, test December 2024
- **Models:** median baseline, zone-pair history, Linear Regression, XGBoost, PyTorch neural network with zone embeddings
- **Metrics:** MAE, RMSE, R² and training time

## Results (December 2024 test month)

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| Median baseline | 9.98 | 15.67 | -0.122 |
| Zone-pair history | 5.81 | 9.39 | 0.597 |
| Linear Regression | 5.01 | 8.10 | 0.700 |
| XGBoost | 4.87 | 7.81 | 0.722 |
| **Neural network** | **4.80** | **7.67** | **0.731** |

See [REPORT.md](REPORT.md) for the discussion.

## Files

| Path | Content |
|---|---|
| `taxi_duration.ipynb` | The complete notebook, with outputs from the full run |
| `OEL-II-Report(F25607151).docx` / `.pdf` | Full lab report |
| `REPORT.md` | Short report |
| `outputs/full/` | Metrics tables from the full run |
| `outputs/full/plots/` | All plots |
| `requirements.txt` | Python packages |

The raw data (about 700 MB) is not in this repository. The notebook downloads it.

## Setup

For GPU training, install a PyTorch build with CUDA.

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Check the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Run

Open the notebook with `jupyter lab`. It starts with `DEBUG = True`, which uses a small sample from each month. For all rows, change the default in the setup cell, or run it from the terminal:

```bash
TAXI_DEBUG=0 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 taxi_duration.ipynb
```

Without an NVIDIA GPU, the notebook uses the CPU. Use DEBUG mode in that case.
