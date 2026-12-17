# Stage 2: Handwritten Digit Classification with an MLP
Stage 3-5: https://github.com/Pocket-sys32/ECS-170

A neural network built in PyTorch that reads 28x28 images of handwritten digits and predicts which digit (0 to 9) each one shows. It reached **97.34% accuracy** on 10,000 test images.

Built by a 5-person team for ECS 170 (Artificial Intelligence) at UC Davis, Fall 2026.

## Model

A fully connected network (multi-layer perceptron) with three hidden layers:

```text
784 pixels -> 256 -> 128 -> 64 -> 10 digit scores
```

Each hidden layer uses ReLU. The digit with the highest output score is the prediction.

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 1,500 |
| Batch | Full training set each epoch |
| Input | Raw pixel values (0 to 255), not normalized |

## Data

The data comes already split into `train.csv` (60,000 images) and `test.csv` (10,000 images). Each row has 785 integers: the digit label, then 784 pixel values. The files are not included in this repo.

## Results

| Metric | Score |
|---|---:|
| Accuracy | 0.9734 |
| Precision (weighted) | 0.9734 |
| Recall (weighted) | 0.9734 |
| F1 (weighted) | 0.9734 |

These are the scores from our report. The predictions saved in this repo come from a run that scored 97.10%. The code does not set a random seed, so scores change slightly between runs.

In that saved run, the most common mistakes were reading a 4 as a 9 (17 times) and a 5 as a 3 (16 times).

### Other configurations we tried

| Layers | Learning rate | Epochs | Accuracy |
|---|---:|---:|---:|
| **784-256-128-64-10 (final)** | **0.001** | **1,500** | **97.34%** |
| 784-512-10 | 0.001 | 100 | 94.40% |
| 784-256-128-10 | 0.01 | 100 | 87.69% |
| 784-512-10 | 0.01 | 50 | 70.40% |
| 784-1500-256-10 | 0.01 | 100 | 61.96% |
| 784-1024-10 | 0.1 | 500 | 55.26% |
| 784-1024-10 | 0.1 | 10 | 28.92% |

### What we learned

- **Learning rate mattered a lot.** Both runs at 0.001 beat every run at 0.01 or 0.1.
- **Wider was not better.** At the same learning rate and epochs, widening the 3-layer model dropped accuracy from 87.69% to 61.96%.
- **More epochs had diminishing returns.** Loss kept falling through all 1,500 epochs, but most of the drop came early.

## Running it

You need Python 3 and these packages:

```bash
pip install torch numpy scikit-learn
```

**1. Combine the folders.** The Stage 2 code sits in a nested folder but uses shared code one level up. From the outer `ECS170_Fall_2026_Source_Code_Template` folder:

```bash
cp -r ECS170_Fall_2026_Source_Code_Template/* .
```

**2. Add the data** to the outer folder:

```text
data/stage_2_data/stage_2_data/train.csv
data/stage_2_data/stage_2_data/test.csv
```

**3. Check one import.** In `local_code/stage_2_code/Method_MLP.py`, the `Evaluate_Accuracy` import should be:

```python
from local_code.stage_2_code.Evaluate_Metrics import Evaluate_Accuracy
```

**4. Train and test:**

```bash
cd script/stage_2_script
PYTHONPATH=../.. python script_mlp.py
```

On Windows PowerShell, run `$env:PYTHONPATH = "..\.."` first, then `python script_mlp.py`.

Training runs on the CPU. The script prints the scores and saves predictions to `result/stage_2_result/`, replacing the saved file.

## Code

| File | What it does |
|---|---|
| `Method_MLP.py` | Defines, trains, and tests the network |
| `Dataset_Loader.py` | Reads the CSV files |
| `Setting_PreSplit.py` | Runs the full train and test process |
| `Evaluate_Metrics.py` | Calculates accuracy, precision, recall, and F1 |
| `script_mlp.py` | Sets the options and starts the run |

## Limitations and next steps

- We compared configurations on the test set, so the final score may be slightly optimistic. A separate validation set would fix this.
- Several comparisons changed more than one setting at once, so they do not isolate the effect of each one.
- Scaling pixels to 0 to 1, training in mini-batches, and setting a random seed are the first improvements to try.

## Credits

The base classes and project structure come from the ECS 170 course template by Jiawei Zhang.
