# 📊 Roofline Model Profiler

This project analyzes the computational cost and memory characteristics of deep learning model operations using a **Roofline model**. It provides a set of modular Python classes that define operators (e.g., `SoftMax`, `GEMM`, `Convolution`) and estimates their arithmetic intensity and operation counts.

---

## 🗂️ Project Structure

```
.
├── operator_base.py          # Base Operator class with operation weight logic
├── operators.py              # Definitions for SoftMax, GEMM, LayerNorm, Attention, Convolution, etc.
├── analye_model.py           # Main script to analyze a sequence of operators
├── plot_rooflines.py         # Generates Roofline plots from analyzed data
├── system.py                 # Describes target system memory bandwidth and peak compute
├── unit.py                   # Defines units and helper functions
├── requirements.txt          # Dependencies
└── roofline.ipynb            # Jupyter notebook for interactive analysis
```

---

## 🧠 Features

* Modular operator framework (`Operator` base class with overridable ops)
* Support for op-cost customization via `weights` dict
* Predefined deep learning ops: `SoftMax`, `LayerNorm`, `GEMM`, `Attention`, `Convolution`
* Arithmetic intensity and FLOP estimation
* Roofline plot generation using `matplotlib` and `seaborn`

---

## 🔧 Installation

Create an environment with the required packages:

```bash
conda create -n roofline_env --file requirements.txt
conda activate roofline_env
```

Or using pip:

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

1. **Define Operators:**

```python
from operators import SoftMax, GEMM, Convolution

op1 = SoftMax([64, 256])
op2 = GEMM([32, 128, 256, 512])
op3 = Convolution([16, 64, 32, 32], kernel_size=(3, 3), stride=1, padding=1)
```

2. **Analyze Operators:**

```python
from analye_model import analyze_model

analyze_model([op1, op2, op3])
```

3. **Plot Roofline:**

```bash
python plot_rooflines.py
```

---

## 📈 Roofline Model

The Roofline model characterizes an algorithm’s performance in terms of:

* **Operational Intensity (OI)**: FLOPs / Bytes
* **Attainable Performance**: Limited by memory bandwidth or peak compute

This project computes these metrics per operator and visualizes them for performance tuning.

---

## ⚙️ Custom Operator Weights

To reflect your target hardware:

```python
custom_weights = {
    "mul": 2,
    "add": 3,
    "div": 5,
    "exp": 4
}
softmax = SoftMax([128, 256], weights=custom_weights)
```

---

## 📒 Notebook Usage

Open the `roofline.ipynb` notebook to interactively:

* Create and visualize operators
* Measure and compare arithmetic intensities
* Plot the Roofline diagram

---

## 🧪 Testing

To validate operator logic, run:

```python
# test.py (you can create this)
from operators import SoftMax, GEMM

op = SoftMax([64, 128])
print(op.get_tensors(), op.num_ops)
```

---

## 📚 References

* Williams et al. "Roofline: An Insightful Visual Performance Model for Multicore Architectures"
* [Intel Advisor Roofline Model](https://www.intel.com/content/www/us/en/docs/advisor/user-guide/2023-0/roofline.html)

---

## 📝 License

MIT License – feel free to adapt and extend.

---

