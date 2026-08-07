# treeCalc

A decision-tree / coin-toss expected-value calculator. The analysis lives in
`treeCalc.ipynb`, which imports helpers from `treeCalcInternal.py`.

| File | Purpose |
| --- | --- |
| `treeCalc.ipynb` | The notebook you actually run |
| `treeCalcInternal.py` | Helper module — **must sit next to the notebook** |
| `environment.yml` | Conda environment |

Dependencies: Python 3.11, `pandas`, `matplotlib`, and JupyterLab.

---

## 1. Create the conda environment

From this directory:

```bash
conda env create -f environment.yml
conda activate treecalc
```

If you have `mamba` or a recent conda, this takes well under a minute. To pick
up later edits to `environment.yml`:

```bash
conda env update -f environment.yml --prune
```

To start over:

```bash
conda env remove -n treecalc
```

---

## 2. Running in Anaconda / Jupyter Notebook

### Option A — launch Jupyter from the activated environment (simplest)

```bash
conda activate treecalc
cd /path/to/dad          # the directory holding treeCalc.ipynb
jupyter lab              # or: jupyter notebook
```

A browser tab opens; click `treeCalc.ipynb`. Because Jupyter was launched from
inside the env, the default kernel is already the right one — no kernel
switching needed.

### Option B — Anaconda Navigator

Navigator only lists environments that have a Jupyter kernel registered, so do
this once:

```bash
conda activate treecalc
python -m ipykernel install --user --name treecalc --display-name "Python (treecalc)"
```

Then:

1. Open **Anaconda Navigator**.
2. In the **Environments** tab, confirm `treecalc` is listed.
3. Go to **Home**, set the **Applications on** dropdown to `treecalc`, and
   launch **Jupyter Notebook** (or JupyterLab).
4. Navigate to this folder and open `treeCalc.ipynb`.
5. Verify the kernel: **Kernel → Change kernel → Python (treecalc)**. The
   kernel name is shown in the top-right of the notebook.

### Confirm you're on the right interpreter

Run this in the first cell — it should report 3.11 and a path containing
`envs/treecalc`:

```python
import sys, pandas as pd, matplotlib
print(sys.version)
print(sys.executable)
print(pd.__version__, matplotlib.__version__)
```

### Notes

- Plots render inline by default in Jupyter 7+; no `%matplotlib inline` needed.
- `environment.yml` installs `matplotlib-base`, which has no desktop GUI
  backend. That's fine for notebooks. If you want `plt.show()` to open a
  standalone window, change `matplotlib-base` to `matplotlib` in
  `environment.yml` and re-run the `conda env update` command above.
- Keep `treeCalcInternal.py` in the same directory as the notebook — the
  notebook does `from treeCalcInternal import *`, which resolves relative to
  the notebook's working directory.

---

## 3. Running in Google Colab

Colab does **not** use `environment.yml`. It ships a single preinstalled Python
environment, and there is no way to `conda activate` into the running kernel.
You have two options.

### Option A — pip-install into the Colab runtime (recommended)

This is the normal Colab workflow and takes seconds. Colab already includes
`pandas` and `matplotlib`; this cell just aligns the versions with
`environment.yml`.

```python
%pip install -q "pandas>=2.3.3,<3.0" "matplotlib>=3.11.1,<4.0"
```

> If pip reports that packages were upgraded, use **Runtime → Restart session**
> before running the rest of the notebook, so the new versions are imported.

Then make `treeCalcInternal.py` available — pick one:

**Upload it manually** (easiest for a one-off):

```python
from google.colab import files
files.upload()          # select treeCalcInternal.py from your machine
```

**Or mount Google Drive** (persists between sessions — put both files in a
Drive folder first):

```python
from google.colab import drive
drive.mount('/content/drive')

import os
os.chdir('/content/drive/MyDrive/treeCalc')   # adjust to your folder
```

**Or clone from git**, if this project is in a repo:

```python
!git clone https://github.com/<user>/<repo>.git
%cd <repo>
```

Sanity check before running the analysis cells:

```python
import sys, pandas as pd, matplotlib
print(sys.version)
print(pd.__version__, matplotlib.__version__)
from treeCalcInternal import *      # should raise nothing
```

Colab's Python is typically newer than 3.11. That's fine here — this project
uses no 3.11-specific syntax and its dependencies all support newer Pythons.

### Option B — a real conda environment in Colab via `condacolab`

Only worth it if you need the exact conda environment. It **restarts the
runtime and takes several minutes**, and Colab's own preinstalled packages are
replaced by a Miniconda install.

Run this **alone in the first cell**, then wait for the automatic restart:

```python
!pip install -q condacolab
import condacolab
condacolab.install()
```

After the kernel comes back, in a new cell:

```python
import condacolab
condacolab.check_all()
```

Then upload `environment.yml` (`files.upload()`) and install its packages into
the base environment — Colab's kernel runs in `base`, so do **not** create a
named env, since you cannot activate it:

```python
!mamba env update -n base -f environment.yml
```

Note this ignores the `name: treecalc` key in the file and installs into
`base`. Restart the runtime once more if imports still resolve to old versions.
