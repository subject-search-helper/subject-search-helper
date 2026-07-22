# Academic Courses Recommendation System

## Requirements

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) – a fast Python package and environment manager

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/subject-search-helper/subject-search-helper.git
cd subject-search-helper
```

### 2. Install dependencies

Dependency management is handled by **uv lock** – a technology significantly faster than pip that ensures a deterministic runtime environment.

```bash
uv sync
```

The `uv sync` command reads the `uv.lock` file and installs the exact same package versions on every machine.

## Usage

```bash
uv run main.py
```

## Dependency Management (uv)

| Command | Description |
|---|---|
| `uv sync` | Installs dependencies from `uv.lock` |
| `uv add <package>` | Adds a new package and updates `uv.lock` |
| `uv remove <package>` | Removes a package |
| `uv lock` | Manually regenerates the `uv.lock` file |
| `uv run <script>` | Runs a script in the managed environment |

> The `uv.lock` file is stored in the repository – it guarantees an identical environment for all collaborators.

## Hardware Requirements (GPU / CPU)

The project uses local embedding models (`multilingual-e5-large`, `LaBSE`),
which can run on GPU (significantly faster) or CPU (slower, but fully functional).

### Installation
- With GPU (NVIDIA, CUDA 12.4+): `uv sync --extra cu124`
- Without GPU / macOS: `uv sync --extra cpu`

Check your NVIDIA driver version and the maximum supported CUDA version with `nvidia-smi`.
If you need a different CUDA tag than cu124, see the selector at
https://pytorch.org/get-started/locally/ and add the appropriate index in `pyproject.toml`.

### Verifying Installation
    uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

Expected output with GPU: `2.6.0+cu124 True`
Expected output without GPU: `2.6.0+cpu False` (this is correct behaviour, not an error)

### Note
Without a GPU, computing embeddings for large datasets (millions of records) will be
significantly slower. Results are cached (`app/embeddings/storage.py`), so
the computation only happens once.