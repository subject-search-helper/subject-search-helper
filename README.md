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
