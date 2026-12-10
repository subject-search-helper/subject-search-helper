# Academic Courses Recommendation System

## Requirements

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) – a fast Python package and environment manager
- [Node.js](https://nodejs.org/) (with npm) – needed to build the frontend
- NVIDIA GPU and `llama-server` for the LLM steps (see [LLM Models](#llm-models))

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/subject-search-helper/subject-search-helper.git
cd subject-search-helper
```

### 2. Install Python dependencies

Dependency management is handled by **uv lock** – a technology significantly faster than pip that ensures a deterministic runtime environment.

```bash
uv sync
uv run crawl4ai-setup
```

The `uv sync` command reads the `uv.lock` file and installs the exact same package versions on every machine.
The `crawl4ai-setup` command installs the browser used by the crawler.

### 3. Configure `.env`

Copy `.env.example` to `.env` and fill in the values:

```bash
cp .env.example .env
```

On Windows (PowerShell): `copy .env.example .env`.

- `HF_TOKEN` – Hugging Face token (used to download models)
- `LLAMA_SERVER_BIN`, `LLM_URL` – see [LLM Models](#llm-models)

### 4. Download checkpoints for finetuned models

e5.pt and bge.pt model checkpoints are available for download under this link: \
https://drive.google.com/drive/folders/1HfL6ZfC-D79S5Ql9wycJ49ztXwrdyYsu?usp=sharing

Place them in `app/embeddings/finetuned_models/` directory.

### 5. Build the frontend

The backend serves the built frontend from `frontend/dist`, which is not stored in the repository.

```bash
cd frontend
npm install
npm run build
cd ..
```

Repeat `npm run build` after every change in `frontend/`.

## Usage

Run from the repository root:

```bash
uv run python -m app.main
```

This starts the FastAPI server on port 8001 (`app/web/server.py`) and opens `http://localhost:8001` in the browser.

### Frontend development

For frontend work with hot reload, run the backend as above and, in a second terminal:

```bash
cd frontend
npm run dev
```

Vite proxies `/api` requests to the backend on port 8001.

## Dependency Management (uv)

| Command | Description |
|---|---|
| `uv sync` | Installs dependencies from `uv.lock` |
| `uv add <package>` | Adds a new package and updates `uv.lock` |
| `uv remove <package>` | Removes a package |
| `uv lock` | Manually regenerates the `uv.lock` file |
| `uv run <script>` | Runs a script in the managed environment |

> The `uv.lock` file is stored in the repository – it guarantees an identical environment for all collaborators.

## PyTorch (GPU / CPU)

The project uses local embedding models, which run on GPU (significantly faster) or CPU (slower, but fully functional).

`pyproject.toml` pins `torch==2.6.0` to the CUDA 12.4 index (`pytorch-cu124`), so `uv sync` installs the GPU build.
Check your NVIDIA driver version and the maximum supported CUDA version with `nvidia-smi`.
If you need a different CUDA tag than cu124, see the selector at
https://pytorch.org/get-started/locally/ and change the index in `pyproject.toml`.

### Verifying Installation

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected output with GPU: `2.6.0+cu124 True`

## LLM Models

Local GGUF models are served by `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) in router mode: one server, several models defined in `app/llm/models.ini`.
The model is selected by the `"model"` field of the request.
See [Using multiple models](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) in the llama.cpp server docs.

### Requirements

- `llama-server.exe` built with CUDA support, path set in `.env` as `LLAMA_SERVER_BIN`
- optional: `LLM_URL` in `.env` if the server runs elsewhere (default `http://127.0.0.1:8080`)
- an NVIDIA GPU (without it the LLM steps are skipped)
- GGUF files placed in `models/` in the repository root, file names as in `models.ini`

| Preset | File | Source |
|---|---|---|
| `qwen2.5-3b` | `qwen2.5-3b-instruct-q4_k_m.gguf` | [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) |
| `qwen3-emb-0.6b` | `Qwen3-Embedding-0.6B-Q8_0.gguf` | [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) |
| `qwen3-rr-4b` | `Qwen.Qwen3-Reranker-4B.Q4_K_M.gguf` | [DevQuasar/Qwen.Qwen3-Reranker-4B-GGUF](https://huggingface.co/DevQuasar/Qwen.Qwen3-Reranker-4B-GGUF) |
| `qwen3-1.7b` | `model-q8_0.gguf` | [scrapegraphai/sgai-qwen3-1.7b-gguf](https://huggingface.co/scrapegraphai/sgai-qwen3-1.7b-gguf) |

With more VRAM you can use `model-f16.gguf` instead: download it and change the `model` line of `[qwen3-1.7b]` in `models.ini`.

The `hf` command comes from `huggingface_hub`, which is installed with the project dependencies, so run it through uv:

```bash
uv run hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models
uv run hf download Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-Q8_0.gguf --local-dir models
uv run hf download DevQuasar/Qwen.Qwen3-Reranker-4B-GGUF Qwen.Qwen3-Reranker-4B.Q4_K_M.gguf --local-dir models
uv run hf download scrapegraphai/sgai-qwen3-1.7b-gguf model-q8_0.gguf --local-dir models
```
