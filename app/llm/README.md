# Moduł LLM

Moduł odpowiada za integrację z lokalnymi modelami językowymi (LLM) za pomocą serwera
[llama-cpp-python](https://github.com/abetlen/llama-cpp-python), który udostępnia API
kompatybilne z OpenAI.

## Wymagania

- Python ≥ 3.12
- Zainstalowane zależności projektu (`uv sync`)
- Plik modelu GGUF w katalogu `models/`

### Dostępne modele

| Model | Plik | Rozmiar |
|---|---|---|
| Qwen 2.5 3B Instruct | `models/qwen2.5-3b-instruct-q4_k_m.gguf` | ~2.0 GB |

Jeśli nie masz jeszcze modelu, pobierz go z [Hugging Face](https://huggingface.co/):

```bash
# Przykład: pobranie Qwen2.5-3B-Instruct (Q4_K_M)
huggingface-cli download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models/
```

## Uruchomienie serwera

### 1. Instalacja `llama-cpp-python` (jeśli jeszcze nie zainstalowano)

Dodaj zależność do projektu:

```bash
uv add "llama-cpp-python[server]>=0.3.35"
```

Lub jeśli jest już w `uv.lock` (ze stash):

```bash
uv sync
```

### 2. Start serwera z modelem Qwen 2.5

```bash
uv run python -m llama_cpp.server --model models/qwen2.5-3b-instruct-q4_k_m.gguf --port 8000
```

Serwer startuje na `http://localhost:8000` i udostępnia endpointy kompatybilne z OpenAI API:
- `POST /v1/chat/completions` — generowanie odpowiedzi
- `GET /v1/models` — lista dostępnych modeli


### Przydatne opcje serwera

| Opcja | Opis | Domyślna |
|---|---|---|
| `--port` | Port serwera | `8000` |
| `--n_ctx` | Rozmiar okna kontekstowego (w tokenach) | `2048` |
| `--n_gpu_layers` | Ile warstw przenieść na GPU (`-1` = wszystkie) | `0` (CPU) |
| `--host` | Adres nasłuchiwania | `localhost` |

Przykład z pełnym wykorzystaniem GPU:

```bash
uv run python -m llama_cpp.server --model models/qwen2.5-3b-instruct-q4_k_m.gguf --port 8000 --n_gpu_layers -1
```

## Struktura modułu

```
app/llm/
├── __init__.py
├── base.py              # Klasa Llm — wrapper na OpenAI API
├── router.py            # Wybór modelu wg zadania (system/analyzer)
├── prompts.py           # Szablony promptów
```
