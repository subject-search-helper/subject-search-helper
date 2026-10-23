import logging
import subprocess
import sys
import time
from pathlib import Path
import httpx  

logger = logging.getLogger(__name__)


class LlmServer:
    """
    Starts the llama.cpp server as a subprocess and waits for it to be ready.
    """

    def __init__(self, model_path, alias="qwen2.5-3b-instruct", port=8000, n_ctx=4096, n_gpu_layers=-1, startup_timeout=180, log_file="logs/llama_server.log"):
        self.model_path = str(model_path)
        self.alias = alias
        self.port = port
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.startup_timeout = startup_timeout
        self.log_file = Path(log_file)
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._proc = None
        self._log = None

    def is_ready(self):
        try:
            return httpx.get(f"{self.base_url}/models", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def start(self):
        if self.is_ready():
            logger.info("Serwer LLM już działa na %s, używam istniejącego", self.base_url)
            return self
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_file, "ab")  # plik, nie PIPE: PIPE bez czytania zablokuje proces
        cmd = [
            sys.executable, "-m", "llama_cpp.server",
            "--model", self.model_path,
            "--model_alias", self.alias,       # musi zgadzać się z LLM_MODEL_NAME
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--n_ctx", str(self.n_ctx),
            "--n_gpu_layers", str(self.n_gpu_layers),
        ]
        logger.info("Start serwera LLM: %s", " ".join(cmd))
        self._proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT)

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"Serwer LLM zakończył się kodem {self._proc.returncode}, zob. {self.log_file}")
            if self.is_ready():
                logger.info("Serwer LLM gotowy")
                return self
            time.sleep(1)
        self.stop()
        raise TimeoutError(f"Serwer LLM nie wystartował w {self.startup_timeout} s")

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._log:
            self._log.close()
            self._log = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()