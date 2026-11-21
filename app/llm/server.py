import logging
import subprocess
import sys
import time
from pathlib import Path
import httpx
import app.config as config

logger = logging.getLogger(__name__)


class LlmServer:

    def __init__(self, port = 8080, models_max = 1, startup_timeout = 180, log_file = "logs/llama_server.log"):
        self.startup_timeout = startup_timeout
        self.log_file = Path(log_file)
        self.port = port
        self.models_max = models_max
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc = None
        self.log = None

    def is_ready(self):
        try:
            return httpx.get(f"{self.base_url}/health", timeout = 2).status_code == 200
        except httpx.HTTPError:
            return False

    def start(self):
        if self.is_ready():
            logger.info("LLM server is used on %s", self.base_url)
            return self
        if not config.LLAMA_SERVER_BIN:
            raise RuntimeError("Set LLAMA_SERVER_BIN in .env (path to llama-server.exe)")

        cmd = [config.LLAMA_SERVER_BIN,
               "--models-preset", str(config.LLM_PRESETS),
               "--models-max", str(self.models_max),
               "--host", "127.0.0.1", "--port", str(self.port),
               "--no-webui"]
        logger.info("Start LLM server: %s", " ".join(cmd))
        try:
            self.log_file.parent.mkdir(parents = True, exist_ok = True)
            self.log = open(self.log_file, "ab")
            self.proc = subprocess.Popen(cmd, stdout = self.log, stderr = subprocess.STDOUT, cwd = config.ROOT)
        except OSError as e:
            self.stop()
            raise RuntimeError(f"Cannot start llama-server ({config.LLAMA_SERVER_BIN})") from e

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                returncode = self.proc.returncode
                self.stop()
                raise RuntimeError(f"LLM server stopped at {returncode}, see {self.log_file}")
            if self.is_ready():
                logger.info("LLM server ready")
                return self
            time.sleep(1)
        self.stop()
        raise TimeoutError(f"LLM server didn't start in {self.startup_timeout} s")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout = 15)
            except subprocess.TimeoutExpired:
                logger.warning("LLM server didn't stop in 15 s, killed")
                self.proc.kill()
                self.proc.wait()
            logger.info("LLM server stopped")
        self.proc = None
        if self.log:
            self.log.close()
            self.log = None

    def status(self, alias):
        try:
            models = httpx.get(f"{self.base_url}/models", timeout = 5).json()["data"]
            for model in models:
                if model["id"] == alias:
                    return model["status"]["value"]
        except (KeyError, TypeError, ValueError, httpx.HTTPError) as e:
            raise RuntimeError(f"Unexpected error from {self.base_url}") from e
        raise RuntimeError(f"No model '{alias}' in {config.LLM_PRESETS}")

    def load(self, alias, timeout = 120):
        try:
            httpx.post(f"{self.base_url}/models/load", json = {"model": alias}, timeout = 30).raise_for_status()
        except httpx.HTTPError as e:
            raise RuntimeError(f"Can't load model {alias}, see {self.log_file}") from e
        start = time.monotonic()
        deadline = start + timeout
        while time.monotonic() < deadline:
            state = self.status(alias)
            if state == "loaded":
                logger.info("Model %s loaded in %.1f s", alias, time.monotonic() - start)
                return
            if state == "unloaded":
                raise RuntimeError(f"Model {alias} failed to load, see {self.log_file}")
            time.sleep(1)
        raise TimeoutError(f"Model {alias} didn't load in {timeout} s")

    def unload(self, alias):
        try:
            httpx.post(f"{self.base_url}/models/unload", json = {"model": alias}, timeout = 30).raise_for_status()
            logger.info("Model %s unloaded", alias)
        except httpx.HTTPError as e:
            logger.warning("Can't unload model %s, see %s: %s", alias, self.log_file, e)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
