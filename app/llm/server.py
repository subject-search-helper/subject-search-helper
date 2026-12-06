import logging
import subprocess
import time
from pathlib import Path

import httpx

from app.paths import LLAMA_LOG_FILE, LLAMA_SERVER_BIN, LLM_PRESETS, ROOT

logger = logging.getLogger(__name__)


class LlmServer:

    def __init__(self, port = 8080, models_max = 1, startup_timeout = 180, log_file = "logs/llama_server.log"):
        '''
        Args:
            port (int, optional): port of the server. Defaults to 8080.
            models_max (int, optional): how many models can be loaded at once. Defaults to 1.
            startup_timeout (int, optional): seconds to wait for the server to start. Defaults to 180.
            log_file (str, optional): file for the server output. Defaults to "logs/llama_server.log".
        '''       
        self.startup_timeout = startup_timeout
        self.log_file = Path(log_file)
        self.port = port
        self.models_max = models_max
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc = None
        self.log = None

    def is_ready(self):
        '''Checks if the server answers on /health.

        Returns:
            bool: True if the server is ready, False if not or unreachable
        '''      
        try:
            return httpx.get(f"{self.base_url}/health", timeout = 2).status_code == 200
        except httpx.HTTPError:
            return False

    def start(self):
        '''Starts llama-server or reuses one already running on the port.

        Raises:
            RuntimeError: if LLAMA_SERVER_BIN is not set
            RuntimeError: if the process cannot be started
            RuntimeError: if the process stops before it is ready
            TimeoutError: if the server is not ready within startup_timeout

        Returns:
            LlmServer: self
        '''       
        if self.is_ready():
            logger.info("LLM server is used on %s", self.base_url)
            return self
        if not LLAMA_SERVER_BIN:
            raise RuntimeError("Set LLAMA_SERVER_BIN in .env (path to llama-server.exe)")

        cmd = [LLAMA_SERVER_BIN,
               "--models-preset", str(LLM_PRESETS),
               "--models-max", str(self.models_max),
               "--host", "127.0.0.1", "--port", str(self.port),
               "--no-webui"]
        logger.info("Start LLM server: %s", " ".join(cmd))
        try:
            self.log_file.parent.mkdir(parents = True, exist_ok = True)
            self.log = open(self.log_file, "ab")
            self.proc = subprocess.Popen(cmd, stdout = self.log, stderr = subprocess.STDOUT, cwd = ROOT)
        except OSError as e:
            self.stop()
            raise RuntimeError(f"Cannot start llama-server ({LLAMA_SERVER_BIN})") from e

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
        '''Stops the server process which was started and closes the log file'''      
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
        '''Gets the state of a model from the router

        Args:
            alias (str): preset name from models.ini

        Raises:
            RuntimeError: if the server answer is unexpected or unreachable
            RuntimeError: if the preset is not in models.ini

        Returns:
            str: state of the model
        '''      
        try:
            models = httpx.get(f"{self.base_url}/models", timeout = 5).json()["data"]
            for model in models:
                if model["id"] == alias:
                    return model["status"]["value"]
        except (KeyError, TypeError, ValueError, httpx.HTTPError) as e:
            raise RuntimeError(f"Unexpected error from {self.base_url}") from e
        raise RuntimeError(f"No model '{alias}' in {LLM_PRESETS}")

    def load(self, alias, timeout = 120):
        '''Loads a model and waits until it is ready.

        Args:
            alias (str): preset name from models.ini
            timeout (int, optional): seconds to wait for loading. Defaults to 120.

        Raises:
            RuntimeError: if the load request fails
            RuntimeError: if the model fails to load
            TimeoutError: if the model is not loaded within timeout
        '''        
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
        '''Unloads a model to free VRAM. Only logs a warning if it fails.

        Args:
            alias (str): preset name from models.ini
        '''     
        try:
            httpx.post(f"{self.base_url}/models/unload", json = {"model": alias}, timeout = 30).raise_for_status()
            logger.info("Model %s unloaded", alias)
        except httpx.HTTPError as e:
            logger.warning("Can't unload model %s, see %s: %s", alias, self.log_file, e)

    def __enter__(self):
        '''Starts the server when entering

        Returns:
            LlmServer: self
        '''        
        return self.start()

    def __exit__(self, *exc):
        '''Stops the server when leaving or after an error'''        
        self.stop()
