import logging
import subprocess
import time
import shutil
import app.config as config

logger = logging.getLogger(__name__)

def has_gpu():
    '''Checks if there is a gpu available

    Returns:
        bool: True when an NVIDIA GPU with a working driver is available, if not False
    '''    
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(["nvidia-smi", "-L"], capture_output = True, text = True, timeout = 10)
    except (subprocess.TimeoutExpired, OSError) as e:
        logger.warning("nvidia-smi failed: %s", e)
        return False
    return result.returncode == 0 and "GPU" in result.stdout


def check_vram():
    '''Checks how much VRAM of the first GPU in MiB

    Returns:
        (total, free) in MiB, or None without GPU
    '''    
    if not has_gpu():
        return None
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"], capture_output = True, text = True, timeout = 10)
        first_gpu = result.stdout.splitlines()[0]
        total, free = map(int, first_gpu.split(","))
    except (subprocess.TimeoutExpired, OSError) as e:
        logger.warning("nvidia-smi failed: %s", e)
        return None
    except (IndexError, ValueError):
        logger.warning("Unexpected nvidia-smi output: %r", result.stdout)
        return None
    return total, free


def wait_for_vram(needed, timeout = 60):
    '''Checks if enough VRAM is free

    Args:
        needed (int): free VRAM needed in MiB
        timeout (int, optional): seconds to wait. Defaults to 60.

    Returns:
        bool: True if there is enough MiB or no GPU, False if time is after the limit
    '''    
    deadline = time.monotonic() + timeout
    while True:
        vram = check_vram()
        if vram is None:
            return True
        total, free = vram
        if free >= min(needed, total - 200):
            logger.debug("Free VRAM %d MiB, needed %d MiB", free, needed)
            return True
        if time.monotonic() > deadline:
            logger.error("Free VRAM %d MiB, needed %d MiB", free, needed)
            return False
        time.sleep(2)


        