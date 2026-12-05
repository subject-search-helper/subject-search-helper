"""
    Konfiguracja logowania dla całej aplikacji.

    W innych plikach wystarczy zaimportować moduł i używać logera:
    import logging
    logger = logging.getLogger(__name__)

"""
import logging

from app.paths import APP_LOG_FILE, LOGS_DIR

LOGS_DIR.mkdir(exist_ok=True)

logger = logging.getLogger("app")
logger.setLevel(logging.DEBUG)

#do podglądu na konsoli
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))

#do debugowania w pliku
file_handler = logging.FileHandler(APP_LOG_FILE, encoding="utf-8")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter('%(asctime)s::%(levelname)s::'
                                            '%(name)s::%(funcName)s::'
                                            '%(lineno)d::%(message)s'))

logger.addHandler(console_handler)
logger.addHandler(file_handler)