'''Główny start aplikacji'''
import app.logging_config  #konfiguruje logowanie przy starcie
from app.core import pipeline


if __name__ == '__main__':
    pipeline()
