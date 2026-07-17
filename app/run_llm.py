'''Główny start aplikacji'''
import asyncio
import app.logging_config  #konfiguruje logowanie przy starcie
from app.llm.router import which_llm

Student_info = {
    "countries": ["Hiszpania", "Włochy", "Francja", "Portugalia"],
    "university": "Politechnika Gdańska",
    "course": "Automatyka, cybernetyka i robotyka",
    "semester": ["zimowy"],
    "num_ects": [30],
    "languages": ["angielski", "polski"],
    "other": "brak"
}

async def main():
    llm = which_llm("system", Student_info)
    response = llm.system_message()
    if response:
        print(response.choices[0].message.content)
    else:
        print("Błąd: nie udało się uzyskać odpowiedzi z API")

asyncio.run(main())