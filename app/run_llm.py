'''Główny start aplikacji'''
import asyncio
import app.logging_config  #konfiguruje logowanie przy starcie
from app.llm.router import which_llm

# Student_info = {
#     "countries": ["Hiszpania", "Włochy", "Francja", "Portugalia"],
#     "university": "Politechnika Gdańska",
#     "course": "Automatyka, cybernetyka i robotyka",
#     "semester": ["zimowy"],
#     "num_ects": [30],
#     "languages": ["angielski", "polski"],
#     "other": "brak"
# }

sample_page = """# Studia II stopnia - 
informacje o rekrutacji | Politechnika Gdańska  ## Studia II stopnia  ##  Nawigacja Rekrutacja  
* Aktualności * Oferta edukacyjna * Akty prawne * Studia I stopnia * Studia II stopnia 
* Rekrutacja krok po kroku * Terminarz * Wymagane dokumenty * Limity * Opłata rekrutacyjna * Wykaz kierunków 
* Kontakt * Rekrutacja - cudzoziemcy * Rekrutacja - obywatele polscy * Rekrutacja - Szkoły Doktorskie  
## Zapraszamy do zapoznania się ze wszystkimi informacjami dotyczącymi rekrutacji na studia II stopnia  
# Kandydaci posiadający polskie obywatelstwo  
Kandydaci będący obywatelami innych państw (w tym obywatele Ukrainy objęci w Polsce ochroną czasową)."""

async def main():
    llm = which_llm("scraping_judge", text=sample_page)
    response = llm.system_message()
    if response:
        print(response.choices[0].message.content)
    else:
        print("Błąd: nie udało się uzyskać odpowiedzi z API")

asyncio.run(main())