""" File for extracting information about universities from Excel files. """

import pandas as pd
from pathlib import Path

def get_data_from_file(file: str) -> pd.DataFrame:

    """
    Finds path and reads the Excel file.

    Args:
        file: Excel file name.

    Returns:
        pd.DataFrame: DataFrame with the data from the Excel file.
    """

    script = Path(__file__).parent
    path_to_file = script / file
    data_file = pd.read_excel(path_to_file)

    return data_file

def get_info_from_pg(file: str) -> list[dict]:

    """
        Extracts all infromation from an Excel file.

        Args:
            file: Excel file name.

        Returns:
            list[dict]: List of dictionaries with the data from the Excel file.

        Name of columns:

        "KRAJ" 
        "MIASTO"
        "NAZWA UCZELNI PARTNERSKIEJ"
        "WYDZIAŁ PG"
        "DATA PODPISANIA"
        "OBOWIAZUJE OD"
        "OBOWIĄZUJE DO"
        "ID UMOWY"
        "SPECJALNOŚĆ NAUKOWA"
        "PODSTRONA"
        "KONTAKT"
    """

    data_file = get_data_from_file(file)
    uni = []

    for i in range(len(data_file)):

        uni.append({

            "city": data_file["MIASTO"][i],
            "country":  data_file["KRAJ"][i],
            "university_name": data_file["NAZWA UCZELNI PARTNERSKIEJ"][i],
            "department_pg": data_file["WYDZIAŁ PG"][i],
            "specialization": data_file["SPECJALNOŚĆ NAUKOWA"][i],
            "url": data_file["PODSTRONA"][i],
        })

    return uni


def get_info_from_all_Erasmus(file: str) -> list[dict]:

    """
        Extracts info from an Ecel file.

        Args:
            file: Excel file name.

        Returns:
            list[dict]: List of dictionaries with the data from the Excel file.
        
        Name of Columns:

        Legal Name
        City
        Country
        Website Url
        Erasmus Code
        Proposal Number
        PIC
        OID
        Street
        Post Cd
        Erasmus Eche Start
        Erasmus Eche End

    """
    data_file = get_data_from_file(file)
    uni = []
    for i in range(len(data_file)):

        if i == 0:
            continue

        uni.append({
        
                    "city": data_file["City"][i],
                    "country":  data_file["Country"][i],
                    "university_name": data_file["Legal Name"][i],
                    "department_pg": None,
                    "specialization": None,
                    "url": data_file["Website Url"][i],
                })

    return uni
    


if __name__ == "__main__":

    file_all_Erasmus  = "accredited-HEIs-Erasmus-2021-2027_26052026.xlsx"
    file_pg = "pg_erasmus_contracts_2026.xlsx"
    University_info = get_info_from_all_Erasmus(file_all_Erasmus)
    University_info_pg = get_info_from_pg(file_pg)