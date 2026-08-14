'Extracts information from a pdf file which has course information'
import pdfplumber

def get_tables(doc, num):
    with pdfplumber.open(doc) as pdf:
        page = pdf.pages[num]  
        if len(page.extract_tables()) == 0:
            page = pdf.pages[num + 1]
        tables = page.extract_tables()

        print(tables)

#    get_tables(doc, 0)