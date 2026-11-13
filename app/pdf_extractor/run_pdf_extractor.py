from .check_pdf import PDFChecker, PDF, check_pdf
from .get_subject_card import SubjectCard
from .get_program import Program
import pymupdf
from pathlib import Path
import logging
import sys


def run_pdf_checker(filenames):
    """Run pdf checker for a list of filenames."""
    logging.basicConfig(level=logging.INFO)
    sys.stdout.reconfigure(encoding='utf-8')

    results = []
    is_card = False
    pdf_checker = PDFChecker()

    for path in filenames:
        path = Path(path)
        if not path.exists():
            continue
        pdf = PDF(path)
        doc = pymupdf.open(path)
        res = pdf_checker.classify_pdf(doc, lang=pdf.lang, pdf=pdf)
        # results.append({"file": path.name, "lang": pdf.lang, **res})
        is_card = res['is_card']
        results.append({"file": path.name, "lang": pdf.lang, "is_card": is_card})
        #print(is_card)

    return results

if __name__ == "__main__":
    filenames = [
        Path(__file__).parent /"pdf" / "677d40db-3487-47ea-b15d-86769bed7c96.pdf",
        Path(__file__).parent /"pdf"/ "Podstawy-cybernetyki-363003.pdf",
        Path(__file__).parent /"pdf"/ "FKST UPlan BCSCe EN.pdf",
        Path(__file__).parent /"pdf"/ "catalogue-international-bachelor-mechanical-materials-and-aerospace-engineering-2025-2026.pdf",
        Path(__file__).parent /"pdf"/ "Ders-Web_Tasarm.pdf",
        Path(__file__).parent /"pdf"/ "Siglas_GITA_curso_2026-27.pdf",
        Path(__file__).parent /"pdf"/ "GA_14TS_145025001_ES_2026-27.pdf",
        Path(__file__).parent /"pdf"/ "G2170.pdf",  
        Path(__file__).parent /"pdf"/ "2.-Accounting-2024.pdf",
        Path(__file__).parent /"pdf"/ "Erasmus-course-catalogue-law-2024_2025.pdf"
    ]

    run_pdf_checker(filenames)

    # to check pdfs for scraper

    # is_card = check_pdf(filenames[0])
    # print(is_card)