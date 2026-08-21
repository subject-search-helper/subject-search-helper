from .check_pdf import PDFChecker, PDF
from .get_subject_card import SubjectCard
from .get_program import Program
import pymupdf
from pathlib import Path
import logging
import sys


def run_pdf_checker(filenames: list) -> None:
    '''Run pdf checker for a list of filenames.

    Args:
        filenames: list of filenames
    '''
    logging.basicConfig(level=logging.INFO)
    sys.stdout.reconfigure(encoding='utf-8')

    for path in [filenames[0],  filenames[1], filenames[2], filenames[3]]:
        pdf = PDF(path)
        doc = pymupdf.open(path)
        pdf_checker = PDFChecker()
        is_card, is_program = pdf_checker.check_pdf(doc, lang=pdf.lang)
        logging.info(f"{path}: lang={pdf.lang}, result={is_card, is_program}")

        if is_card:
            subject_card = SubjectCard(pdf, doc, pdf_checker.anchors, lang=pdf.lang)
            print(f"semester: {subject_card.semester}")
            print(f"ECTS: {subject_card.ects}")
            print(f"Language: {subject_card.language}")
            print(f"Field of study: {subject_card.study_field}")
            print(f"Tittle: {subject_card.tittle}")
            print(f"Description: {subject_card.description}")
        elif is_program:
            logging.info(f"PDF {path} is a course program")
            program = Program(pdf, doc)
        else:
            logging.info("PDF is not a course description or course program")

if __name__ == "__main__":

    filenames = [
        Path(__file__).parent / "677d40db-3487-47ea-b15d-86769bed7c96.pdf",
        Path(__file__).parent / "Podstawy-cybernetyki-363003.pdf",
        Path(__file__).parent / "FKST UPlan BCSCe EN.pdf",
        Path(__file__).parent / "catalogue-international-bachelor-mechanical-materials-and-aerospace-engineering-2025-2026.pdf"
    ]

    run_pdf_checker(filenames)