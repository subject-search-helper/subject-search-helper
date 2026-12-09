from app.pdf_extractor import PDFChecker
from app.paths import BENCH_PDF_DIR
from collections import Counter
import app.logging_config
import logging
import sys

logger = logging.getLogger("app.benchmarks.run_pdf_extractor")

def run_pdf_checker(pdf_dir = BENCH_PDF_DIR):
    '''Gives all PDFs in a folder a category

    Args:
        pdf_dir (Path, optional): folder with PDF files. Defaults to BENCH_PDF_DIR.

    Returns:
        list: list of dictionaries with category and if it is a card
    '''

    results = []
    pdf_checker = PDFChecker()
    paths = sorted(pdf_dir.glob("*.pdf"))
    if not paths:
        logger.warning("No PDF in %s, put the PDFs there and run again", pdf_dir)
        return []
    logger.info("Checking %d PDF files from %s", len(paths), pdf_dir)
    for path in paths:
        result = pdf_checker.inspect_pdf(path)
        results.append({"file": path.name, "category": result["category"], "is_card": result["is_card"], "source": result["source"]})
        logger.info("%s | %s | source = %s ", path.name, result["category"], result["source"])
    counts = Counter(r["category"] for r in results)
    logger.info("Checked %d files, categories: %s", len(results), dict(counts))

    return results

if __name__ == "__main__":

    sys.stdout.reconfigure(encoding='utf-8')
    run_pdf_checker(BENCH_PDF_DIR)
