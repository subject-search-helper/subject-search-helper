''' Chceks if pdf file is a course description'''

import pymupdf
from pathlib import Path
import json
from collections import Counter
import unicodedata
import logging

logger = logging.getLogger(__name__)

class PDFChecker:
    def __init__(self):
        anchors_path = Path(__file__).parent / 'pdf_anchors.json'
        try:
            with open(anchors_path, 'r', encoding='utf-8') as f:
                self.anchors = json.load(f)
            logger.info(f"PDFChecker initialized")
        except FileNotFoundError:
            logger.error(f"PDFChecker initialization failed: {anchors_path} not found")
            raise
            
    def check_pdf(self, doc: pymupdf.Document) -> bool:
        '''
            Checks based on couple criteria if the pdf file is a course decription card
            
            Args:
                doc: pymupdf document object
            
            Returns:
                bool: True if the pdf file is a course decription card, False otherwise
        '''
        text = ""
        for i in range(min(6, doc.page_count)):
            text += doc.load_page(i).get_text()
        text = strip_diacritics(text.lower())
    
        page_check, coverage = self.check_first_page(text)
        
        logger.info(f"Coverage: {coverage}")
        if not page_check and coverage < 5:
            logger.info("PDF is not a course description card")
            
            return False
    
        return True
         
    def check_first_page(self, text: str) -> tuple[bool, int]:

        '''
        Checks based on the first page if the pdf file is a course decription card
        
        Args:
            text: text from the first page
        
        Returns:
            tuple[bool, int]: Tuple of (is_course_card, coverage)
        '''
        first_check = False

        doc_type_anchors = self.anchors['doc_type_anchors']
        field_anchors = self.anchors['field_presence_anchors']

        for lang_keywords in doc_type_anchors['positive_single_course'].values():
                for keyword in lang_keywords:
                    if keyword in text:
                        first_check = True
                        break
                if first_check:
                    break
        if not first_check:
            for lang_keywords in doc_type_anchors['negative_multi_course_plan'].values():
                for keyword in lang_keywords:
                    if keyword in text:
                        first_check = False
                        break
    
        flat_fields = {
            field: {phrase for phrases in langs.values() for phrase in phrases}
            for field, langs in field_anchors.items()
        }
    
        coverage = sum(1 for field, keywords in flat_fields.items() if any(kw in text for kw in keywords))
    
        return first_check, coverage

def strip_diacritics(text: str) -> str:
    '''
    Removes diacritics from text
    
    Args:
        text: text with diacritics
    
    Returns:
        str: text without diacritics
    '''
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if unicodedata.category(c) != 'Mn')

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    filename = Path(__file__).parent / "677d40db-3487-47ea-b15d-86769bed7c96.pdf"
    filename1 = Path(__file__).parent / "Podstawy-cybernetyki-363003.pdf"
    filename2 = Path(__file__).parent / "FKST UPlan BCSCe EN.pdf"

    doc = pymupdf.open(filename1)  # or pymupdf.Document(filename)
    pdf_checker = PDFChecker()

    print(pdf_checker.check_pdf(doc))

    

