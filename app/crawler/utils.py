import re

# config default data
DIFF_DATA_TYPES = (".xslt", ".xml", ".jpeg", ".png", ".jpg", ".csv", ".doc", ".docs", ".svg")
THRESHOLD = 0.7
MARGIN = 0.2
MAX_RUN_PAGES = 500
MAX_RERUN_PAGES = 6000
BEAM = 20

#regexes crawler
LANGUAGE_CODES = "bg|cs|da|de|el|en|es|et|fi|fr|ga|hr|hu|is|it|lt|lv|mt|nb|nl|no|pl|pt|ro|ru|sk|sl|sv|tr|uk|zh"
PATH_LANG_REGEX = re.compile(rf"^(/[^/]+)?/({LANGUAGE_CODES})([-_][a-z]{{2}})?(/|$)")
LANG_SIGN_REGEX = re.compile(rf"(lang|locale|language|sprache|hl|idioma)=({LANGUAGE_CODES})")
HTML_LANG_REGEX = re.compile(r"<html[^>]*\slang=[\"']?([a-z]{2})", re.IGNORECASE)

#regexes helpers
SKIP_HREF = ("javascript:", "mailto:", "tel:", "#")
DOMAIN_CONFIGS = ("all", "same_host", "faculty_only")
NOISE_PARAMS = {"fontsize", "contrast", "returnto", "gclid", "fbclid", "gbraid", "wbraid",
                "pk_campaign", "pk_kwd"}
NOISE_PREFIXES = ("utm_", "gad_")