from crawl4ai import (AsyncWebCrawler, BrowserConfig,
                      CrawlerRunConfig, CacheMode, DefaultMarkdownGenerator, PruningContentFilterLXML)
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy

INIT_JS = r"""
{
  const s = {inflight: 0, lastMut: performance.now()};
  window.__c4a = s;

  const originalFetch = window.fetch;
  window.fetch = (...args) => {
    s.inflight++;
    return originalFetch(...args).finally(() => s.inflight--);
  };

  const originalSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function (...args) {
    s.inflight++;
    this.addEventListener('loadend', () => s.inflight--);
    return originalSend.apply(this, args);
  };

  const observer = new MutationObserver(() => { s.lastMut = performance.now(); });
  observer.observe(document, {childList: true, subtree: true, characterData: true});
}
"""

QUIET_WAIT = """js:() => {
  const s = window.__c4a;
  if (!s) return true;
  const quietFor = performance.now() - s.lastMut;
  return s.inflight === 0 && quietFor > 500;
}"""
QUIET_TIMEOUT = 10000

