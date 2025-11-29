"""
AI News Summarizer Agent (single-file Streamlit app)
- Orchestrates lightweight "CrewAI-style" agents locally (Fetcher, Cleaner, Summarizer, Categorizer)
- Uses Google Gemini (Generative AI) via the python client if GEMINI_API_KEY is set
- Fallback simple summarizer available when Gemini key is not provided

Dependencies:
    pip install streamlit requests beautifulsoup4 google-generativeai

Usage:
    export GEMINI_API_KEY="your_gemini_api_key"
    streamlit run ai_news_summarizer_agent_streamlit.py

Notes:
- This file intentionally implements a tiny, local multi-agent orchestration (simulating CrewAI) so you can deploy quickly on Streamlit without requiring a paid CrewAI subscription. If you *do* have a CrewAI SDK / orchestration API, you can replace the "Coordinator" with remote agent calls.
- Gemini usage assumes the `google.generativeai` package. If that doesn't match your environment, consult Google GenAI docs and adapt the `GeminiClient` class.

"""

import os
import time
import json
import requests
from typing import Optional, List, Dict, Any
from bs4 import BeautifulSoup
import streamlit as st

# Try importing Google GenAI client (Gemini). If not present, we'll fallback.
try:
    import google.generativeai as genai  # pip package: google-generativeai or google-genai
    GENAI_AVAILABLE = True
except Exception:
    GENAI_AVAILABLE = False


# -----------------------------
# Configuration
# -----------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_MODEL = "gemini-proto"  # change if you prefer another model

# Configure genai client if available and key present
if GENAI_AVAILABLE and GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
    except Exception:
        # some client versions use genai.Client()
        pass


# -----------------------------
# Simple Agent Definitions
# -----------------------------
class FetcherAgent:
    """Fetches HTML content from a URL. The user can also paste article text.
    In a full CrewAI setup this would be a separate service fetching pages.
    """

    @staticmethod
    def fetch_url(url: str) -> Dict[str, Any]:
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; NewsSummarizer/1.0)"
            }
            resp = requests.get(url, headers=headers, timeout=12)
            resp.raise_for_status()

            return {
                "ok": True,
                "url": url,
                "status_code": resp.status_code,
                "text": resp.text,
            }
        except Exception as e:
            return {"ok": False, "error": str(e)}


class CleanerAgent:
    """Parses raw HTML into main text using a simple heuristic (article tag, main tag,
    or fall back to joining <p> tags.
    """

    @staticmethod
    def extract_text(html: str) -> str:
        soup = BeautifulSoup(html, "html.parser")

        # Try obvious containers
        selectors = ["article", "main", "#article", ".article", ".post", "#content"]
        for sel in selectors:
            el = soup.select_one(sel)
            if el:
                text = CleanerAgent._text_from_soup(el)
                if len(text) > 200:
                    return text

        # fallback: gather largest block of <p> text
        paragraphs = [p.get_text(separator=" ").strip() for p in soup.find_all("p")]
        paragraphs = [p for p in paragraphs if len(p) > 20]
        if paragraphs:
            # join while keeping length reasonable
            joined = "\n\n".join(paragraphs)
            return joined

        # last fallback: full body text
        return CleanerAgent._text_from_soup(soup.body if soup.body else soup)

    @staticmethod
    def _text_from_soup(soup) -> str:
        texts = []
        for elem in soup.find_all(text=True):
            # ignore scripts/styles
            if elem.parent.name in ["script", "style", "noscript"]:
                continue
            t = elem.strip()
            if t:
                texts.append(t)
        joined = " ".join(texts)
        # naive compress whitespace
        return " ".join(joined.split())


class GeminiClient:
    """Wrapper around Gemini (google.generativeai). The examples are generic because
    the GenAI client has several variants. Update to match the client you have.

    If genai is not available or no API key is set, this client raises an Exception.
    """

    def __init__(self, model: str = DEFAULT_MODEL):
        if not GENAI_AVAILABLE:
            raise RuntimeError("google.generativeai client not installed")
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY not set")
        self.model = model

    def summarize(self, text: str, max_tokens: int = 256, temperature: float = 0.0) -> str:
        # The exact method depends on the client library version; here's a commonly working pattern.
        prompt = (
            "You are a concise news summarizer. Produce a short summary (3-6 sentences) of the article. "
            "Include the article's main claim, key facts, and any named entities (people/organizations) found.\n\n"
            f"Article:\n{text}\n\nSummary:"
        )
        # Using the python client
        try:
            response = genai.generate_text(
                model=self.model,
                prompt=prompt,
                max_output_tokens=max_tokens,
                temperature=temperature,
            )
            # client returns content depending on version
            if isinstance(response, dict) and "candidates" in response:
                return response["candidates"][0]["content"].strip()
            # some clients return an object with .text
            if hasattr(response, "text"):
                return response.text.strip()
            # try str()
            return str(response).strip()
        except Exception as e:
            # bubble up a readable message
            raise RuntimeError(f"Gemini summarization failed: {e}")


class SimpleLocalSummarizer:
    """A tiny fallback summarizer that uses naive heuristics (first/last sentences + sentence scoring).
    Not as good as Gemini, but useful offline.
    """

    @staticmethod
    def summarize(text: str, max_sentences: int = 5) -> str:
        # split into sentences (very naive)
        import re

        sents = re.split(r"(?<=[.!?]) +", text)
        sents = [s.strip() for s in sents if len(s.strip()) > 20]
        if not sents:
            return text[:400] + ("..." if len(text) > 400 else "")

        # score sentences by length and presence of capitalized words (heuristic for named entities)
        scores = []
        for s in sents:
            score = len(s)
            score += sum(2 for w in s.split() if w.istitle())
            scores.append(score)

        ranked_idx = sorted(range(len(sents)), key=lambda i: scores[i], reverse=True)
        chosen = sorted(ranked_idx[:max_sentences])
        summary = " ".join(sents[i] for i in chosen)
        return summary


class CategorizerAgent:
    """Assigns a simple category/tag to the article based on keyword matching.
    """

    KEYWORD_CATEGORIES = {
        "Politics": ["president", "election", "parliament", "senate", "minister"],
        "Business": ["stock", "market", "company", "unemployment", "GDP"],
        "Tech": ["AI", "startup", "software", "platform", "chip"],
        "Sports": ["match", "tournament", "score", "goal", "league"],
        "Health": ["vaccine", "WHO", "health", "disease", "pandemic"],
    }

    @staticmethod
    def categorize(text: str) -> List[str]:
        lowered = text.lower()
        tags = []
        for cat, kws in CategorizerAgent.KEYWORD_CATEGORIES.items():
            for kw in kws:
                if kw.lower() in lowered:
                    tags.append(cat)
                    break
        if not tags:
            tags = ["General"]
        return tags


# -----------------------------
# Coordinator (simulated CrewAI orchestrator)
# -----------------------------
class Coordinator:
    def __init__(self, use_gemini: bool = False, gemini_model: Optional[str] = None):
        self.use_gemini = use_gemini and GENAI_AVAILABLE and bool(GEMINI_API_KEY)
        self.gemini_model = gemini_model or DEFAULT_MODEL
        if self.use_gemini:
            try:
                self.gemini = GeminiClient(model=self.gemini_model)
            except Exception as e:
                st.warning(f"Gemini client init failed; falling back: {e}")
                self.use_gemini = False
                self.gemini = None
        else:
            self.gemini = None

    def run_pipeline(self, url: Optional[str] = None, pasted_text: Optional[str] = None, max_summary_sentences: int = 4) -> Dict[str, Any]:
        logs = []
        start = time.time()

        # 1) Fetch
        logs.append("Starting FetcherAgent")
        if url:
            fetched = FetcherAgent.fetch_url(url)
            if not fetched.get("ok"):
                return {"ok": False, "error": f"Fetch error: {fetched.get('error')}", "logs": logs}
            html = fetched["text"]
            logs.append(f"Fetched URL (status {fetched.get('status_code')})")
        else:
            html = pasted_text or ""
            logs.append("Using pasted text (no fetch)")

        # 2) Clean
        logs.append("Starting CleanerAgent")
        extracted = CleanerAgent.extract_text(html)
        logs.append(f"Extracted {len(extracted)} characters")

        # 3) Categorize
        logs.append("Starting CategorizerAgent")
        tags = CategorizerAgent.categorize(extracted)
        logs.append(f"Tags: {tags}")

        # 4) Summarize
        logs.append("Starting SummarizerAgent")
        summary = ""
        try:
            if self.use_gemini and self.gemini:
                logs.append(f"Using Gemini model: {self.gemini_model}")
                summary = self.gemini.summarize(extracted, max_tokens=300)
            else:
                logs.append("Using local fallback summarizer")
                summary = SimpleLocalSummarizer.summarize(extracted, max_sentences=max_summary_sentences)
        except Exception as e:
            logs.append(f"Summarization failed: {e}")
            summary = SimpleLocalSummarizer.summarize(extracted, max_sentences=max_summary_sentences)

        elapsed = time.time() - start
        logs.append(f"Pipeline finished in {elapsed:.2f}s")

        return {
            "ok": True,
            "summary": summary,
            "tags": tags,
            "extracted_text": extracted[:2000] + ("..." if len(extracted) > 2000 else ""),
            "logs": logs,
        }


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="AI News Summarizer Agent", layout="wide")
st.title("🗞️ AI News Summarizer Agent (CrewAI-style) — Streamlit Single File")

st.markdown(
    "This demo simulates a small multi-agent (CrewAI-like) pipeline: **Fetcher → Cleaner → Categorizer → Summarizer**."
)

col1, col2 = st.columns([2, 1])

with col1:
    st.header("Input")
    input_mode = st.radio("Input mode:", ["URL", "Paste article text"], index=0)

    url = None
    pasted = None
    if input_mode == "URL":
        url = st.text_input("Article URL")
    else:
        pasted = st.text_area("Paste full article text (or raw HTML)")

    gemini_toggle = st.checkbox("Use Gemini (if GEMINI_API_KEY is set)", value=bool(GEMINI_API_KEY))
    model_choice = st.text_input("Gemini model (optional)", value=DEFAULT_MODEL)
    max_sent = st.slider("Fallback summary max sentences", 1, 10, 4)

    run_btn = st.button("Summarize")

with col2:
    st.header("About / Keys")
    st.write("GEMINI_API_KEY provided:" , bool(GEMINI_API_KEY))
    st.caption(
        "Set GEMINI_API_KEY as an environment variable before running, e.g. export GEMINI_API_KEY=...\n" 
        "If you don't have Gemini, the app uses a local fallback summarizer."
    )
    st.markdown("**Quick tips:**\n- Provide article URL for automatic fetch and parsing.\n- If fetch fails, paste the full article text.\n- Gemini gives higher-quality results when available.")


# Run pipeline when requested
if run_btn:
    coordinator = Coordinator(use_gemini=gemini_toggle, gemini_model=model_choice)
    with st.spinner("Running agents..."):
        result = coordinator.run_pipeline(url=url, pasted_text=pasted, max_summary_sentences=max_sent)

    if not result.get("ok"):
        st.error(result.get("error"))
    else:
        st.header("Results")
        st.subheader("Summary")
        st.write(result["summary"])

        st.subheader("Extract (truncated)")
        st.code(result["extracted_text"])

        st.subheader("Tags / Categories")
        st.write(result["tags"]) 

        st.subheader("Agent Logs")
        for log in result["logs"]:
            st.text("• " + log)

        # Allow user to download JSON result
        st.download_button(
            label="Download result as JSON",
            data=json.dumps(result, indent=2),
            file_name="news_summary_result.json",
            mime="application/json",
        )


# Footer
st.markdown("---")
st.caption("Built as a single-file demo: simulate CrewAI by composing small agents locally and using Gemini for high-quality summarization.")


# End of file