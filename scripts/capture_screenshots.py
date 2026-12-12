"""Capture the 7 required screenshots with Playwright (needs the app running + a Groq key for answers).

  pip install playwright
  python -m playwright install chromium
  streamlit run app.py            # in one terminal
  python scripts/capture_screenshots.py   # in another

Screenshots are real captures of the running app. If anything fails, take them manually (see screenshots/README.md).
"""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "screenshots"
URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
QUESTIONS = [("02_factual_question.png", "What is the B.Tech tuition fee?"),
             ("03_paraphrased_question.png", "How much does it cost per year to study B.Tech?"),
             ("04_unsupported_fallback.png", "What is the tuition fee for the MBA program?")]


def ask(page, text: str) -> None:
    box = page.get_by_placeholder("Ask a question about the dataset…")
    box.fill(text)
    box.press("Enter")
    page.wait_for_timeout(1500)
    page.get_by_text("Searching the dataset").wait_for(state="detached", timeout=90_000)
    page.wait_for_timeout(800)


def main() -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("Playwright is not installed. See the instructions at the top of this file.")
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1400, "height": 900})
        page.goto(URL)
        page.get_by_text("Welcome").wait_for(timeout=120_000)
        page.screenshot(path=str(OUT / "01_home.png"), full_page=True)
        for name, q in QUESTIONS:
            ask(page, q)
            page.screenshot(path=str(OUT / name), full_page=True)
        ask(page, "What is the B.Tech tuition fee?")
        for e in page.get_by_text("Sources cited").all():
            e.click()
        page.screenshot(path=str(OUT / "05_sources.png"), full_page=True)
        for n, label in [("06_dataset_explorer.png", "Dataset Explorer"), ("07_evaluation.png", "Evaluation")]:
            page.get_by_role("link", name=label).first.click()
            page.wait_for_timeout(3000)
            page.screenshot(path=str(OUT / n), full_page=True)
        b.close()
    print("Saved screenshots to", OUT)


if __name__ == "__main__":
    main()
