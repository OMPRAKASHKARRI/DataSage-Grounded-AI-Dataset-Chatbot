# Screenshots — STATUS: PENDING (none captured yet)

No screenshots were captured while building (no browser was available). **Do not submit mock-ups.** Capture real ones:

## Automatic (Playwright)
```powershell
pip install playwright
python -m playwright install chromium
streamlit run app.py                      # terminal 1 (needs GROQ_API_KEY for the answer screenshots)
python scripts/capture_screenshots.py     # terminal 2
```
## Manual (Win + Shift + S)
Save in this folder with these names:
1. `01_home.png` — chatbot home / welcome screen
2. `02_factual_question.png` — ask "What is the B.Tech tuition fee?"
3. `03_paraphrased_question.png` — "How much does it cost per year to study B.Tech?"
4. `04_unsupported_fallback.png` — "What is the tuition fee for the MBA program?" (exact fallback text)
5. `05_sources.png` — expand "Sources cited" and "Retrieved candidates"
6. `06_dataset_explorer.png` — Dataset Explorer page
7. `07_evaluation.png` — Evaluation page (after running `python scripts/evaluate.py --live`)

Then tick the screenshot item in `docs/assignment_checklist.md`.
