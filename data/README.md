# Dataset notes

## ⚠️ Provenance: this default dataset is SYNTHETIC

`college_faq.csv` is a **synthetic sample dataset written for this project** about a **fictional** institution,
the *Greenfield Institute of Technology (GIT)*. It is **not** a public dataset, and none of its facts
(fees, dates, e-mail addresses, statistics) describe a real university. Source URLs use the placeholder scheme
`synthetic://greenfield-handbook/<category>`; e-mail addresses use the reserved-style domain `greenfield-example.edu`.

**Why synthetic?** While building, the sandbox could not download from Hugging Face, so no public dataset could be
downloaded, inspected or its licence verified. Rather than copy unverified data, a clearly labelled sample was created.

### Before you submit: replace it with a verified public dataset (recommended)
Candidates found while researching (licence and quality **not verified by me** — check each dataset card yourself):
- Hugging Face `dhirajdj30/EduplusDataset` (question/answer college-portal FAQ)
- Hugging Face `silentone0725/AI_Dataset` (Query/Answer college FAQ)
- Hugging Face `codegood/YU_QA` (university Q&A)

Steps: download the CSV, confirm its licence, then either
1. save it as `data/college_faq.csv` with columns `question,answer[,category,id,source_url]` and run
   `python scripts/build_index.py --force`, **or**
2. upload it in the app sidebar (column mapping is supported).

Then update **this file** (URL, licence, attribution, record count), and **re-write `evaluation/test_cases.json`**
(expected IDs and questions) because the current 30 cases are written for the synthetic records.
Then regenerate `test_report.md` with `python scripts/evaluate.py` and `--live`.

## Structure of `college_faq.csv`
| column | meaning |
|---|---|
| `id` | unique record ID (`G001`…) used for citations |
| `category` | topic (14 categories) |
| `question` | FAQ question |
| `answer` | FAQ answer (the source of truth for the chatbot) |
| `source_url` | placeholder provenance URL |

- Records: **112** | Categories: Admissions (9), Eligibility (8), Academic Programs (10), Fees (8), Scholarships (7),
  Hostel (9), Placements (8), Library (8), Transportation (7), Laboratories (7), Campus Infrastructure (8),
  Examinations (9), Student Services (8), Contact Information (6).
- Deliberate gaps (used by out-of-dataset tests): no MBA program, no cafeteria hours, no swimming pool, no names of
  staff, no placement figures before 2025, no other campuses, no hostel fee for international students.

## `sample_dataset.json`
Eight synthetic non-FAQ records (`doc_id, topic, title, content`) that demonstrate column auto-mapping and the
"single text column" upload mode. Also synthetic.

## Limitations
Small, single-institution, English only, invented numbers. Retrieval quality on real data may differ.
