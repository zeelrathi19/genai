# GenAI Job Lead Extractor — Structured Output with LangChain & Ollama

A local LLM pipeline that parses raw, unstructured job posting text and extracts structured fields (company, role, location, skills, salary, GenAI flag) using LangChain's structured output feature with Pydantic validation — no API keys, fully offline.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-Ollama-green)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-red)
![Ollama](https://img.shields.io/badge/Ollama-llama3%20%7C%20qwen2.5-orange)

---

## Overview

Job postings are written in free-form natural language — inconsistent formatting, missing fields, and varied terminology make them hard to process programmatically. This project uses a local LLM (via Ollama) with a Pydantic schema to reliably convert raw job descriptions into structured JSON, ready for downstream filtering, storage, or analysis.

**Input:** Raw job posting paragraph  
**Output:** Structured JSON with typed, validated fields

```
"Exciting opportunity at Zomato in Gurgaon. Looking for a Senior AI Engineer
 with 4+ years in Python, PyTorch, and RAG pipelines. Pay not disclosed."

                            ↓  LLM + Pydantic

{
  "company_name": "Zomato",
  "role_title": "Senior AI Engineer",
  "location": "Gurgaon",
  "required_skills": ["Python", "PyTorch", "LangChain"],
  "salary_range": "Not Disclosed",
  "is_gen_ai_focused": true
}
```

---

## What's Inside (`file.ipynb`)

The notebook is structured as 3 progressive implementations:

### Step 1 — Basic Structured Extraction
Define a `JobLead` Pydantic schema and bind it to the LLM using `llm.with_structured_output()`. The LLM is forced to return JSON that matches the schema exactly.

```python
class JobLead(BaseModel):
    company_name: str
    role_title: str
    location: str
    required_skills: List[str]
    salary_range: Optional[str]
    is_gen_ai_focused: bool   # True if text mentions LLMs, RAG, GenAI, etc.
```

**Model used:** `llama3:latest` via Ollama

---

### Step 2 — Few-Shot Prompting for Edge Cases
Wraps the extraction in a `ChatPromptTemplate` with 2 few-shot examples to handle tricky cases:
- Skills embedded in job titles (e.g., "Python Developer" → extract "Python")
- GenAI detection (LangChain, RAG, vector DBs, GPT → `is_gen_ai_focused: true`)
- Missing salary → `"Not Disclosed"`

**Model used:** `qwen2.5:7b` via Ollama

**Test cases run:**
| Input | Company | Skills | GenAI | Salary |
|-------|---------|--------|-------|--------|
| Google ML Engineer, Bangalore | Google | Python, TensorFlow | False | Not Disclosed |
| Microsoft LangChain dev, remote, 15-25 LPA | Microsoft | LangChain | True | 15-25 LPA |
| Swiggy Data Scientist, Mumbai | Swiggy | [] | False | Not Disclosed |

---

### Step 3 — Pydantic Validators for Data Cleaning
Adds `@field_validator` methods that automatically clean and normalize LLM output:

| Validator | What it does |
|-----------|-------------|
| `standardize_company_name` | Title-cases company names (`INFOSYS` → `Infosys`) |
| `duplicate_skills` | Deduplicates and sorts skills (`["python", "Python", "PYTHON"]` → `["Python"]`) |
| `validate_location` | Normalizes generic locations (`"remote"`, `"anywhere"` → `"Remote/Unspecified"`) |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM Runtime | Ollama (local, offline) |
| LLM Models | `llama3:latest`, `qwen2.5:7b` |
| LLM Framework | LangChain (`langchain_ollama`, `langchain_core`) |
| Schema & Validation | Pydantic v2 |
| Notebook | Jupyter |

---

## Getting Started

### Prerequisites

1. Install [Ollama](https://ollama.com) and pull the models:
```bash
ollama pull llama3
ollama pull qwen2.5:7b
```

2. Install Python dependencies:
```bash
pip install langchain langchain-ollama pydantic
```

### Run

Open `file.ipynb` in Jupyter and run all cells top to bottom. Ollama must be running locally (`ollama serve`).

```bash
jupyter notebook file.ipynb
```

---

## Key Concept — `with_structured_output()`

LangChain's `.with_structured_output(Schema)` forces the LLM to respond in JSON that conforms to the Pydantic model. This eliminates the need for manual parsing or regex and ensures type safety:

```python
llm = ChatOllama(model="qwen2.5:7b", temperature=0)
structured_llm = llm.with_structured_output(JobLead)
result = structured_llm.invoke("Google is hiring ML Engineers in Bangalore...")
# result is a JobLead object, not a string
print(result.company_name)  # "Google"
print(result.is_gen_ai_focused)  # False
```

---

## Use Cases

- **Job board scrapers** — parse raw listings into a database
- **Personalized job alerts** — filter by GenAI focus, location, or skill match
- **Resume-job matching** — structured skills from postings vs. structured skills from resume
- **Salary analytics** — aggregate disclosed salaries by role or company

---

## License

MIT License
