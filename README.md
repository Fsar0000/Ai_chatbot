# Multi-Domain LangChain Chatbot (RunnableBranch + RunnableParallel)

A Streamlit chatbot built with the latest LangChain runnable APIs. It
classifies each question, routes it to a domain-specific pipeline with
`RunnableBranch`, generates a summary and keywords in parallel with
`RunnableParallel`, and returns a validated response using a Pydantic
schema.

## Features

- **Chat interface** built with Streamlit (`st.chat_message`, `st.chat_input`),
  chat history sidebar, and a **Clear Chat** button.
- **RunnableBranch** routes each query to one of three pipelines:
  - Programming Assistant
  - Math Tutor
  - General Assistant
- **RunnableParallel** generates a short **summary** and a list of
  **keywords** from the answer at the same time.
- **Pydantic Structured Output** (`ChatbotResponse`) — every response is
  validated against a schema with `answer`, `summary`, `category`,
  `keywords`, and `confidence` fields, shown in an expandable panel in the UI.
- Prompts are built with `PromptTemplate` (`prompts.py`) — no prompts are
  written directly inside `.invoke()`.
- Uses `ChatGroq` (`llama-3.3-70b-versatile`) as the LLM, with the key read
  from a `.env` file.

## RunnableBranch Implementation

`chatbot.py` first classifies the incoming query into `programming`,
`mathematics`, or `general` using a structured-output classifier
(`QueryClassification`). That category is then used as the condition in a
`RunnableBranch`, which selects the matching prompt → model → parser chain:

```python
branch_chain = RunnableBranch(
    (lambda x: x["category"] == "programming", programming_chain),
    (lambda x: x["category"] == "mathematics", math_chain),
    (lambda x: x["category"] == "general", general_chain),
    general_chain,  # default fallback
)
```

## RunnableParallel Implementation

Once the branch produces the main `answer`, a `RunnableParallel` runs two
additional prompts concurrently — one to summarize the answer, one to
extract keywords — while passing through the original `query`, `category`,
and `answer`:

```python
parallel_step = RunnableParallel(
    {
        "query": lambda x: x["query"],
        "category": lambda x: x["category"],
        "answer": lambda x: x["answer"],
        "summary": (lambda x: {"answer": x["answer"]}) | summary_prompt | model | parser,
        "keywords": (lambda x: {"answer": x["answer"]}) | keywords_prompt | model | parser,
    }
)
```

## Pydantic Structured Output Implementation

The final step compiles everything into a `ChatbotResponse` Pydantic model
using `model.with_structured_output(ChatbotResponse)`, so the LLM's output
is guaranteed to match the schema (including a `confidence` score) before
it's returned to the UI:

```python
class ChatbotResponse(BaseModel):
    answer: str
    summary: str
    category: Literal["programming", "mathematics", "general"]
    keywords: List[str]
    confidence: float = Field(gt=0, le=1)
```

## Project Structure

```
project/
│
├── app.py            # Streamlit UI
├── chatbot.py         # RunnableBranch + RunnableParallel + structured output pipeline
├── prompts.py         # All PromptTemplate definitions
├── schemas.py          # Pydantic schemas
├── requirements.txt
├── .env.example
├── README.md
└── assets/
```

## Installation

1. Clone the repository and move into it:
   ```bash
   git clone <your-repo-url>
   cd project
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your Groq API key:
   ```bash
   cp .env.example .env
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Notes

- `.env`, API keys, and other credentials are **not** included in this
  repository.
- The pipeline can be tested directly from the command line with
  `python chatbot.py`, which also prints an ASCII view of the runnable
  graph.
