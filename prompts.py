
from langchain_core.prompts import PromptTemplate

classification_prompt = PromptTemplate(
    template="""
Classify the following user query into exactly one category:

- "programming": questions about code, software, frameworks, debugging, algorithms
- "mathematics": questions about math, calculations, equations, proofs, statistics
- "general": anything that does not clearly fit the two categories above

Query: {query}
""",
    input_variables=["query"],
)

programming_prompt = PromptTemplate(
    template="""
You are a Programming Assistant. Answer the following programming-related
question clearly and correctly, including short code examples where helpful.

Question: {query}
""",
    input_variables=["query"],
)

math_prompt = PromptTemplate(
    template="""
You are a Math Tutor. Answer the following mathematics question step by
step, showing your reasoning clearly before giving the final result.

Question: {query}
""",
    input_variables=["query"],
)

general_prompt = PromptTemplate(
    template="""
You are a helpful General Assistant. Answer the following question clearly
and concisely.

Question: {query}
""",
    input_variables=["query"],
)

summary_prompt = PromptTemplate(
    template="""
Summarize the following answer in 1-2 short sentences.

Answer: {answer}
""",
    input_variables=["answer"],
)

keywords_prompt = PromptTemplate(
    template="""
Extract 3 to 6 short keywords from the following answer. Return them as a
comma separated list, with no extra commentary.

Answer: {answer}
""",
    input_variables=["answer"],
)


final_structuring_prompt = PromptTemplate(
    template="""
You are compiling a final structured chatbot response from the pieces below.

Original query: {query}
Category: {category}
Answer: {answer}
Draft summary: {summary}
Draft keywords: {keywords}

Keep the answer as given. Refine the summary and keywords only if needed for
clarity, and assign a confidence score between 0 and 1 that reflects how
directly and correctly the answer addresses the original query.
""",
    input_variables=["query", "category", "answer", "summary", "keywords"],
)
