
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableParallel, RunnableLambda

from schemas import QueryClassification, ChatbotResponse
from prompts import (
    classification_prompt,
    programming_prompt,
    math_prompt,
    general_prompt,
    summary_prompt,
    keywords_prompt,
    final_structuring_prompt,
)

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile")
parser = StrOutputParser()

classifier_model = model.with_structured_output(QueryClassification)
structured_final_model = model.with_structured_output(ChatbotResponse)

classification_chain = classification_prompt | classifier_model


def classify(input_dict: dict) -> dict:
    query = input_dict["query"]
    classification = classification_chain.invoke({"query": query})
    return {"query": query, "category": classification.category}


classify_step = RunnableLambda(classify)


programming_chain = programming_prompt | model | parser
math_chain = math_prompt | model | parser
general_chain = general_prompt | model | parser

branch_chain = RunnableBranch(
    (lambda x: x["category"] == "programming", programming_chain),
    (lambda x: x["category"] == "mathematics", math_chain),
    (lambda x: x["category"] == "general", general_chain),
    general_chain, 
)


def route_answer(input_dict: dict) -> dict:
    answer = branch_chain.invoke({"query": input_dict["query"]})
    return {
        "query": input_dict["query"],
        "category": input_dict["category"],
        "answer": answer,
    }


route_step = RunnableLambda(route_answer)

parallel_step = RunnableParallel(
    {
        "query": lambda x: x["query"],
        "category": lambda x: x["category"],
        "answer": lambda x: x["answer"],
        "summary": (lambda x: {"answer": x["answer"]}) | summary_prompt | model | parser,
        "keywords": (lambda x: {"answer": x["answer"]}) | keywords_prompt | model | parser,
    }
)

final_structuring_chain = final_structuring_prompt | structured_final_model


def finalize(input_dict: dict) -> ChatbotResponse:
    return final_structuring_chain.invoke(input_dict)


finalize_step = RunnableLambda(finalize)

full_chain = classify_step | route_step | parallel_step | finalize_step


def run_chatbot(query: str) -> ChatbotResponse:
    """Run the full pipeline for a single user query and return a
    ChatbotResponse (Pydantic model)."""
    return full_chain.invoke({"query": query})


if __name__ == "__main__":
   
    test_query = "What is a Python list comprehension?"
    result = run_chatbot(test_query)
    print(result)
    full_chain.get_graph().print_ascii()
