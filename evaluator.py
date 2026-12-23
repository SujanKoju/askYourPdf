
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

judge = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)



def evaluate_answer(question, expected, actual):

    prompt = f"""
You are a strict evaluator of a RAG system.

Your job is to determine whether the ACTUAL answer is factually
consistent with the EXPECTED answer.

Question:
{question}

Expected answer:
{expected}

Actual answer:
{actual}

Evaluation rules:
1. Numerical values must match exactly.
2. Dates, quantities, percentages and monetary amounts must match.
3. Additional claims must not contradict the expected answer.
4. Different wording is acceptable only when the meaning is equivalent.
5. If any important fact is incorrect, the verdict MUST be FAIL.
6. Never assume an incorrect number is a harmless wording difference.

Return exactly this format:

Verdict: PASS or FAIL
Reason: Brief explanation
"""

    response = judge.invoke(prompt)

    return response.content
