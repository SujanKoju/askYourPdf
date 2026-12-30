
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



def evaluate_faithfulness(question, context, actual):

    prompt = f"""
You are a strict faithfulness evaluator for a RAG system.

Question:
{question}

Retrieved Context:
{context}

Actual Answer:
{actual}

Evaluation rules:
1. Every factual claim in the answer must be supported
   by the retrieved context.
2. Do not use external knowledge.
3. Different wording is acceptable if the meaning
   is supported by the context.
4. If any factual claim is unsupported or contradicts
   the context, return FAIL.
5. Every essential fact in the expected answer must
   be present in the actual answer.
6. Missing important conditions, restrictions or
   qualifications must result in FAIL.
7. An answer that is partially correct but incomplete
   must result in FAIL.

Return exactly this format:

Verdict: PASS or FAIL
Reason: Brief explanation
"""

    response = judge.invoke(prompt)

    return response.content



def evaluate_relevancy(question, actual):

    prompt = f"""
You are a strict answer relevancy evaluator for a RAG system.

Question:
{question}

Actual Answer:
{actual}

Evaluation rules:
1. The answer must directly address the question.
2. The answer must address all parts of the question.
3. Unrelated information must not dominate the answer.
4. Do not evaluate factual accuracy or faithfulness.
5. Return FAIL if the answer is irrelevant or evasive.

Return exactly this format:

Verdict: PASS or FAIL
Reason: Brief explanation
"""

    response = judge.invoke(prompt)

    return response.content




def evaluate_chunk_relevance(question, chunk):
    """
    Determine whether a retrieved chunk contains
    information useful for answering the question.
    """

    prompt = f"""
You are a strict retrieval relevance evaluator
for a RAG system.

Question:
{question}

Retrieved Chunk:
{chunk}

Evaluation rules:
1. Determine whether the chunk contains information
   useful for answering the question.
2. A chunk does not need to answer the entire question.
3. Information about a similar topic alone is not enough.
4. Return FAIL if the chunk provides no useful information
   for answering the question.

Return exactly this format:

Verdict: PASS or FAIL
Reason: Brief explanation
"""

    response = judge.invoke(prompt)

    return response.content



def evaluate_context_precision(question, chunks):
    """
    Calculate the proportion of retrieved chunks
    that are relevant to the question.
    """

    if not chunks:
        return 0.0

    relevant_chunks = 0

    for index, chunk in enumerate(chunks, start=1):

        evaluation = evaluate_chunk_relevance(
            question=question,
            chunk=chunk
        )

        print(f"\nChunk {index} Evaluation:\n{evaluation}")

        # Extract and validate the judge's verdict.
        verdict = next(
            (
                line.split(":", 1)[1].strip().upper()
                for line in evaluation.splitlines()
                if line.strip().startswith("Verdict:")
            ),
            None
        )

        if verdict not in ("PASS", "FAIL"):
            raise ValueError(
                f"Invalid evaluator response: {evaluation}"
            )

        if verdict == "PASS":
            relevant_chunks += 1

    return relevant_chunks / len(chunks)



def evaluate_context_recall(question, expected, context):
    """
    Calculate the proportion of essential facts
    supported by the retrieved context.

    Returns:
        float: Recall score between 0.0 and 1.0.
    """

    prompt = f"""
You are a strict context recall evaluator for a RAG system.

Question:
{question}

Expected Answer:
{expected}

Retrieved Context:
{context}

Evaluation rules:
1. Break the expected answer into essential factual claims.
2. Check each claim against the retrieved context.
3. A claim is supported only if sufficient evidence exists.
4. Numerical values, dates and conditions must match.
5. Do not use external knowledge.
6. Different wording is acceptable if meaning matches.
7. Do not count duplicate facts.

Return exactly this format:

Total Facts: <number>
Supported Facts: <number>
Reason: Brief explanation of supported and missing facts.
"""

    response = judge.invoke(prompt)
    evaluation = response.content

    print(f"\nContext Recall Evaluation:\n{evaluation}")

    # Extract factual claim counts from the judge response.
    total_facts = None
    supported_facts = None

    for line in evaluation.splitlines():

        line = line.strip()

        if line.startswith("Total Facts:"):
            total_facts = int(
                line.split(":", 1)[1].strip()
            )

        elif line.startswith("Supported Facts:"):
            supported_facts = int(
                line.split(":", 1)[1].strip()
            )

    # Validate the judge response.
    if (
        total_facts is None
        or supported_facts is None
        or total_facts <= 0
        or not 0 <= supported_facts <= total_facts
    ):
        raise ValueError(
            f"Invalid recall evaluation: {evaluation}"
        )

    return supported_facts / total_facts
