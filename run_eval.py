
import os
from pathlib import Path
from dotenv import load_dotenv

from rag_engine import create_rag_chain
from eval_dataset import evaluation_dataset
from evaluator import (
    evaluate_answer,
    evaluate_faithfulness,
    evaluate_relevancy,
    evaluate_context_precision,
    evaluate_context_recall
)


# ============================================================
# 1. ENVIRONMENT CONFIGURATION
# ============================================================

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OpenAI API key not found!")


# ============================================================
# 2. PDF CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "askyourpdf_eval_employee_handbook.pdf"


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def is_passed(evaluation):
    """
    Extract the PASS/FAIL verdict from the LLM judge response.
    """

    for line in evaluation.splitlines():

        if line.strip().startswith("Verdict:"):
            verdict = line.split(":", 1)[1].strip().upper()

            if verdict in ("PASS", "FAIL"):
                return verdict == "PASS"

    raise ValueError(f"Invalid evaluator response: {evaluation}")


def calculate_score(passed, total):
    """
    Calculate the percentage of successfully passed tests.
    """

    return (passed / total) * 100 if total else 0


# ============================================================
# 4. EVALUATION RUNNER
# ============================================================

def run_evaluation():

    # --------------------------------------------------------
    # Initialize the shared RAG engine
    # --------------------------------------------------------

    qa = create_rag_chain(str(PDF_PATH))

    print("\nRAG engine initialized successfully!")


    # --------------------------------------------------------
    # Initialize evaluation counters
    # --------------------------------------------------------

    correctness_passed = 0
    correctness_failed = 0

    faithfulness_passed = 0
    faithfulness_failed = 0

    relevancy_passed = 0
    relevancy_failed = 0

    context_precision_total = 0.

    context_precision_total = 0.0
    context_recall_total = 0.0

    # --------------------------------------------------------
    # Execute every question in the golden dataset
    # --------------------------------------------------------

    for test in evaluation_dataset:

        question = test["question"]
        expected_answer = test["expected"]

        print("\n" + "=" * 60)
        print(f"Test ID: {test['id']}")
        print(f"Question: {question}")


        # ----------------------------------------------------
        # A. Generate answer using the RAG engine
        # ----------------------------------------------------

        result = qa.invoke({
            "question": question,
            "chat_history": []
        })

        actual_answer = result["answer"]

        print(f"\nExpected: {expected_answer}")
        print(f"Actual: {actual_answer}")


        # ----------------------------------------------------
        # B. Extract retrieved context
        # ----------------------------------------------------
        # Combine all retrieved document chunks into one string
        # for faithfulness evaluation.

        # Extract individual retrieved chunks
        chunks = [
            doc.page_content
            for doc in result["source_documents"]
        ]

        # Combine chunks for faithfulness evaluation
        context = "\n\n".join(chunks)


        # ----------------------------------------------------
        # C. ANSWER CORRECTNESS
        # ----------------------------------------------------
        # Does the actual answer match the expected answer?
        # Checks factual accuracy and completeness.

        correctness = evaluate_answer(
            question=question,
            expected=expected_answer,
            actual=actual_answer
        )

        print(f"\nAnswer Correctness:\n{correctness}")

        if is_passed(correctness):
            correctness_passed += 1
        else:
            correctness_failed += 1


        # ----------------------------------------------------
        # D. FAITHFULNESS
        # ----------------------------------------------------
        # Are the claims in the actual answer supported
        # by the retrieved document context?

        faithfulness = evaluate_faithfulness(
            question=question,
            context=context,
            actual=actual_answer
        )

        print(f"\nFaithfulness:\n{faithfulness}")

        if is_passed(faithfulness):
            faithfulness_passed += 1
        else:
            faithfulness_failed += 1


        # ----------------------------------------------------
        # E. ANSWER RELEVANCY
        # ----------------------------------------------------
        # Does the actual answer directly address
        # the user's question?

        relevancy = evaluate_relevancy(
            question=question,
            actual=actual_answer
        )

        print(f"\nAnswer Relevancy:\n{relevancy}")

        if is_passed(relevancy):
            relevancy_passed += 1
        else:
            relevancy_failed += 1

        context_precision = evaluate_context_precision(
                question=question,
                chunks=chunks
)

        print(f"\nContext Precision: {context_precision:.2%}")

        context_precision_total += context_precision

        # ----------------------------------------------------
        # G. CONTEXT RECALL
        # ----------------------------------------------------
        # How much of the required information is supported
        # by the retrieved context?

        context_recall = evaluate_context_recall(
            question=question,
            expected=expected_answer,
            context=context
        )

        print(f"\nContext Recall: {context_recall:.2%}")

        context_recall_total += context_recall


    # ========================================================
    # 5. CALCULATE FINAL SCORES
    # ========================================================

    total = len(evaluation_dataset)

    correctness_score = calculate_score(
        correctness_passed, total
    )

    faithfulness_score = calculate_score(
        faithfulness_passed, total
    )

    relevancy_score = calculate_score(
        relevancy_passed, total
    )

    context_precision_score = (
        context_precision_total / total
        if total else 0.0
    )

    context_recall_score = (
        context_recall_total / total
        if total else 0.0
    )

    # ========================================================
    # 6. GENERATE FINAL EVALUATION REPORT
    # ========================================================

    print("\n" + "=" * 60)
    print("FINAL RAG EVALUATION REPORT")
    print("=" * 60)

    print(f"Total Questions: {total}")


    print("\n--- ANSWER CORRECTNESS ---")
    print(f"Passed: {correctness_passed}")
    print(f"Failed: {correctness_failed}")
    print(f"Score: {correctness_score:.2f}%")

    print("=" * 60)

    print("\n--- FAITHFULNESS ---")
    print(f"Passed: {faithfulness_passed}")
    print(f"Failed: {faithfulness_failed}")
    print(f"Score: {faithfulness_score:.2f}%")

    print("=" * 60)

    print("\n--- ANSWER RELEVANCY ---")
    print(f"Passed: {relevancy_passed}")
    print(f"Failed: {relevancy_failed}")
    print(f"Score: {relevancy_score:.2f}%")

    print("=" * 60)
    print("\n--- CONTEXT PRECISION ---")
    print(f"Score: {context_precision_score:.2%}")

    print("=" * 60)
    print("\n--- CONTEXT RECALL ---")
    print(f"Score: {context_recall_score:.2%}")


# ============================================================
# 7. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_evaluation()
