
import os
from pathlib import Path
from dotenv import load_dotenv

from rag_engine import create_rag_chain
from eval_dataset import evaluation_dataset
from evaluator import evaluate_answer


# Load API key
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OpenAI API key not found!")


# Initialize RAG engine
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "askyourpdf_eval_employee_handbook.pdf"

qa = create_rag_chain(str(PDF_PATH))

print("\nRAG engine initialized successfully!")


# Evaluation counters
passed = 0
failed = 0


# Run evaluation
for test in evaluation_dataset:

    print("\n" + "=" * 60)
    print(f"Test ID: {test['id']}")
    print(f"Question: {test['question']}")

    # Generate answer using RAG
    result = qa.invoke({
        "question": test["question"],
        "chat_history": []
    })

    actual_answer = result["answer"]

    print(f"\nExpected: {test['expected']}")
    print(f"Actual: {actual_answer}")

    # Evaluate answer using LLM judge
    evaluation = evaluate_answer(
        question=test["question"],
        expected=test["expected"],
        actual=actual_answer
    )

    print(f"\nEvaluation:\n{evaluation}")

    # Count results
    if "Verdict: PASS" in evaluation:
        passed += 1
    else:
        failed += 1


# Final report
total = passed + failed
accuracy = (passed / total) * 100 if total else 0

print("\n" + "=" * 60)
print("FINAL RAG EVALUATION REPORT")
print("=" * 60)

print(f"Total Questions: {total}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")
print(f"Answer Correctness: {accuracy:.2f}%")

print("=" * 60)
