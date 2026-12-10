import json

from ai_service import generate_answer

CONTEXT = """
E-commerce Project Documentation

1. Payment reconciliation runs every 15 minutes.

2. Customers can cancel orders before shipment.

3. Refund processing takes 3-5 business days.

4. Payment transactions are verified through
   the payment provider API.
"""

while True:
    question = input("\nQuestion: ")

    if question.lower() == "exit":
        break

    result = generate_answer(question, CONTEXT)

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ))