import os

from dotenv import load_dotenv
from google import genai



def generate_analyst_summary(prompt):
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return {
            "success": False,
            "message": (
                "AI service configuration is missing. "
                "Please contact the system administrator."
            )
        }

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
        )


        return {
            "success": True,
            "message": response.text
        }

    except Exception as error:
        print(f"Gemini API Error: {error}")

        return {
            "success": False,
            "message": (
                "The AI analyst service is temporarily unavailable. "
                "or its usage limit has been reached. "
                "Please try again later."
            )
        }

def build_analyst_prompt(alert, retrieved_context):

    context_text = ""

    for result in retrieved_context:
        # Ignore weak retrieval results
        if result["similarity"] >= 0.40:
            context_text += f"""
AML Guidance:
{result["chunk"]}

Similarity Score: {result["similarity"]:.2f}
"""

    prompt = f"""
You are an AI assistant supporting a Fraud and AML analyst.

Fraud Detection Result:
- Fraud Probability: {alert['risk_score']}%
- Risk Level: {alert['risk_level']}
- Transaction Amount: {alert['transaction_amount']}
- Requires Review: {alert['requires_review']}

Retrieved AML Guidance:
{context_text}

Instructions:
1. Write a concise, professional assessment for a Fraud/AML analyst.
2. Use ONLY the fraud detection result and the retrieved AML guidance provided above.
3. Do NOT introduce examples, scenarios, typologies, or facts that are not explicitly provided.
4. Do NOT infer why the transaction amount is 0.0.
5. Do NOT claim that the transaction itself has any AML red flag unless that fact is explicitly present in the transaction data.
6. Treat retrieved AML guidance as contextual reference information, not evidence about this transaction.
7. Do NOT conclude that fraud or money laundering occurred.
8. If information is unavailable, state that additional transaction or customer context is required.
9. Recommend manual review when the alert requires review.
10. Keep the response brief and avoid repeating the fraud probability, risk level, or transaction amount already displayed in the dashboard.

Return the response in Markdown using exactly these two section headings:

### AML Context

Write no more than 2 short sentences.
Summarize only the most relevant retrieved AML guidance.
Do not repeat the fraud probability, risk level, transaction amount, or alert status.
Do not infer or claim that an AML red flag is present.

### Recommended Action

Write no more than 2 short sentences.
Give the analyst a practical next step.
Recommend manual review when required and mention any additional customer
or transaction context that should be checked.

Do not format the section headings as bullet points or numbered items.
Keep the entire response concise and avoid repeating information already
shown in the dashboard.
"""

    return prompt