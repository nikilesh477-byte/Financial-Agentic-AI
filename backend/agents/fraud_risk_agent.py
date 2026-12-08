"""
Neo4j-based Fraud Risk Analysis Agent.

Analyses PaySim transactions using account relationships,
previous fraud activity, transaction amounts and risk indicators.

Risk scores are review priorities, not proof of fraud.
"""

from backend.graph.neo4j_client import get_driver
from backend.services.llm_client import generate_text

def analyse_transaction(transaction_id: str) -> dict:
    """
    Analyse a transaction using its Neo4j account relationships.
    """

    query = """
    MATCH (sender:Account)-[:SENT]->(t:Transaction {
        transaction_id: $transaction_id
    })-[:RECEIVED]->(receiver:Account)

    OPTIONAL MATCH (sender)-[:SENT]->(previous:Transaction)
    WHERE previous.step < t.step

    WITH sender, receiver, t,
         count(previous) AS sender_transaction_count,
         sum(CASE WHEN previous.is_fraud = 1
                  THEN 1 ELSE 0 END) AS sender_previous_fraud

    OPTIONAL MATCH (receiver)-[:RECEIVED]->(received:Transaction)
    WHERE received.step < t.step

    WITH sender, receiver, t,
         sender_transaction_count,
         sender_previous_fraud,
         count(received) AS receiver_transaction_count,
         sum(CASE WHEN received.is_fraud = 1
                  THEN 1 ELSE 0 END) AS receiver_previous_fraud

    RETURN
        t.transaction_id AS transaction_id,
        t.amount AS amount,
        t.type AS transaction_type,
        t.step AS step,
        t.is_flagged_fraud AS flagged,
        sender.account_id AS sender,
        receiver.account_id AS receiver,
        sender_transaction_count,
        sender_previous_fraud,
        receiver_transaction_count,
        receiver_previous_fraud
    """

    with get_driver() as driver:
        with driver.session() as session:
            record = session.run(
                query,
                transaction_id=str(transaction_id)
            ).single()

    if record is None:
        return {
            "error": "Transaction not found in Neo4j."
        }

    return dict(record)


def calculate_risk(data: dict) -> dict:
    """
    Calculate an explainable risk score from 0 to 100.

    Does not use the current transaction's fraud label
    as an input to its own risk score.
    """

    score = 0
    reasons = []

    amount = data["amount"]
    transaction_type = data["transaction_type"]

    sender_fraud = data["sender_previous_fraud"]
    receiver_fraud = data["receiver_previous_fraud"]

    sender_count = data["sender_transaction_count"]
    receiver_count = data["receiver_transaction_count"]

    # Previous fraud activity from sender
    if sender_fraud > 0:
        score += 25
        reasons.append("Sender has previous fraud-linked transactions.")

    # Previous fraud activity from receiver
    if receiver_fraud > 0:
        score += 25
        reasons.append("Receiver has previous fraud-linked transactions.")

    # Unusual transaction amount heuristic
    if amount >= 100000:
        score += 20
        reasons.append("Very high transaction amount.")

    elif amount >= 50000:
        score += 10
        reasons.append("High transaction amount.")

    # Transaction type heuristic
    if transaction_type in ["TRANSFER", "CASH_OUT"]:
        score += 10
        reasons.append("Transaction type selected for additional review.")

    # Sparse account history
    if sender_count == 0:
        score += 5
        reasons.append("No earlier sender transactions found in imported data.")

    if receiver_count == 0:
        score += 5
        reasons.append("No earlier receiver transactions found in imported data.")

    # Explicit simulator flag, used as an indicator for review
    if data["flagged"] == 1:
        score += 15
        reasons.append("PaySim simulator flagged this transaction.")

    score = min(score, 100)

    if score >= 70:
        level = "HIGH"
    elif score >= 40:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "transaction_id": data["transaction_id"],
        "step": data["step"],
        "risk_score": score,
        "risk_level": level,
        "amount": amount,
        "transaction_type": transaction_type,
        "sender": data["sender"],
        "receiver": data["receiver"],
        "reasons": reasons,
        "message": (
            "Potentially suspicious. Requires human review."
            if score >= 40
            else "No strong risk indicators detected."
        )
    }


def fraud_risk_agent(transaction_id: str) -> dict:
    """
    Main entry point for the Fraud Risk Agent.
    """

    data = analyse_transaction(transaction_id)

    if "error" in data:
        return data

    return calculate_risk(data)

def explain_risk_with_llm(result: dict) -> str:
    """
    Generate a natural-language explanation of the risk analysis.
    """

    prompt = f"""
    You are a financial fraud risk analysis assistant.

    Analyse the following transaction risk assessment.

    Transaction details:
    {result}

    Explain:
    1. Why this transaction received this risk score.
    2. What the identified risk indicators mean.
    3. Whether further investigation is recommended.
    4. What additional information an investigator should examine.

    Important rules:
    - Do not claim that the transaction is confirmed fraud.
    - Explain that the risk score is heuristic.
    - Use simple professional financial language.
    - Keep the explanation concise.
    """

    return generate_text(
        prompt,
        system_instruction=(
            "You are a responsible financial fraud risk analyst. "
            "Never treat a risk score as proof of fraud."
        )
    )
if __name__ == "__main__":

    transaction_id = input("Enter PaySim transaction ID: ")

    result = fraud_risk_agent(transaction_id)

    print("\n========== FRAUD RISK ANALYSIS ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

    if "error" not in result:

        print("\n========== AI FRAUD EXPLANATION ==========")

        try:
            explanation = explain_risk_with_llm(result)
            print(explanation)

        except Exception as exc:
            print(f"LLM explanation unavailable: {exc}")