from backend.agents.fraud_risk_agent import fraud_risk_agent
from backend.agents.account_risk_agent import account_risk_agent
from backend.agents.network_risk_agent import network_risk_agent


def run_fraud_analysis(transaction_id: str) -> dict:

    print("\nStarting Financial Fraud Analysis...")

    # Agent 1: Transaction Risk
    transaction_result = fraud_risk_agent(transaction_id)

    if "error" in transaction_result:
        return {"error": transaction_result["error"]}

    sender_id = transaction_result["sender"]
    receiver_id = transaction_result["receiver"]

    # Historical cutoff for analysis
    transaction_step = transaction_result["step"]

    print(f"Analysing historical activity before step {transaction_step}...")

    # Agent 2: Sender Account Risk
    sender_result = account_risk_agent(
        sender_id,
        transaction_step
    )

    if "error" in sender_result:
        return {"error": sender_result["error"]}

    # Agent 3: Receiver Account Risk
    receiver_result = account_risk_agent(
        receiver_id,
        transaction_step
    )

    if "error" in receiver_result:
        return {"error": receiver_result["error"]}

    # Agent 4: Network Risk
    network_result = network_risk_agent(
        sender_id,
        transaction_step
    )

    if "error" in network_result:
        return {"error": network_result["error"]}

    # Consolidated risk score
    scores = [
        transaction_result["risk_score"],
        sender_result["risk_score"],
        receiver_result["risk_score"],
        network_result["network_risk_score"]
    ]

    overall_score = round(sum(scores) / len(scores))

    if overall_score >= 70:
        overall_level = "HIGH"
    elif overall_score >= 40:
        overall_level = "MEDIUM"
    else:
        overall_level = "LOW"

    return {
        "transaction_analysis": transaction_result,
        "sender_account_analysis": sender_result,
        "receiver_account_analysis": receiver_result,
        "network_analysis": network_result,
        "overall_risk_score": overall_score,
        "overall_risk_level": overall_level,
        "recommendation": (
            "Human investigation required."
            if overall_score >= 40
            else "No strong historical risk indicators detected. Continue monitoring."
        )
    }


if __name__ == "__main__":

    transaction_id = input(
        "Enter PaySim Transaction ID: "
    ).strip()

    result = run_fraud_analysis(transaction_id)

    print("\n========== CONSOLIDATED FRAUD ANALYSIS ==========")

    for section, details in result.items():

        print(f"\n{section.upper()}")

        if isinstance(details, dict):
            for key, value in details.items():
                print(f"{key}: {value}")
        else:
            print(details)