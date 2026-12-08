from backend.graph.neo4j_client import get_driver


def analyse_account(account_id: str, as_of_step: int) -> dict:

    query = """
    MATCH (a:Account {account_id: $account_id})

    CALL (a) {
        OPTIONAL MATCH (a)-[:SENT]->(t:Transaction)
        WHERE t.step < $as_of_step

        OPTIONAL MATCH (t)-[:RECEIVED]->(receiver:Account)

        RETURN
            count(DISTINCT t) AS total_sent,
            sum(CASE WHEN t.is_fraud = 1 THEN 1 ELSE 0 END)
                AS fraud_sent,
            sum(CASE WHEN t.amount >= 50000 THEN 1 ELSE 0 END)
                AS high_value_sent,
            count(DISTINCT receiver.account_id) AS sent_counterparties
    }

    CALL (a) {
        OPTIONAL MATCH (sender:Account)-[:SENT]->(t:Transaction)
            -[:RECEIVED]->(a)
        WHERE t.step < $as_of_step

        RETURN
            count(DISTINCT t) AS total_received,
            sum(CASE WHEN t.is_fraud = 1 THEN 1 ELSE 0 END)
                AS fraud_received,
            count(DISTINCT sender.account_id) AS received_counterparties
    }

    RETURN
        a.account_id AS account_id,
        total_sent,
        fraud_sent,
        high_value_sent,
        sent_counterparties,
        total_received,
        fraud_received,
        received_counterparties
    """

    with get_driver() as driver:
        with driver.session() as session:
            record = session.run(
                query,
                account_id=account_id,
                as_of_step=as_of_step
            ).single()

    if record is None:
        return {"error": "Account not found in Neo4j."}

    return dict(record)


def calculate_account_risk(data: dict) -> dict:

    score = 0
    reasons = []

    fraud_activity = (
        data["fraud_sent"] + data["fraud_received"]
    )

    total_activity = (
        data["total_sent"] + data["total_received"]
    )

    if fraud_activity >= 3:
        score += 50
        reasons.append(
            "Account is linked to multiple previous fraud-labelled transactions."
        )
    elif fraud_activity >= 1:
        score += 35
        reasons.append(
            "Account is linked to a previous fraud-labelled transaction."
        )

    if data["high_value_sent"] >= 5:
        score += 20
        reasons.append("Multiple high-value outgoing transactions detected.")
    elif data["high_value_sent"] >= 1:
        score += 10
        reasons.append("High-value outgoing transaction detected.")

    if total_activity >= 100:
        score += 15
        reasons.append("High historical transaction activity detected.")

    counterparties = (
        data["sent_counterparties"]
        + data["received_counterparties"]
    )

    if counterparties >= 50:
        score += 15
        reasons.append("Account is connected to many counterparties.")

    score = min(score, 100)

    if score >= 70:
        level = "HIGH"
    elif score >= 40:
        level = "MEDIUM"
    else:
        level = "LOW"

    if not reasons:
        reasons.append("No strong historical risk indicators detected.")

    return {
        "account_id": data["account_id"],
        "risk_score": score,
        "risk_level": level,
        "total_transactions": total_activity,
        "fraud_linked_transactions": fraud_activity,
        "high_value_transactions": data["high_value_sent"],
        "connected_accounts": counterparties,
        "reasons": reasons
    }


def account_risk_agent(account_id: str, as_of_step: int) -> dict:

    data = analyse_account(account_id, as_of_step)

    if "error" in data:
        return data

    return calculate_account_risk(data)


if __name__ == "__main__":

    account_id = input("Enter PaySim Account ID: ").strip()
    as_of_step = int(input("Enter transaction step: "))

    result = account_risk_agent(account_id, as_of_step)

    print("\n========== ACCOUNT RISK ANALYSIS ==========")

    for key, value in result.items():
        print(f"{key}: {value}")