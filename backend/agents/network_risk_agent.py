from backend.graph.neo4j_client import get_driver


def analyse_network(account_id: str, as_of_step: int) -> dict:

    query = """
    MATCH (a:Account {account_id: $account_id})

    CALL (a) {
        OPTIONAL MATCH (a)-[:SENT]->(t:Transaction)
            -[:RECEIVED]->(receiver:Account)
        WHERE t.step < $as_of_step

        RETURN
            count(DISTINCT t) AS total_sent,
            sum(CASE WHEN t.is_fraud = 1 THEN 1 ELSE 0 END)
                AS fraud_sent,
            collect(DISTINCT receiver.account_id) AS receivers
    }

    CALL (a) {
        OPTIONAL MATCH (sender:Account)-[:SENT]->(t:Transaction)
            -[:RECEIVED]->(a)
        WHERE t.step < $as_of_step

        RETURN
            count(DISTINCT t) AS total_received,
            sum(CASE WHEN t.is_fraud = 1 THEN 1 ELSE 0 END)
                AS fraud_received,
            collect(DISTINCT sender.account_id) AS senders
    }

    RETURN
        a.account_id AS account_id,
        total_sent,
        fraud_sent,
        total_received,
        fraud_received,
        receivers,
        senders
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


def calculate_network_risk(data: dict) -> dict:

    score = 0
    reasons = []

    fraud_count = (
        data["fraud_sent"] + data["fraud_received"]
    )

    total_transactions = (
        data["total_sent"] + data["total_received"]
    )

    connected_accounts = set(
        data["receivers"] + data["senders"]
    )

    connected_accounts.discard(data["account_id"])

    if fraud_count >= 3:
        score += 50
        reasons.append(
            "Multiple previous fraud-labelled transactions detected."
        )

    elif fraud_count >= 1:
        score += 35
        reasons.append(
            "Previous fraud-labelled transaction activity detected."
        )

    if total_transactions >= 20:
        score += 20
        reasons.append("High historical transaction volume detected.")

    if len(connected_accounts) >= 20:
        score += 20
        reasons.append("Account has connections to many other accounts.")

    score = min(score, 100)

    if score >= 70:
        level = "HIGH"
    elif score >= 40:
        level = "MEDIUM"
    else:
        level = "LOW"

    if not reasons:
        reasons.append(
            "No strong historical network risk indicators detected."
        )

    return {
        "account_id": data["account_id"],
        "network_risk_score": score,
        "network_risk_level": level,
        "total_transactions": total_transactions,
        "fraud_linked_transactions": fraud_count,
        "connected_account_count": len(connected_accounts),
        "connected_accounts": list(connected_accounts)[:20],
        "reasons": reasons
    }


def network_risk_agent(account_id: str, as_of_step: int) -> dict:

    data = analyse_network(account_id, as_of_step)

    if "error" in data:
        return data

    return calculate_network_risk(data)


if __name__ == "__main__":

    account_id = input("Enter PaySim Account ID: ").strip()
    as_of_step = int(input("Enter transaction step: "))

    result = network_risk_agent(account_id, as_of_step)

    print("\n========== NETWORK RISK ANALYSIS ==========")

    for key, value in result.items():
        print(f"{key}: {value}")