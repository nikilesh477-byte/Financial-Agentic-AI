from backend.graph.neo4j_client import get_driver


BATCH_SIZE = 1000


def create_graph_constraints(driver):
    queries = [
        """
        CREATE CONSTRAINT transaction_type_name IF NOT EXISTS
        FOR (n:TransactionType)
        REQUIRE n.name IS UNIQUE
        """,
        """
        CREATE CONSTRAINT timestep_value IF NOT EXISTS
        FOR (n:TimeStep)
        REQUIRE n.step IS UNIQUE
        """,
        """
        CREATE CONSTRAINT fraud_status_value IF NOT EXISTS
        FOR (n:FraudStatus)
        REQUIRE n.value IS UNIQUE
        """,
        """
        CREATE CONSTRAINT flag_status_value IF NOT EXISTS
        FOR (n:FlagStatus)
        REQUIRE n.value IS UNIQUE
        """
    ]

    with driver.session() as session:
        for query in queries:
            session.run(query).consume()

    print("Graph constraints created.")


def enrich_batch(tx, transactions):
    query = """
    UNWIND $rows AS row

    MATCH (t:Transaction {
        transaction_id: row.transaction_id
    })

    MERGE (type:TransactionType {name: row.type})
    MERGE (time:TimeStep {step: row.step})
    MERGE (fraud:FraudStatus {value: row.is_fraud})
    MERGE (flag:FlagStatus {value: row.is_flagged_fraud})

    MERGE (t)-[:HAS_TYPE]->(type)
    MERGE (t)-[:OCCURRED_AT]->(time)
    MERGE (t)-[:HAS_FRAUD_STATUS]->(fraud)
    MERGE (t)-[:HAS_FLAG_STATUS]->(flag)

    WITH t, row

    MATCH (sender:Account)-[:SENT]->(t)
    MATCH (t)-[:RECEIVED]->(receiver:Account)

    MERGE (sender)-[:TRANSFERRED_TO {
        transaction_id: row.transaction_id
    }]->(receiver)
    """

    tx.run(query, rows=transactions).consume()


def enrich_graph():
    driver = get_driver()

    try:
        driver.verify_connectivity()
        create_graph_constraints(driver)

        with driver.session() as session:

            result = session.run(
                """
                MATCH (t:Transaction)
                RETURN count(t) AS total
                """
            ).single()

            total = result["total"]

            print(f"Transactions available: {total:,}")

            for start in range(0, total, BATCH_SIZE):

                records = session.run(
                    """
                    MATCH (t:Transaction)
                    RETURN
                        t.transaction_id AS transaction_id,
                        t.type AS type,
                        t.step AS step,
                        t.is_fraud AS is_fraud,
                        t.is_flagged_fraud AS is_flagged_fraud
                    ORDER BY toInteger(t.transaction_id)
                    SKIP $start
                    LIMIT $batch_size
                    """,
                    start=start,
                    batch_size=BATCH_SIZE
                )

                batch = [dict(record) for record in records]

                session.execute_write(enrich_batch, batch)

                print(
                    f"Enriched {min(start + len(batch), total):,}/{total:,}"
                )

        print("\nGRAPH ENRICHMENT COMPLETED SUCCESSFULLY.")

    finally:
        driver.close()


if __name__ == "__main__":
    enrich_graph()