import csv
import random
from pathlib import Path

from backend.graph.neo4j_client import get_driver


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "paysim.csv"

LEGITIMATE_SAMPLE_SIZE = 25000
BATCH_SIZE = 1000
RANDOM_SEED = 42


def prepare_dataset():
    rng = random.Random(RANDOM_SEED)

    fraud_transactions = []
    legitimate_sample = []

    fraud_count = 0
    legitimate_count = 0

    print("Reading PaySim dataset...")

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        required_columns = {
            "step", "type", "amount", "nameOrig",
            "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest",
            "newbalanceDest", "isFraud", "isFlaggedFraud"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("PaySim CSV is missing required columns.")

        for row_number, row in enumerate(reader, start=1):

            transaction = {
                "transaction_id": str(row_number),
                "step": int(row["step"]),
                "type": row["type"],
                "amount": float(row["amount"]),
                "sender": row["nameOrig"],
                "receiver": row["nameDest"],
                "old_balance_org": float(row["oldbalanceOrg"]),
                "new_balance_org": float(row["newbalanceOrig"]),
                "old_balance_dest": float(row["oldbalanceDest"]),
                "new_balance_dest": float(row["newbalanceDest"]),
                "is_fraud": int(row["isFraud"]),
                "is_flagged_fraud": int(row["isFlaggedFraud"])
            }

            if transaction["is_fraud"] == 1:
                fraud_transactions.append(transaction)
                fraud_count += 1

            else:
                legitimate_count += 1

                if len(legitimate_sample) < LEGITIMATE_SAMPLE_SIZE:
                    legitimate_sample.append(transaction)

                else:
                    index = rng.randint(0, legitimate_count - 1)

                    if index < LEGITIMATE_SAMPLE_SIZE:
                        legitimate_sample[index] = transaction

            if row_number % 500000 == 0:
                print(f"Processed {row_number:,} rows")

    selected = fraud_transactions + legitimate_sample

    print("\nDataset preparation completed.")
    print(f"Fraud transactions: {fraud_count:,}")
    print(f"Legitimate transactions available: {legitimate_count:,}")
    print(f"Legitimate transactions sampled: {len(legitimate_sample):,}")
    print(f"Total selected: {len(selected):,}")

    return selected


def create_constraints(driver):
    queries = [
        """
        CREATE CONSTRAINT account_id_unique IF NOT EXISTS
        FOR (a:Account)
        REQUIRE a.account_id IS UNIQUE
        """,
        """
        CREATE CONSTRAINT transaction_id_unique IF NOT EXISTS
        FOR (t:Transaction)
        REQUIRE t.transaction_id IS UNIQUE
        """
    ]

    with driver.session() as session:
        for query in queries:
            session.run(query).consume()

    print("Neo4j constraints created.")


def import_batch(tx, batch):
    query = """
    UNWIND $rows AS row

    MERGE (sender:Account {
        account_id: row.sender
    })

    MERGE (receiver:Account {
        account_id: row.receiver
    })

    MERGE (t:Transaction {
        transaction_id: row.transaction_id
    })

    SET t.step = row.step,
        t.type = row.type,
        t.amount = row.amount,
        t.is_fraud = row.is_fraud,
        t.is_flagged_fraud = row.is_flagged_fraud,
        t.old_balance_org = row.old_balance_org,
        t.new_balance_org = row.new_balance_org,
        t.old_balance_dest = row.old_balance_dest,
        t.new_balance_dest = row.new_balance_dest

    MERGE (sender)-[:SENT]->(t)
    MERGE (t)-[:RECEIVED]->(receiver)
    """

    tx.run(query, rows=batch).consume()


def load_into_neo4j(records):
    driver = get_driver()

    try:
        driver.verify_connectivity()
        create_constraints(driver)

        print("\nImporting transactions into Neo4j...")

        with driver.session() as session:
            for start in range(0, len(records), BATCH_SIZE):
                batch = records[start:start + BATCH_SIZE]

                session.execute_write(import_batch, batch)

                completed = min(start + BATCH_SIZE, len(records))

                print(
                    f"Imported {completed:,}/{len(records):,} transactions"
                )

        print("\nKnowledge graph import completed successfully.")

    finally:
        driver.close()


if __name__ == "__main__":

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found: {CSV_PATH}"
        )

    records = prepare_dataset()
    load_into_neo4j(records)