from neo4j import GraphDatabase
from backend.config import settings


def get_driver():
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(
            settings.neo4j_user,
            settings.neo4j_password
        )
    )


def check_connection():
    with get_driver() as driver:
        driver.verify_connectivity()

        records, _, _ = driver.execute_query(
            "RETURN 'Neo4j Connected Successfully' AS status"
        )

        return records[0]["status"]


if __name__ == "__main__":
    print(check_connection())