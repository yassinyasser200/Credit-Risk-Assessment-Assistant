"""Neo4j connection settings, read from environment variables (or a .env file)."""

import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()


class ConfigError(Exception):
    pass


def get_driver():
    uri, user, password = os.getenv("NEO4J_URI"), os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")
    if not (uri and user and password):
        raise ConfigError("Set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD (see .env.example).")
    return GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5, max_transaction_retry_time=2)


def database():
    return os.getenv("NEO4J_DATABASE", "neo4j")
