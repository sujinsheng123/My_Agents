from datetime import datetime, timezone

from neo4j import GraphDatabase
import core.config as cfg


class Neo4jStore:
    """Neo4j 图存储。"""

    def __init__(self):
        self.driver = GraphDatabase.driver(
            cfg.NEO4J_URI,
            auth=(cfg.NEO4J_USERNAME, cfg.NEO4J_PASSWORD),
        )

    def create_node(self, label: str, properties: dict) -> str:
        """创建节点，返回节点 id。"""
        props = dict(properties)
        if "created_at" not in props:
            props["created_at"] = datetime.now(timezone.utc).isoformat()
        with self.driver.session() as sess:
            result = sess.run(
                f"CREATE (n:{label} $props) RETURN n, elementId(n) AS nid",
                props=props,
            )
            record = result.single()
            return record["nid"] if record else ""

    def create_relationship(
        self,
        from_id: str,
        to_id: str,
        rel_type: str,
        properties: dict | None = None,
    ) -> None:
        with self.driver.session() as sess:
            sess.run(
                f"MATCH (a), (b) WHERE elementId(a)=$fid AND elementId(b)=$tid "
                f"MERGE (a)-[:{rel_type}]->(b)",
                fid=from_id,
                tid=to_id,
            )

    def query_nodes(self, label: str, properties: dict | None = None) -> list[dict]:
        """按标签和属性查询节点。"""
        with self.driver.session() as sess:
            if properties:
                conditions = " AND ".join(f"n.{k}=${k}" for k in properties)
                result = sess.run(
                    f"MATCH (n:{label}) WHERE {conditions} RETURN n, elementId(n) AS nid",
                    **properties,
                )
            else:
                result = sess.run(
                    f"MATCH (n:{label}) RETURN n, elementId(n) AS nid"
                )
            return [
                {"id": r["nid"], "properties": dict(r["n"])} for r in result
            ]

    def delete_node(self, node_id: str) -> None:
        with self.driver.session() as sess:
            sess.run(
                "MATCH (n) WHERE elementId(n)=$nid DETACH DELETE n", nid=node_id
            )

    def get_neighbors(self, node_id: str, rel_type: str | None = None) -> list[dict]:
        """获取节点的邻居。"""
        rel_clause = f":{rel_type}" if rel_type else ""
        with self.driver.session() as sess:
            result = sess.run(
                f"MATCH (a)-[{rel_clause}]->(b) WHERE elementId(a)=$nid "
                "RETURN b, elementId(b) AS nid",
                nid=node_id,
            )
            return [
                {"id": r["nid"], "properties": dict(r["b"])} for r in result
            ]
