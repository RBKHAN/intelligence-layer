from __future__ import annotations

from typing import Any

from neo4j import Driver, GraphDatabase

from core.models.graph import GraphEdge, GraphNode


def _node_from_neo4j(n: Any) -> GraphNode:
    labels = list(n.labels)
    etype = labels[0] if labels else "Unknown"
    raw = dict(n)
    entity_id = str(raw.pop("entity_id", ""))
    raw.pop("tenant_id", None)
    return GraphNode(entity_type=etype, entity_id=entity_id, properties=raw)


class Neo4jGraphStore:
    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        *,
        database: str = "neo4j",
    ) -> None:
        self._database = database
        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            self._driver.verify_connectivity()
        except Exception as exc:  # noqa: BLE001
            self._driver.close()
            raise RuntimeError(
                "Neo4j connection failed. Use the Aura-provided username (often the instance id "
                "or 'neo4j'), password, neo4j+ssc:// if SSL verify fails, database=neo4j, "
                "and ensure the instance is Running. "
                f"Detail: {exc}"
            ) from exc

    def _session(self):
        return self._driver.session(database=self._database)

    def close(self) -> None:
        self._driver.close()

    def upsert_nodes(self, tenant_id: str, nodes: list[GraphNode]) -> int:
        if not nodes:
            return 0
        count = 0
        with self._session() as session:
            for node in nodes:
                props = {**node.properties, "tenant_id": tenant_id, "entity_id": node.entity_id}
                session.run(
                    f"""
                    MERGE (n:{node.entity_type} {{tenant_id: $tenant_id, entity_id: $entity_id}})
                    SET n += $props
                    """,
                    tenant_id=tenant_id,
                    entity_id=node.entity_id,
                    props=props,
                )
                count += 1
        return count

    def upsert_edges(self, tenant_id: str, edges: list[GraphEdge]) -> int:
        if not edges:
            return 0
        count = 0
        with self._session() as session:
            for edge in edges:
                session.run(
                    f"""
                    MATCH (a:{edge.from_type} {{tenant_id: $tenant_id, entity_id: $from_id}})
                    MATCH (b:{edge.to_type} {{tenant_id: $tenant_id, entity_id: $to_id}})
                    MERGE (a)-[r:{edge.relation_type}]->(b)
                    SET r += $props
                    SET r.tenant_id = $tenant_id
                    """,
                    tenant_id=tenant_id,
                    from_id=edge.from_id,
                    to_id=edge.to_id,
                    props=edge.properties or {},
                )
                count += 1
        return count

    def find_entities(
        self,
        tenant_id: str,
        entity_type: str,
        *,
        name_contains: str | None = None,
        properties: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[GraphNode]:
        clauses = ["n.tenant_id = $tenant_id"]
        params: dict[str, Any] = {"tenant_id": tenant_id, "limit": limit}
        if name_contains:
            clauses.append(
                "(toLower(coalesce(n.entity_id, '')) CONTAINS toLower($q) "
                "OR toLower(coalesce(n.name, '')) CONTAINS toLower($q) "
                "OR toLower(coalesce(n.path, '')) CONTAINS toLower($q) "
                "OR toLower(coalesce(n.full_name, '')) CONTAINS toLower($q) "
                "OR toLower(coalesce(n.login, '')) CONTAINS toLower($q) "
                "OR toLower(coalesce(n.title, '')) CONTAINS toLower($q) "
                "OR toLower(coalesce(n.slug, '')) CONTAINS toLower($q))"
            )
            params["q"] = name_contains
        if properties:
            for i, (key, value) in enumerate(properties.items()):
                pname = f"p{i}"
                clauses.append(f"n.{key} = ${pname}")
                params[pname] = value
        where = " AND ".join(clauses)
        query = f"""
        MATCH (n:{entity_type})
        WHERE {where}
        RETURN n
        LIMIT $limit
        """
        nodes: list[GraphNode] = []
        with self._session() as session:
            for record in session.run(query, **params):
                nodes.append(_node_from_neo4j(record["n"]))
        return nodes

    def expand(
        self,
        tenant_id: str,
        entity_type: str,
        entity_id: str,
        *,
        hops: int = 2,
        limit: int = 50,
    ) -> tuple[list[GraphNode], list[GraphEdge], list[str]]:
        hops = max(1, min(hops, 3))
        query = f"""
        MATCH (start:{entity_type} {{tenant_id: $tenant_id, entity_id: $entity_id}})
        OPTIONAL MATCH path = (start)-[*1..{hops}]-(other)
        WHERE other.tenant_id = $tenant_id
        WITH start, path
        LIMIT $limit
        RETURN start, collect(path) AS paths
        """
        node_map: dict[str, GraphNode] = {}
        edge_keys: set[tuple[str, str, str, str, str]] = set()
        edges: list[GraphEdge] = []
        path_strs: list[str] = []

        with self._session() as session:
            record = session.run(
                query, tenant_id=tenant_id, entity_id=entity_id, limit=limit
            ).single()
            if not record:
                return [], [], []

            start = _node_from_neo4j(record["start"])
            node_map[f"{start.entity_type}:{start.entity_id}"] = start

            for path in record["paths"] or []:
                if path is None:
                    continue
                nodes = list(path.nodes)
                rels = list(path.relationships)
                parts: list[str] = []
                for n in nodes:
                    gn = _node_from_neo4j(n)
                    key = f"{gn.entity_type}:{gn.entity_id}"
                    node_map[key] = gn
                    parts.append(key)
                path_strs.append(" -> ".join(parts))
                for r in rels:
                    sn = r.start_node
                    en = r.end_node
                    from_type = list(sn.labels)[0]
                    to_type = list(en.labels)[0]
                    from_id = str(sn.get("entity_id"))
                    to_id = str(en.get("entity_id"))
                    key = (r.type, from_type, from_id, to_type, to_id)
                    if key in edge_keys:
                        continue
                    edge_keys.add(key)
                    edges.append(
                        GraphEdge(
                            relation_type=r.type,
                            from_type=from_type,
                            from_id=from_id,
                            to_type=to_type,
                            to_id=to_id,
                            properties={k: v for k, v in dict(r).items() if k != "tenant_id"},
                        )
                    )

        if not path_strs:
            path_strs = [f"{start.entity_type}:{start.entity_id}"]
        return list(node_map.values()), edges, path_strs
