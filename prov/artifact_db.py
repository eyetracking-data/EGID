import os
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase, NotificationCategory

import prov_manager
import utils
from prov_manager import provdeck_to_provcards, provcards_to_provdeck
from utils import to_dict, to_json

load_dotenv()

URI = os.environ.get("NEO4J_URI")
USER = os.environ.get("NEO4J_USER")
PASSWORD = os.environ.get("NEO4J_PASSWORD")


def _split_lists(dict_to_split: dict) -> tuple[dict[Any, Any], dict[Any, Any]]:
    """
    Splits a dict into two dicts, the first containing only the key:values and the second containing the key:lists

    :param dict_to_split: The dict to split
    :return: A tuple containing the two dicts
    """
    props, lists = {}, {}

    for k, v in dict_to_split.items():
        if isinstance(v, list):
            lists[k] = v
        else:
            props[k] = v

    return props, lists


def clear_database():
    """
    Clears the database.
    """
    query = "MATCH (n) DETACH DELETE n"

    with GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver:
        with driver.session() as session:
            result = session.run(query)


def _add_list(tx, parent_id, list_name, list_values):
    for i, list_element in enumerate(list_values):

        props, lists = _split_lists(list_element)

        query = """
            MATCH (parent)
            WHERE elementId(parent) = $parent_id
            CREATE (child:ListElement)
            SET child = $node_props
            CREATE (child)-[:element {index: $index, list_name: $list_name}]->(parent)
            RETURN elementId(child) as id
            """

        result = tx.run(query, parent_id=parent_id, node_props=props, index=i, list_name=list_name).single()
        for sub_list_name, sub_list in lists.items():
            _add_list(tx, result["id"], sub_list_name, sub_list)


def save_provdeck_to_db(provdeck: dict):
    """
    Adds all provcards and their edges to the database

    :param provdeck: The provdeck to add
    """
    provcards = provdeck_to_provcards(provdeck)

    with GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver:
        with driver.session() as session:
            session.execute_write(_save_provcards_tx, provcards)


def _save_provcards_tx(tx, provcards):
    edges = []

    for card in provcards:

        if card.get("type", "unknown") not in (utils.prov_types + utils.prov_subtypes):
            print(f"Invalid type {card.get('type')}!")
            card_type = "provcard"
        else:
            card_type = card.get("type").split(":")[-1].capitalize()

        props, lists = _split_lists(card)

        query = f"""
            MERGE (p:{card_type} {{id: $id}})
            SET p += $props
            RETURN elementId(p) as id
            """

        prov_id = card["id"]

        result = tx.run(query, id=prov_id, props=props).single()

        for input_edge in lists.get("input", []):
            edges.append((prov_id, input_edge))

        for k, v in lists.items():
            if k in ["input", "output"]:
                continue
            _add_list(tx, result["id"], k, v)

    for edge in edges:
        node_from = edge[0]
        node_to = edge[1]["id"]
        edge_type = edge[1]["edge"]
        properties = edge[1]

        query = """
        MATCH (from) WHERE NOT from:ListElement AND from.id = $from_id
        MATCH (to) WHERE NOT to:ListElement AND to.id = $to_id
        CALL apoc.merge.relationship(from, $type, {}, $props, to, {})
        YIELD rel
        RETURN rel
        """

        tx.run(
            query,
            from_id=node_from,
            to_id=node_to,
            type=edge_type,
            props=properties
        )


def _read_nested_lists(tx, parent_id: str) -> dict[Any, Any]:
    """Recursively reconstructs the nested lists hanging off a node"""

    query = """
        MATCH (child:ListElement)-[r:element]->(parent)
        WHERE elementId(parent) = $parent_id
        RETURN elementId(child) AS child_id, properties(child) AS props,
               r.list_name AS list_name, r.index AS idx
        ORDER BY list_name, idx
        """

    lists: dict[Any, Any] = {}

    for record in tx.run(query, parent_id=parent_id):
        element = dict(record["props"])
        element.update(_read_nested_lists(tx, record["child_id"]))
        lists.setdefault(record["list_name"], []).append(element)

    return lists


def load_provcards_from_db(query="") -> list[dict[Any, Any]]:
    """
    Loads all provcards from the database.

    :param query: Optional custom query to filter the provcards. Needs to return 'eid' and 'props' for each provcard.
    :return: A list of provcards
    """

    if query == "":
        query = """
        MATCH (n) 
        WHERE NOT n:ListElement 
        RETURN elementId(n) AS eid, properties(n) AS props
        """
    with GraphDatabase.driver(URI, auth=(USER, PASSWORD),
                              notifications_disabled_categories=[NotificationCategory.UNRECOGNIZED]) as driver:
        with driver.session() as session:
            return session.execute_write(_load_provcards_tx, query)


def _load_provcards_tx(tx, query) -> list[dict[Any, Any]]:
    provcards = []

    query2 = """
        MATCH (start)
        WHERE NOT start:ListElement AND start.name = 'outlier.py'
        MATCH (start)-[*0..]->(n)
        WHERE NOT n:ListElement
        RETURN DISTINCT elementId(n) AS eid, properties(n) AS props
    """


    card_nodes = tx.run(query)

    for record in list(card_nodes):

        query = """
                    MATCH (from)-[r]->(to)
                    WHERE elementId(from) = $eid AND type(r) <> 'element'
                    RETURN properties(r) AS props
                """

        eid = record["eid"]
        card = dict(record["props"])

        input_list = [
            r["props"] for r in tx.run(query, eid=eid)
        ]
        if input_list:
            card["input"] = input_list

        if "activity" in card["type"]:

            query = """
                MATCH (from)-[r]->(to)
                WHERE elementId(to) = $eid AND type(r) <> 'element'
                RETURN from.id AS oid, from.type AS otype, type(r) AS edge
            """

            output_list = [
                {"id": r["oid"], "type": r["otype"], "edge": r["edge"]}
                for r in tx.run(query, eid=eid)
            ]
            if output_list:
                card["output"] = output_list

        card.update(_read_nested_lists(tx, eid))

        provcards.append(card)

    return provcards


def add_provcard(card_id, location, name, card_type, properties=None):
    """
    Creates a provcard in the database.

    :param card_id: a unique identifier
    :param location: the path to the file, that the card belongs to
    :param name: the filename or agent name to be displayed in the prov graph
    :param card_type: the prov type (agent, activity, entity or their subtypes
    :param properties: additional properties to be stored in the database
    """
    if card_type not in (utils.prov_types + utils.prov_subtypes):
        print(f"Invalid type {card_type}!")
        return

    if properties is None:
        properties = {}

    prov_card = {
                    "id": card_id,
                    "location": location,
                    "name": name,
                    "type": card_type
                } | properties

    save_provdeck_to_db(prov_manager.provcards_to_provdeck([prov_card]))

    #query = f"""
    #        MERGE (p:{card_type.split(":")[-1].capitalize()} {{id: $id}})
    #        SET p += $props
    #        RETURN elementId(p) as id
    #        """

    #with GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver:
    #    with driver.session() as session:
    #        session.run(query, id=prov_card["id"], props=prov_card)


def add_edge(card_id_from, card_id_to, edge_type, properties=None):
    """
    Adds an edge between two provcards inside the database.

    :param card_id_from: the provcard id of the edges source
    :param card_id_to: the provcard id of the edges target
    :param edge_type: the prov-o edge type
    :param properties: additional properties to be stored in the database
    """

    query = """
        MATCH (n {id: $node_id})
        RETURN n.id AS id, n.type AS type
        """
    with GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver:
        with driver.session() as session:
            result = session.run(query, node_id=card_id_to)
            record = result.single()
    if record:
        properties = {"edge": edge_type, "id": record["id"], "type": record["type"]}
    else:
        print(f"No Card with id {card_id_to} found!")
        return

    query = """
        MATCH (from) WHERE NOT from:ListElement AND from.id = $from_id
        MATCH (to) WHERE NOT to:ListElement AND to.id = $to_id
        CALL apoc.merge.relationship(from, $type, {}, $props, to, {})
        YIELD rel
        RETURN rel
        """

    with GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver:
        with driver.session() as session:
            result = session.run(query, from_id=card_id_from, to_id=card_id_to, type=edge_type, props=properties)


def add_agent(card_id, location, name, subtype="", properties=None):
    """
    Adds a new agent to the database.

    :param card_id: a unique identifier
    :param location: the location, where the agent is info is stored
    :param name: the agents name
    :param subtype: the subtype of agent
    :param properties: additional properties to be stored in the database
    """

    if properties is None:
        properties = {}

    if subtype != "":
        subtype = ":" + subtype

    add_provcard(card_id, location, name, "agent" + subtype, properties)


def add_entity(card_id, location, file_size, name=None, subtype="", properties=None):
    """
    Adds an entity to the database.

    :param card_id: a unique identifier
    :param location: the filepath to the corresponding entity
    :param file_size: the entities file size
    :param name: optional name (otherwise the filename is chosen)
    :param subtype: the subtype of entity
    :param properties: additional properties to be stored in the database
    """

    if properties is None:
        properties = {}

    file_name, file_format = utils.parse_filepath(location)

    if name is not None:
        file_name = name

    properties = properties | {
        "fileFormat": file_format,
        "fileSize": file_size
    }

    if subtype != "":
        subtype = ":" + subtype

    add_provcard(card_id, location, file_name, "entity" + subtype, properties)


def add_activity(card_id, location, name=None, subtype="", start="unknown", end="unknown", properties=None):
    """
    Adds an activity to the database.
    
    :param card_id: a unique identifier
    :param location: the filepath to the corresponding activity
    :param name: optional name (otherwise the filename is chosen)
    :param subtype: the subtype of activity
    :param start: the start time of the activity in datetime isoformat
    :param end: the end time of the activity in datetime isoformat
    :param properties: additional properties to be stored in the database
    """
    if properties is None:
        properties = {}

    if start != "unknown" and not utils.is_iso_format(start):
        print(f"{card_id}: start time must be in isoformat!")
        return
    if end != "unknown" and not utils.is_iso_format(end):
        print(f"{card_id}: end time must be in isoformat!")
        return

    file_name, _ = utils.parse_filepath(location)
    if name is None:
        name = file_name

    properties = properties | {
        "start": start,
        "end": end
    }

    if subtype != "":
        subtype = ":" + subtype

    add_provcard(card_id, location, name, "activity" + subtype, properties)


def get_all_node_names():
    """
    :return: a list of every provcards name stored in the database.
    """
    query = """
        MATCH (n)
        WHERE NOT n:ListElement AND n.name IS NOT NULL
        RETURN n.name AS name
        """

    with GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver:
        with driver.session() as session:
            records = session.run(query)
            return [record["name"] for record in records]


def answer_prov_question(q_word, values):
    """
    Answers a provenance question. This is work in progress.

    :param q_word: The question word
    :param values: a dictionary containing the words in the question as defined in the config/questions.json
    :return: Either a string or a prov json graph visualization svg
    """

    if q_word == "where":

        query = """
            MATCH (n)
            WHERE NOT n:ListElement 
              AND n.name = $target_name 
              AND n.location IS NOT NULL
            RETURN n.location AS location
            """
        with (GraphDatabase.driver(URI, auth=(USER, PASSWORD)) as driver):
            with driver.session() as session:
                records = session.run(query, target_name=values.get("o1"))
                return {
                    "type": "text",
                    "content": [record["location"] for record in records],
                }
    else:
        with open("prov/graphs/timeseries_outlier.svg", "r", encoding="utf-8") as svg_file:
            svg_xml_content = svg_file.read()
        return {
            "type": "image",
            "format": "svg",
            "content": svg_xml_content,
        }

