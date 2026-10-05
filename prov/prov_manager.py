import json
from prov.model import ProvDocument

from utils import prov_edge_mappings, prov_edges


def provcards_to_provdeck(provcards: list, deck_name="prov:provdeck/v1"):
    """
    Converts a List of ProvCards into a ProvDeck.

    :param provcards: List of ProvCards
    :param deck_name: Name of the ProvDeck
    :return: ProvDeck dictionary
    """
    agents, activities, entities = [], [], []

    for card in provcards:
        if "agent" in card["type"]:
            agents.append(card)
        elif "activity" in card["type"]:
            activities.append(card)
        elif "entity" in card["type"]:
            entities.append(card)

    return {
        "schema": deck_name,
        "agents": agents,
        "activities": activities,
        "entities": entities,
        "counts": {
            "agents": len(agents),
            "activities": len(activities),
            "entities": len(entities),
        },
    }


def provdeck_to_provcards(provdeck: dict):
    """
    Converts a ProvDeck into a List of ProvCards.

    :param provdeck: ProvDeck dictionary
    :return: List of ProvCards
    """
    cards = []

    for card_type in ["agents", "activities", "entities"]:
        cards += provdeck.get(card_type, [])

    return cards


def provdeck_to_provjson(prov_deck: dict):
    """
    Converts a ProvDeck into a W3C ProvJSON.

    :param prov_deck: ProvDeck dictionary
    :return: ProvJSON dictionary
    """
    doc = ProvDocument()

    card_id_to_prov_id = {}
    edges = []

    for nr, agent in enumerate(prov_deck.get("agents", {})):
        prov_id = f"prov:agent-{nr}"

        doc.agent(prov_id, other_attributes={
            "prov:location": agent.get("location", "unknown"),
            "prov:label": agent.get("name", "unknown"),
            "prov:type": "prov:agent"
        })

        card_id_to_prov_id[agent["id"]] = prov_id

        for deck_input in agent.get("input", {}):
            edges.append((deck_input["edge"], agent["id"], deck_input["id"]))

    for nr, entity in enumerate(prov_deck.get("entities", {})):
        prov_id = f"prov:entity-{nr}"

        doc.entity(prov_id, other_attributes={
            "prov:location": entity.get("location", "unknown"),
            "prov:label": entity.get("name", "unknown"),
            "prov:type": "prov:entity"
        })

        card_id_to_prov_id[entity["id"]] = prov_id

        for deck_input in entity.get("input", {}):
            edges.append((deck_input["edge"], entity["id"], deck_input["id"]))

    for nr, activity in enumerate(prov_deck.get("activities", {})):
        prov_id = f"prov:activity-{nr}"

        doc.activity(prov_id, other_attributes={
            "prov:location": activity.get("location", "unknown"),
            "prov:label": activity.get("name", "unknown"),
            "prov:type": "prov:activity",
            "prov:start": activity.get("start", "unknown"),
            "prov:end": activity.get("end", "unknown")
        })

        card_id_to_prov_id[activity["id"]] = prov_id

        for deck_input in activity.get("input", {}):
            edges.append((deck_input["edge"], activity["id"], deck_input["id"]))

    for nr, (edge_type, el_from, el_to) in enumerate(edges):
        from_prov_id = card_id_to_prov_id[el_from]
        to_prov_id = card_id_to_prov_id.get(el_to)

        if to_prov_id is None:
            continue

        if hasattr(doc, edge_type):
            prov_method = getattr(doc, edge_type)
            relation_id = f"prov:relation-{nr}"
            prov_method(from_prov_id, to_prov_id, identifier=relation_id)
        else:
            print(f"Warning: Unknown edge type: '{edge_type}'")

    return json.loads(doc.serialize(format='json', indent=2))


def provjson_to_provcards(provjson: dict):
    cards = {}
    edges = []

    for card_type in ["agent", "entity", "activity"]:
        for (card_id, card) in provjson.get(card_type, {}).items():
            cards[card_id] = {
                "id": card_id,
                "location": card.get("prov:location", "unknown"),
                "name": card.get("prov:label", "unknown"),
                "type": card.get("prov:type", f"{card_type}").replace("prov:", "")
            }

            if card_type == "activity":
                cards[card_id]["start"] = card.get("prov:start", "unknown")
                cards[card_id]["end"] = card.get("prov:end", "unknown")

    for edge_type in prov_edges:
        for (edge_id, edge) in provjson.get(edge_type, {}).items():
            mapping = prov_edge_mappings[edge_type]
            cards[edge[mapping[0]]]["input"] = cards[edge[mapping[0]]].get("input", []) + [{
                "id": cards[edge[mapping[1]]].get("id", "unknown"),
                "type": cards[edge[mapping[1]]].get("type", "unknown"),
                "edge": edge_type
            }]
            if cards[edge[mapping[1]]].get("type", "") == "activity":
                cards[edge[mapping[1]]]["output"] = cards[edge[mapping[1]]].get("output", []) + [{
                    "id": cards[edge[mapping[0]]].get("id", "unknown"),
                    "type": cards[edge[mapping[0]]].get("type", "unknown"),
                    "edge": edge_type
                }]

    return list(cards.values())


def provjson_to_provdeck(provjson):
    """
    Converts a W3C ProvJSON into a ProvDeck.

    :param provjson: ProvJSON dictionary
    :return: ProvDeck dictionary
    """
    return provcards_to_provdeck(provjson_to_provcards(provjson))
