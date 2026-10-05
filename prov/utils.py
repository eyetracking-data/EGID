import json
import os
from datetime import datetime
from pathlib import PurePosixPath, PureWindowsPath

prov_edge_mappings = {
    "wasGeneratedBy": ("prov:entity", "prov:activity"),
    "used": ("prov:activity", "prov:entity"),
    "wasInformedBy": ("prov:informed", "prov:informant"),
    "wasStartedBy": ("prov:activity", "prov:trigger"),
    "wasEndedBy": ("prov:activity", "prov:trigger"),
    "wasInvalidatedBy": ("prov:invalidatedEntity", "prov:activity"),
    "wasDerivedFrom": ("prov:generatedEntity", "prov:usedEntity"),
    "wasAttributedTo": ("prov:entity", "prov:agent"),
    "wasAssociatedWith": ("prov:activity", "prov:agent"),
    "actedOnBehalfOf": ("prov:delegate", "prov:responsible"),
    "wasInfluencedBy": ("prov:influencee", "prov:influencer"),
    "alternateOf": ("prov:alternate1", "prov:alternate2"),
    "specializationOf": ("prov:specificEntity", "prov:generalEntity"),
    "mentionOf": ("prov:specificEntity", "prov:generalEntity"),
    "hadMember": ("prov:collection", "prov:entity"),
    "wasRevisionOf": ("prov:generatedEntity", "prov:usedEntity"),
    "wasQuotedFrom": ("prov:generatedEntity", "prov:usedEntity"),
    "hadPrimarySource": ("prov:generatedEntity", "prov:usedEntity"),
}

prov_edges = [
    "wasGeneratedBy",
    "used",
    "wasInformedBy",
    "wasStartedBy",
    "wasEndedBy",
    "wasInvalidatedBy",
    "wasDerivedFrom",
    "wasAttributedTo",
    "wasAssociatedWith",
    "actedOnBehalfOf",
    "wasInfluencedBy",
    "alternateOf",
    "specializationOf",
    "mentionOf",
    "hadMember",
    "wasRevisionOf",
    "wasQuotedFrom",
    "hadPrimarySource"
]

prov_types = [
    "agent",
    "entity",
    "activity"
]

prov_subtypes = [
    "agent:person",
    "agent:organization",
    "agent:softwareAgent",
    "activity:activity",
    "activity:code",
    "entity:data",
    "entity:policy",
    "entity:metadata"
]


def to_dict(source, encoding="utf-8"):
    """
    Loads a JSON file into a python-dict.
    """
    if os.path.exists(source):
        with open(source, "r", encoding=encoding) as f:
            return json.load(f)


def to_json(data, target_path, indent=4, encoding="utf-8"):
    """
    Saves a python-dict as a JSON file.
    """
    dir_name = os.path.dirname(target_path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)

    with open(target_path, "w", encoding=encoding) as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def parse_filepath(path_string):
    """
    :param path_string: the file path
    :return: a tuple containing the name and the file format of the file
    """
    if "\\" in path_string or (len(path_string) > 1 and path_string[1] == ":"):
        path = PureWindowsPath(path_string)
    else:
        path = PurePosixPath(path_string)

    return path.name, path.suffix

def is_iso_format(date_string):
    try:
        # Versucht den String zu parsen
        datetime.fromisoformat(date_string.replace('Z', '+00:00'))
        return True
    except ValueError:
        return False
