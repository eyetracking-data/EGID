"""
This script generates a prov template for the time series example by adding
entities, activities, and edges to the artifact database.
It generates a provdeck and provjson file and a ProvGraph visualization all
stored in the 'prov/template' directory.
"""

from artifact_db import clear_database, add_entity, add_activity, add_edge, load_provcards_from_db, add_agent
from prov_manager import provcards_to_provdeck, provdeck_to_provjson
from utils import to_json
from visualizer import visualize_provjson

clear_database()

add_entity("entity-0", "path/to/config.csv", 0, subtype="metadata")
add_entity("entity-1", "path/to/raw_data.csv", 0, subtype="data")
add_entity("entity-2", "path/to/data_1.csv", 0, subtype="data")
add_entity("entity-3", "path/to/data_2.csv", 0, subtype="data")
add_entity("entity-4", "path/to/data_3.csv", 0, subtype="data")
add_entity("entity-5", "path/to/data_4.csv", 0, subtype="data")
add_entity("entity-6", "path/to/data_5.csv", 0, subtype="data")
add_entity("entity-7", "path/to/data_final.csv", 0, subtype="data")
add_entity("entity-8","path/to/metadata_1.json", 0, subtype="metadata")
add_entity("entity-9","path/to/metadata_2.json", 0, subtype="metadata")
add_entity("entity-10","path/to/metadata_3.json", 0, subtype="metadata")
add_entity("entity-11","path/to/metadata_4.json", 0, subtype="metadata")
add_entity("entity-12","path/to/metadata_5.json", 0, subtype="metadata")
add_entity("entity-13","path/to/metadata_final.json", 0, subtype="metadata")

add_agent("agent-0", "path/to/15077", "Agent 1", subtype="person")
add_agent("agent-1", "path/to/23489", "Agent 2", subtype="person")

add_activity("activity-0", "path/to/feature_selection.py", subtype="code")
add_activity("activity-1", "path/to/missing_values.py", subtype="code")
add_activity("activity-2", "path/to/outlier.py", subtype="code")
add_activity("activity-3", "path/to/standardization.py", subtype="code")
add_activity("activity-4", "path/to/filtering.py", subtype="code")
add_activity("activity-5", "path/to/smoothing.py", subtype="code")
add_activity("activity-6", "path/to/feature_limits.py", subtype="code")

add_edge("activity-0", "entity-1", "used")
add_edge("activity-1", "entity-1", "used")
# add_edge("activity-2", "entity-1", "used") #
# add_edge("activity-1", "entity-2", "used") #
add_edge("activity-2", "entity-2", "used")
add_edge("activity-1", "entity-0", "used")
add_edge("activity-2", "entity-0", "used")
add_edge("activity-3", "entity-0", "used")
add_edge("activity-4", "entity-0", "used")
add_edge("activity-5", "entity-0", "used")
add_edge("activity-6", "entity-0", "used")
add_edge("activity-3", "entity-3", "used")
add_edge("activity-4", "entity-4", "used")
add_edge("activity-5", "entity-5", "used")
add_edge("activity-6", "entity-6", "used")

add_edge("activity-1", "agent-1", "wasAssociatedWith")
add_edge("entity-0", "agent-1", "wasAssociatedWith")

add_edge("agent-0", "agent-1", "actedOnBehalfOf")

add_edge("entity-2", "activity-1", "wasGeneratedBy")
# add_edge("entity-2", "activity-2", "wasGeneratedBy") #
add_edge("entity-3", "activity-2", "wasGeneratedBy")
# add_edge("entity-3", "activity-1", "wasGeneratedBy") #
add_edge("entity-0", "activity-0", "wasGeneratedBy")
add_edge("entity-4", "activity-3", "wasGeneratedBy")
add_edge("entity-5", "activity-4", "wasGeneratedBy")
add_edge("entity-6", "activity-5", "wasGeneratedBy")
add_edge("entity-7", "activity-6", "wasGeneratedBy")
add_edge("entity-8", "activity-1", "wasGeneratedBy")
add_edge("entity-9", "activity-2", "wasGeneratedBy")
add_edge("entity-10", "activity-3", "wasGeneratedBy")
add_edge("entity-11", "activity-4", "wasGeneratedBy")
add_edge("entity-12", "activity-5", "wasGeneratedBy")
add_edge("entity-13", "activity-6", "wasGeneratedBy")

add_edge("entity-7", "entity-4", "wasDerivedFrom")
add_edge("entity-7", "entity-5", "wasDerivedFrom")
add_edge("entity-7", "entity-6", "wasDerivedFrom")

provcards = load_provcards_from_db()

provdeck = provcards_to_provdeck(provcards)
to_json(provdeck, "prov/template/time_series_template_provdeck.json")
provjson = provdeck_to_provjson(provdeck)
to_json(provjson, "prov/template/time_series_template_prov.json")

visualize_provjson("prov/template/time_series_template_prov.json", "prov/template/time_series_template_prov_graph")
