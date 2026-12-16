"""
This script shows how provenance information can be extracted from a log file and
stored in the artifact database. The provenance information is then used to create
a ProvGraph, which is saved as a DOT, PDF, PNG and SVG file.
"""

from datetime import datetime

from artifact_db import clear_database, add_entity, add_activity, add_edge, load_provcards_from_db, add_agent
from prov_manager import provcards_to_provdeck, provdeck_to_provjson
from utils import to_json, to_dict
from visualizer import visualize_provjson

timestamp = datetime.now()

# load the logfile
logfile = to_dict("prov/time_series_example/S_5001_S1_TEX_x_provenance.json")
clear_database()


# === add the provcards ===

# config file
add_entity("entity-0", logfile["run"]["configuration_file"]["path"], logfile["run"]["configuration_file"]["size_bytes"],
           subtype="metadata")

# unused cards from the template
# add_entity("entity-5", "path/to/data_4.csv", 0, subtype="data")
# add_entity("entity-6", "path/to/data_5.csv", 0, subtype="data")
# add_entity("entity-7", "path/to/data_final.csv", 0, subtype="data")
# add_entity("entity-11", "path/to/metadata_4.json", 0, subtype="metadata")
# add_entity("entity-12", "path/to/metadata_5.json", 0, subtype="metadata")
# add_entity("entity-13", "path/to/metadata_final.json", 0, subtype="metadata")

# agents
add_agent("agent-0", logfile["agents"]["responsible_person"]["information_file"]["path"],
          logfile["agents"]["responsible_person"]["name"], subtype="person")
add_agent("agent-1", logfile["agents"]["executor"]["information_file"]["path"], logfile["agents"]["executor"]["name"],
          subtype="person")

# unused card from template
# add_activity("activity-0", "path/to/feature_selection.py", subtype="code")

# outlier detection
log_activity = logfile["activities"]["outlier_detection"]
metadata_file = log_activity["metadata_file"]
input_file = log_activity["details"]["input_file"]
output_file = log_activity["details"]["file_after_outlier_detection"]

# input
add_entity("entity-1", input_file["path"], input_file["size_bytes"], subtype="data")
# activity
add_activity("activity-1", log_activity["implementation"]["path"], start=log_activity["timing"]["started_at"],
             end=log_activity["timing"]["finished_at"], subtype="code")
# output
add_entity("entity-2", output_file["path"], output_file["size_bytes"], subtype="data")
# metadata
add_entity("entity-8", metadata_file["path"], metadata_file["size_bytes"], subtype="metadata")

# missing values imputation
log_activity = logfile["activities"]["missing_value_imputation"]
metadata_file = log_activity["metadata_file"]
input_file = log_activity["details"]["input_file"]
output_file = log_activity["details"]["file_after_missing_value_imputation"]

# input
add_entity("entity-2", input_file["path"], input_file["size_bytes"], subtype="data")
# activity
add_activity("activity-2", log_activity["implementation"]["path"], start=log_activity["timing"]["started_at"],
             end=log_activity["timing"]["finished_at"], subtype="code")
# output
add_entity("entity-3", output_file["path"], output_file["size_bytes"], subtype="data")
# metadata
add_entity("entity-9", metadata_file["path"], metadata_file["size_bytes"], subtype="metadata")

# standardization
log_activity = logfile["activities"]["standardization"]
metadata_file = log_activity["metadata_file"]
input_file = log_activity["details"]["input_file"]
output_file = log_activity["details"]["file_after_standardization"]

# input
add_entity("entity-3", input_file["path"], input_file["size_bytes"], subtype="data")
# activity
add_activity("activity-3", log_activity["implementation"]["path"], start=log_activity["timing"]["started_at"],
             end=log_activity["timing"]["finished_at"], subtype="code")
# output
add_entity("entity-4", output_file["path"], output_file["size_bytes"], subtype="data")
# metadata
add_entity("entity-10", metadata_file["path"], metadata_file["size_bytes"], subtype="metadata")

# unused template cards
# add_activity("activity-4", "path/to/filtering.py", subtype="code")
# add_activity("activity-5", "path/to/smoothing.py", subtype="code")
# add_activity("activity-6", "path/to/feature_limits.py", subtype="code")


# === add edges ===

# unused template edges
# add_edge("activity-0", "entity-1", "used")

add_edge("activity-1", "entity-1", "used")
add_edge("activity-2", "entity-2", "used")
add_edge("activity-1", "entity-0", "used")
add_edge("activity-2", "entity-0", "used")
add_edge("activity-3", "entity-0", "used")
add_edge("activity-4", "entity-0", "used")
add_edge("activity-5", "entity-0", "used")
add_edge("activity-6", "entity-0", "used")
add_edge("activity-3", "entity-3", "used")

# unused template edges
# add_edge("activity-4", "entity-4", "used")
# add_edge("activity-5", "entity-5", "used")
# add_edge("activity-6", "entity-6", "used")

add_edge("activity-1", "agent-1", "wasAssociatedWith")
add_edge("entity-0", "agent-1", "wasAssociatedWith")

add_edge("agent-0", "agent-1", "actedOnBehalfOf")

add_edge("entity-2", "activity-1", "wasGeneratedBy")
add_edge("entity-3", "activity-2", "wasGeneratedBy")

# unused template edges
# add_edge("entity-0", "activity-0", "wasGeneratedBy")

add_edge("entity-4", "activity-3", "wasGeneratedBy")

# unused template edges
# add_edge("entity-5", "activity-4", "wasGeneratedBy")
# add_edge("entity-6", "activity-5", "wasGeneratedBy")
# add_edge("entity-7", "activity-6", "wasGeneratedBy")

add_edge("entity-8", "activity-1", "wasGeneratedBy")
add_edge("entity-9", "activity-2", "wasGeneratedBy")
add_edge("entity-10", "activity-3", "wasGeneratedBy")

# unused template edges
# add_edge("entity-11", "activity-4", "wasGeneratedBy")
# add_edge("entity-12", "activity-5", "wasGeneratedBy")
# add_edge("entity-13", "activity-6", "wasGeneratedBy")

# add_edge("entity-7", "entity-4", "wasDerivedFrom")
# add_edge("entity-7", "entity-5", "wasDerivedFrom")
# add_edge("entity-7", "entity-6", "wasDerivedFrom")


print(datetime.now()-timestamp, "(Time used for loading logfile and saving it to the database)")
timestamp = datetime.now()


# === ProvGraph Creation ===

# get all provcards saved in the artifact database
provcards = load_provcards_from_db()

# convert them into a ProvDeck
provdeck = provcards_to_provdeck(provcards)
# save them as a JSON File
to_json(provdeck, "prov/time_series_example/time_series_provdeck.json")

# Convert the Deck into a ProvJSON
provjson = provdeck_to_provjson(provdeck)
# save it as a JSON File
to_json(provjson, "prov/time_series_example/time_series_prov.json")

print(datetime.now()-timestamp, "(Time used for loading ProvCards from the database and ProvDeck and ProvJSON creation)")
timestamp = datetime.now()

# generate the ProvGraph from the ProvJSON file and save it as DOT, PDF, PNG and SVG
visualize_provjson("prov/time_series_example/time_series_prov.json", "prov/time_series_example/time_series_prov")


print(datetime.now()-timestamp, "(Time used for visualization)")
timestamp = datetime.now()
