import re
from graphviz import Source
from prov.model import ProvDocument
from prov.dot import prov_to_dot
from datetime import datetime



def visualize_provjson(json_file_path, output_base_name='prov_graph'):
    """
    Loads a W3C PROV JSON file, converts it into a
    PROV document and exports the visualization as PNG, SVG and PDF.
    """
    
    timestamp = datetime.now()
    with open(json_file_path, 'r') as f:
        doc = ProvDocument.deserialize(content=f.read(), format='json')

    dot = prov_to_dot(doc)

    node_to_title = {}

    for node in dot.get_nodes():
        node_name = node.get_name()

        if node_name.startswith("ann"):
            label_content = node.get_label() or ""
            match = re.search(r'prov:label</TD>\s*<TD[^>]*>(.*?)</TD>', label_content, re.DOTALL)
            if match:
                full_path = match.group(1).strip()
                filename = full_path.split('/')[-1]

                target_node = node_name.replace("ann", "n")
                node_to_title[target_node] = filename

    for node in dot.get_nodes():
        node_name = node.get_name()

        if node_name in node_to_title:
            clean_title = node_to_title[node_name]
            node.set_label(f'<<TABLE BORDER="0" CELLBORDER="0"><TR><TD><B>{clean_title}</B></TD></TR></TABLE>>')

    dot_file = f"{output_base_name}.dot"
    dot.write(dot_file)
    print(f"DOT file successfully created: {dot_file}")

    src = Source.from_file(dot_file)
    print(datetime.now()-timestamp, "(Time used for DOT file creation)")
    timestamp = datetime.now()
    for fmt in ['png', 'svg', 'pdf']:  #
        src.format = fmt
        cleanup_file = True if fmt == 'pdf' else False
        src.render(filename=output_base_name, cleanup=cleanup_file)
        print(f"{fmt.upper()} file successfully created: {output_base_name}.{fmt}")
        print(datetime.now()-timestamp, f"(Time used for {fmt.upper()} creation)")
        timestamp = datetime.now()
