from py2neo import Graph, Node, Relationship
import json
import networkx as nx
import matplotlib.pyplot as plt

# Connect to Neo4j Aura
graph = Graph(
    "neo4j+s://48b811b6.databases.neo4j.io",
    auth=("neo4j", "RhftLrKGmvN8tDvE2J5RpW8p1DoyICLkJeelVSsN2fE"),
    name="neo4j"
)

# Load flattened JSON
with open("/home/ubuntu/CFA_project/subtopic_metadata_mapping.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Clear existing DB
graph.delete_all()

for row in data:
    module_name = row.get("Module")
    module_title = row.get("Module Title", "")
    topic_name = row.get("Topic")
    subtopic_name = row.get("Subtopic")
    lo_desc = row.get("Learning Outcome")
    topic_text = row.get("Text", "")  # Text belongs to Topic now
    topic_start = row.get("Start Page")
    topic_end = row.get("End Page")
    meta_data = row.get("Metadata", {})

    # Create Module node (merge on name)
    module_node = Node("Module", name=module_name, title=module_title)
    graph.merge(module_node, "Module", "name")

    # Create Topic node (merge on name)
    topic_node = Node(
        "Topic",
        name=topic_name,
        text=topic_text,
        start_page=topic_start,
        end_page=topic_end,
    )
    graph.merge(topic_node, "Topic", "name")

    # Create Subtopic node (merge on name)
    subtopic_node = Node("Subtopic", name=subtopic_name)
    graph.merge(subtopic_node, "Subtopic", "name")

    # Relationships
    graph.merge(Relationship(module_node, "HAS_TOPIC", topic_node))
    graph.merge(Relationship(topic_node, "HAS_SUBTOPIC", subtopic_node))

    # Learning Outcome nodes connected to Topic
    if lo_desc:
        lo_node = Node("LearningOutcome", description=lo_desc)
        graph.merge(lo_node, "LearningOutcome", "description")
        graph.merge(Relationship(topic_node, "HAS_LO", lo_node))

    # Metadata node linked to Subtopic
    if meta_data:
        flat_meta = {}
        for k, v in meta_data.items():
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    flat_meta[f"{k}_{sub_k}"] = sub_v
            else:
                flat_meta[k] = v

        # Convert lists to comma-separated strings
        for k, v in flat_meta.items():
            if isinstance(v, list):
                flat_meta[k] = ", ".join(str(x) for x in v)

        meta_node = Node("Metadata", **flat_meta)
        unique_key = list(flat_meta.keys())[0]
        graph.merge(meta_node, "Metadata", unique_key)
        graph.merge(Relationship(subtopic_node, "HAS_METADATA", meta_node))

print("✅ Knowledge Graph created successfully in Neo4j Aura!")

# # Visualization
# print("📊 Visualizing Knowledge Graph...")

# query = """
# MATCH (a)-[r]->(b)
# RETURN a, r, b LIMIT 50
# """
# results = graph.run(query)

# G = nx.DiGraph()

# for record in results:
#     a = record["a"]
#     b = record["b"]
#     r = record["r"]

#     a_label = f"{list(a.labels)[0]}: {a['name'] if 'name' in a else a.get('description', '')}"
#     b_label = f"{list(b.labels)[0]}: {b['name'] if 'name' in b else b.get('description', '')}"

#     G.add_node(a_label)
#     G.add_node(b_label)
#     G.add_edge(a_label, b_label, label=r.__class__.__name__)

# pos = nx.spring_layout(G, k=0.5)
# plt.figure(figsize=(14, 9))
# nx.draw(G, pos, with_labels=True, node_color="lightblue", font_size=9, edge_color="gray")
# nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, 'label'))
# plt.title("Knowledge Graph Visualization")
# plt.show()
