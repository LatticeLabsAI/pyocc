"""
Topological adjacency graphs (uses networkx, included in the environment).

Run with the `pyocc` conda environment active:

    python examples/05_topology_graph.py
"""

from pyocc.graph import face_adjacency, vertex_adjacency
from pyocc.solid import Solid


def main():
    box = Solid.make_box(10, 20, 30)

    # Faces become nodes; an arc joins two faces that share an edge.
    face_graph = face_adjacency(box)
    face_degrees = [d for _, d in face_graph.degree()]
    print("Face adjacency graph (box)")
    print(f"  faces (nodes)        : {face_graph.number_of_nodes()}")
    print(f"  shared edges (arcs)  : {face_graph.number_of_edges()}")
    print(f"  neighbours per face  : {min(face_degrees)}..{max(face_degrees)}")

    # Vertices become nodes; an arc joins two vertices sharing an edge.
    vertex_graph = vertex_adjacency(box)
    vertex_degrees = [d for _, d in vertex_graph.degree()]
    print("\nVertex adjacency graph (box)")
    print(f"  vertices (nodes)     : {vertex_graph.number_of_nodes()}")
    print(f"  box edges (arcs)     : {vertex_graph.number_of_edges()}")
    print(f"  edges per vertex     : {min(vertex_degrees)}..{max(vertex_degrees)}")


if __name__ == "__main__":
    main()
