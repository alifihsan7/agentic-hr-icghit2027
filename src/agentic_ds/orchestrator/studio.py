"""Entri LangGraph Studio (`langgraph dev`, lihat langgraph.json). Platform mengurus persistensi, jadi graf tanpa checkpointer dan tanpa agen."""
from agentic_ds.orchestrator.graph import build_graph

graph = build_graph(without_checkpointer=True)
