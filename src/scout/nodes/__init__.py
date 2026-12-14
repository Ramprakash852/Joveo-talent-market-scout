"""Graph nodes, one module per stage of the agent.

clarify  intake and the clarification pause      search   planning, the plan review, fetching
analyse  reading postings and the market numbers   brief    framing, writing, checking, rendering

The routing between them lives in graph.py and routing.py: each node returns a state update, and
the graph's conditional edges decide the next step.
"""
