# SAT Boolean Space Visualizations

These images were generated with `python3 scripts/visualize_sat_boolean_space.py`.

## Files

1. `01_boolean_cube_overview.png` - Boolean cube overview with clause, decision, learned cut, and candidate witnesses.
2. `02_clause_decision_implication_conflict.png` - Four-panel view of clause cuts, decisions, BCP implications, and conflicts.
3. `03_resolution_learning_projection.png` - Resolution as projecting a conflict across both values of a resolved variable.
4. `04_cdcl_flow.png` - CDCL flow from search to conflict analysis, learned clauses, and refined space.

## Conceptual takeaway

Decisions select subspaces, clauses remove forbidden minterms/subcubes, BCP forces smaller subspaces,
conflicts prove the current subspace is empty, resolution explains the conflict with fewer variables,
and learned clauses permanently cut away the impossible region.
