# ADR-009: Parallel multi-agent delivery of independent stages
Status: Accepted by owner instruction (2026-12-22)
Context: The owner asked for 5+ agents to build the design in parallel and to acquire all repositories now.
Decision: After the S00 foundation, stages with disjoint scope paths (S01, S02, S03, S04, S05, S07) are built concurrently by separate agents against the shared S00 contracts. Each agent produces its own stage reports. No agent writes a PASS gate for its own stage.
Risk: The spec's strict sequence (S03 needs S02, S04 needs S03, ...) is relaxed. Integration is re-verified when the stages are reconciled. Gates stay un-passed until independent review.
