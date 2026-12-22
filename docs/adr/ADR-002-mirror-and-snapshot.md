# ADR-002: Independent Git mirror and pinned snapshot
Status: Accepted (spec §03, §06)
Decision: Each upstream gets a mirror, a verified bundle per captured revision, and a detached working copy. A submodule alone is not a backup.
Local deviation (pending owner review): refs/pull/* are excluded from mirrors to bound disk use; branches and tags are kept.
