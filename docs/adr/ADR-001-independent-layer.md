# ADR-001: Independent layer above local source; no monolithic fork
Status: Accepted (from spec V2.0 §03)
Decision: The SDK is a separate layer. Upstream projects stay as vendored, pinned sources driven through worker adapters.
Trade-off: More processes, but upstream changes stay separate and can be audited.
