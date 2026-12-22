"""Independent evaluator and safety gates (stage S07, spec section 14).

The evaluator never trains, never reads optimizer state and is the only role allowed to read
sealed holdouts. Nothing here runs a real benchmark or model; scorers operate on recorded outputs.
"""
