The MCP `analyze` tool now limits partition enumeration when the exact
dynamic program falls back to a sweep. The limit covers all tied specified
states in the call. Check the partition count before using `confirm_large=true`
to allow the full fallback.
