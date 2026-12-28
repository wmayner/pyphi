"""What the API reference leaves out."""

# Submodules that only PyPhi itself uses. The page of their package doesn't list them,
# so Sphinx generates no pages for them. If a package makes one of their functions or
# classes public, that name needs an entry of its own in docs/reference/api.md.
INTERNAL_MODULES = frozenset(
    {
        "pyphi.cache.cache_utils",
        "pyphi.cache.content",
        "pyphi.cache.disk",
        "pyphi.cache.policy",
        "pyphi.cache.registry",
        "pyphi.campaign.backends.base",
        "pyphi.campaign.campaign",
        "pyphi.campaign.collector",
        "pyphi.campaign.integrity",
        "pyphi.campaign.plan",
        "pyphi.campaign.runner",
        "pyphi.campaign.shards",
        "pyphi.campaign.store",
        "pyphi.conf.constraints",
        "pyphi.conf.registered",
        "pyphi.display.numbers",
        "pyphi.display.provenance",
        "pyphi.display.render",
        "pyphi.display.tables",
        "pyphi.mcp.agents",
        "pyphi.mcp.content",
        "pyphi.mcp.install",
        "pyphi.mcp.prompts",
        "pyphi.mcp.registry",
        "pyphi.mcp.resources",
        "pyphi.mcp.server",
        "pyphi.models.fmt",
        "pyphi.models.frozen",
        "pyphi.models.pandas",
        "pyphi.parallel.backends",
        "pyphi.parallel.chunking",
        "pyphi.parallel.sampling",
        "pyphi.parallel.scheduler",
        "pyphi.serialize.arrays",
        "pyphi.serialize.convert",
        "pyphi.serialize.frames",
        "pyphi.serialize.schema",
        "pyphi.visualize.ces",
        "pyphi.visualize.render",
        "pyphi.visualize.results",
    }
)

# The page of a class shows the methods that it inherits, except those of these classes.
UNLISTED_BASES = (
    # Python's own
    "object",
    "BaseException",
    "Enum",
    "Handler",
    "Mapping",
    "Sequence",
    "dict",
    "float",
    "frozenset",
    "int",
    "str",
    "tuple",
    # Used by PyPhi itself
    "HasProvenance",
    "Orderable",
    "OrderableByPhi",
)
