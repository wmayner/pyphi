`pyphi.graph.is_dag`, `simple_cycles`, `in_degree` and `out_degree` are gone. With
`graph = substrate.to_networkx()`, use `networkx.is_directed_acyclic_graph(graph)`,
`networkx.simple_cycles(graph)`, `graph.in_degree` and `graph.out_degree`.
