Code for the paper "A brief initiation to quantum graphs".

- qspace.py: module implementing the finite quantum spaces V, with their multimatrix basis
  and canonical trace psi, the quantum graphs as matrices d in M_N(C), the 4 basic operations
  (composition, adjoint, Hadamard product, #), the degree and the Laplacian, the isomorphism
  (M_N(C), o, #) = C(V) x C(V)^op, plus shared helpers.
- planar.py: the 2-boxes, with caps, cups, the rotation, the Jones projection and the Hadamard product, section 3.
- simplex.py: the simplex, and the complements of simple real graphs without loops, sections 2, 8, 9.
- weyl.py: the Weyl-Cayley graphs, the quantum square on M_2, the Weyl cycle, sections 4, 6, 7.
- fusscatalan.py: the Markov inclusions, the biprojections E_W, the endpoints, and the Fuss-Catalan counts, section 3.
- products.py: the direct, Cartesian and lexicographic products of quantum graphs, and the complement
  argument for C_m o K_W, section 4.
- rigidity.py: the Weyl-Cayley graphs having no quantum symmetry, their symmetry groups Z_n^2 x| Z_2,
  the colored Cayley graphs of finite groups, and the graphs on 4 vertices with automorphism group Z_2^2,
  which all have quantum symmetry, sections 3, 4.
- reflection.py: the oriented cycles, the quantum reflection groups H_N^{s+} and their fusion rules, section 4.
- twisting.py: the Weyl-Cayley graphs as twists of the Cayley graphs of Z_n^2, and the quantum torus over M_3,
  whose quantum symmetry group is a twist of S_3 wr Z_2, with its exact block decomposition, section 4
  (runs about a minute).
- diagrams.py: the homomorphism counts hom(F,X), walks, cycles, the drawings of small graphs, up to
  relabeling and reflection, the tree with 2 planar drawings giving different values, section 5, and the
  spider with 12 paths whose 2 inequivalent drawings give the same values over M_2, section 10.
- distance.py: the distance between projections, the Kuperberg-Weaver formula, and a signed 4-cycle, section 5.
- bipartite.py: the bipartite quantum graphs, regular and non-regular, section 5.
- heat.py: the Laplacian as a Lindblad generator, the heat flow, its examples (depolarizing, Pauli, dephasing),
  the heat traces and their large time behavior, section 6.
- cycles.py: the quantum graphs over M_n, the quantum cycles, the complete bipartite quantum graphs, trees,
  and an exact rational Kirchhoff number, section 7.
- trees.py: the quantum incidence map and the quantum matrix-tree theorem, section 8.
- colorings.py: the quantum Hoffman bounds, regular and non-regular, and the coloring of the quantum
  torus, and the 2 sizes of a projection, section 9.
- planarity.py: the quantum graphs over M_2, the Colin de Verdiere invariant, hom(F,X) over the drawings of
  K_4, K_3,3, K_5, compared with the drawings up to relabeling and reflection, section 10 (runs a few minutes).
- extremal.py: the trace formulas, the quantum Mantel theorem and its equality cases, the random quantum
  graphs, and a connected graph over M_4 whose clique number does not control the edges, section 11.
- networks.py: Thomson, Rayleigh, Foster and transfer current theorems, section 12.
- laplacian.py: positivity of the Laplacian, spectral bounds, both halves of the Cheeger inequality, sections 6, 8.
- walks.py: the random walk, its oscillation on bipartite graphs, section 12, and the components of the
  Weyl cycle, section 6.
- pictures.py: the data shown in the figures and tables, all sections, from the small quantum spaces
  and the Weyl matrices to the heat traces, the Hoffman bounds, the semicircle histogram and the random walks.

Each program is run with "python3 name.py", and writes its results to name.log.
