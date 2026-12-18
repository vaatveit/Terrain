Straight-line checks (2026-12-17/18). Throwaway, like the other spikes. Each takes world names
without the `world_` prefix, e.g. `42_f` or `42_g`, from `C:\Projects\Data`.

    seam.py 42_g     rainfall and every other layer: a line along the grid's 30 icosahedron
                     edges, against six randomly turned copies of those lines
    wedge.py 42_g    every layer: the step between neighbours whose nearest plate-edge cells lie
                     far apart (a wedge line), against the same cell's other neighbours
    wedge2.py 42_g   the same across the old plates' wedge lines
    render.py        cube-face pictures of every layer (flat faces: a straight line on the globe
                     is straight there)
    fixcheck_*.py    before/after checks of the fixes on a saved world

`evidence/` holds the pictures from the review of the `_f` worlds.
