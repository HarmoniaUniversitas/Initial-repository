"""
ARC solver skeleton for HU-PR-01 (Phase 3 work in progress).

What changed in this commit: this file used to live at the repository
root as ``ARC SOLVER`` (no extension, unimportable) and imported a
``metrics`` module that did not exist, so nothing in the ARC portion
could be imported at all. It now lives here, imports
``experiments.metrics``, and its object extraction is real
(4-connected components over non-zero cells, no external dependencies).

What is still a stub: ``propose_transformation`` returns the input
unchanged. A real solver — the Phase 3 mandate in
``.github/INTEGRATION_COMPLETE.md`` is baseline coherence on 5+ tasks —
is a separate commit. The current candidate is an external open solver
(arc-dsl for a harness smoke test; an LLM program-synthesis solver for
the real run). Do not mistake this file for a solver.
"""

import numpy as np

from experiments.metrics import centroid_error, compute_psi, iou_score


class ARCSolver:
    def __init__(self, task_data):
        self.task = task_data
        # First training pair only, as before. A real solver must use
        # all training pairs and the test input; this is a skeleton.
        self.input_grid = np.array(task_data["train"][0]["input"])
        self.output_grid = np.array(task_data["train"][0]["output"])

    def extract_objects(self, grid):
        """4-connected components over non-zero cells.

        Returns a list of objects; each object is a list of (row, col)
        cells. Deterministic, no dependencies.
        """
        grid = np.asarray(grid)
        seen = np.zeros(grid.shape, dtype=bool)
        objects = []
        rows, cols = grid.shape
        for r in range(rows):
            for c in range(cols):
                if grid[r, c] == 0 or seen[r, c]:
                    continue
                # BFS from (r, c) over same-colour neighbours.
                colour = grid[r, c]
                stack = [(r, c)]
                seen[r, c] = True
                obj = []
                while stack:
                    cr, cc = stack.pop()
                    obj.append((cr, cc))
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if (
                            0 <= nr < rows
                            and 0 <= nc < cols
                            and not seen[nr, nc]
                            and grid[nr, nc] == colour
                        ):
                            seen[nr, nc] = True
                            stack.append((nr, nc))
                objects.append(obj)
        return objects

    def propose_transformation(self, psi):
        """STUB: returns the input unchanged.

        Lambda (Λ) impulse (intended): if psi is high, follow geometric
        symmetry; if psi is low, explore colour-mapping or scaling.
        Not implemented — see module docstring.
        """
        return self.input_grid.copy()

    def step(self, current_psi):
        """A single iteration of the Master of Harmony loop."""
        candidate = self.propose_transformation(current_psi)
        match = iou_score(candidate, self.output_grid)
        error = centroid_error(
            self.extract_objects(candidate),
            self.extract_objects(self.output_grid),
        )
        return candidate, match, error
