"""
Search tree for the shelter assignment (Phase 1 of the visualizer).

The tree is rebuilt from the trace that csp.py records while it solves, so every
dot is a decision the solver really made:

    one dot per TRY record (one placement tried)
    columns     search depth: column d holds the d-th placement on a branch
    branches    run downwards; a dot's parent is the placement that was on the
                current branch when it was tried
    totals      dots = stats["tries"], dead ends = stats["wipeouts"],
                pruned = stats["bound_prunes"]

Greedy assignment has no alternatives, so its trace makes a single path.

Dot styles at a trace position (the first `pos` records have been replayed):
    root      the start of the search
    trying    the placement being tested right now
    path      a placement on the current branch (orange)
    faded     a placement whose subtree has been abandoned (undone)
    dead      a placement after which some animal had no shelter left
    pruned    a candidate cut by the bound (it cannot beat the best so far)
    rejected  a candidate refused by can_accept (a safety net)
    solution  a complete assignment
    complete  a placement on the path to the best complete assignment so far

Link styles: each placement's link to its parent is drawn as one of
    path       current branch (orange, 2 px)
    complete   path to the best complete assignment so far (green, 2 px)
    faded      undone branch (grey, 1 px)
    edge       ordinary placement link (dark blue-grey, 1 px)

The green path marks the best complete assignment found in the records shown.
Long replays can show selected branches, preserving the original trace positions.

Tk drawing lives in TreeCanvas. Coordinates are whole pixels so lines stay
crisp. Each link has one item per layer, and only the item for the current
style is shown, so the stacking order never changes while the tree plays.
"""

from math import ceil

from csp import (TRACE_TRY, TRACE_ASSIGN, TRACE_PRUNE, TRACE_WIPEOUT,
                 TRACE_REJECT, TRACE_UNDO, TRACE_SOLUTION)

TREE_NODE_LIMIT = 3000          # larger trees are cut off, and the view says so
PRUNED_BRANCH_SAMPLES = 8       # at most one rejected branch per interval of a long trace

_UNSET = object()

# Link layers, from the bottom of the stack to the top
LINK_LAYERS = (
    ("faded", "faded", 1),          # (layer name, colour key, width)
    ("edge", "edge", 1),
    ("complete", "good", 2),
    ("path", "path", 2),
)


class TreeNode:
    """One placement tried by the solver (or the root)."""

    def __init__(self, nid, parent, depth, animal_id, shelter_id, created):
        self.id = nid
        self.parent = parent
        self.children = []
        self.depth = depth
        self.animal_id = animal_id
        self.shelter_id = shelter_id
        self.created = created          # trace index of the TRY (or ASSIGN) record
        self.placed_at = None           # trace index of the ASSIGN record
        self.resolved_at = None         # trace index of a PRUNE or REJECT record
        self.resolved_as = None         # "pruned" or "rejected"
        self.dead_at = None             # trace index of a WIPEOUT record
        self.solution_at = None         # trace index of a SOLUTION record
        self.undone_at = None           # trace index of the UNDO record
        self.end_at = None              # trace end, if the search finished with it in place
        self.row = 0.0                  # vertical position in leaf rows (layout)


def _trace_placements(trace):
    """Yield each event's original placement index and the current branch."""
    pending = None
    path = []
    for index, event in enumerate(trace):
        kind = event[0]
        if kind == TRACE_TRY:
            pending = index
            placement = index
        elif kind == TRACE_ASSIGN:
            placement = (pending if pending is not None and trace[pending][1:3] == event[1:3]
                         else index)
            path.append(placement)
            pending = None
        elif kind in (TRACE_PRUNE, TRACE_REJECT):
            placement = pending
            pending = None
        elif kind == TRACE_UNDO:
            placement = path.pop() if path else None
        else:
            placement = path[-1] if path else None
        yield index, placement, path


def _selected_events(trace, preview_events):
    """Select real branches and all their events, including how they ended."""
    retained = set(range(preview_events))
    remaining = len(trace) - preview_events
    stride = max(1, (remaining + PRUNED_BRANCH_SAMPLES - 1) // PRUNED_BRANCH_SAMPLES)
    next_sample = preview_events
    for index, placement, path in _trace_placements(trace):
        kind = trace[index][0]
        if kind == TRACE_SOLUTION:
            retained.update(path)
        elif index >= next_sample and kind in (TRACE_PRUNE, TRACE_REJECT, TRACE_WIPEOUT):
            retained.update(path)
            if placement is not None:
                retained.add(placement)
            bucket = (index - preview_events) // stride
            next_sample = preview_events + (bucket + 1) * stride

    # Ancestors of every kept placement are also kept. Omitting the intervening
    # branches therefore leaves the same parent-child relationships in the tree.
    return ((index, trace[index]) for index, placement, _ in _trace_placements(trace)
            if placement in retained)


class SearchTree:
    def __init__(self, trace, limit=TREE_NODE_LIMIT, *, record_limit=None, compact_after=None):
        """Build a full tree or keep selected branches after the detailed opening."""
        self.nodes = []
        self.total_records = len(trace)
        self.cut_pos = len(trace)       # records the tree covers
        self.truncated = False
        self.sampled = compact_after is not None and compact_after < len(trace)
        self.tries = 0
        self.solution_nodes = []        # complete assignments, in the order found
        self.root = self._add(None, 0, None, None, -1)
        self.root.placed_at = -1
        self._path = [self.root]        # placements on the current branch, root first
        self._pending = None            # the TRY that is not resolved yet
        if record_limit is not None and record_limit < self.cut_pos:
            self._cut(max(0, record_limit))
        events = (_selected_events(trace, compact_after) if self.sampled else enumerate(trace))
        self._build(events, limit)
        self._finish(trace)
        self.max_depth = max(node.depth for node in self.nodes)
        self._layout()

    # ----- building -----

    def _add(self, parent, depth, animal_id, shelter_id, created):
        node = TreeNode(len(self.nodes), parent, depth, animal_id, shelter_id, created)
        self.nodes.append(node)
        if parent is not None:
            parent.children.append(node)
        return node

    def _cut(self, index):
        self.truncated = True
        self.cut_pos = index

    def _build(self, events, limit):
        for index, (kind, aid, sid, _cost) in events:
            if index >= self.cut_pos:
                return

            if kind == TRACE_TRY:
                if len(self.nodes) >= limit:
                    self._cut(index)
                    return
                self.tries += 1
                self._pending = self._add(self._path[-1], len(self._path), aid, sid, index)

            elif kind == TRACE_ASSIGN:
                node = self._pending
                if node is None or node.animal_id != aid or node.shelter_id != sid:
                    # Greedy has no TRY records, so each placement is its own dot
                    if len(self.nodes) >= limit:
                        self._cut(index)
                        return
                    node = self._add(self._path[-1], len(self._path), aid, sid, index)
                node.placed_at = index
                self._path.append(node)
                self._pending = None

            elif kind in (TRACE_PRUNE, TRACE_REJECT):
                if self._pending is not None:
                    self._pending.resolved_at = index
                    self._pending.resolved_as = "pruned" if kind == TRACE_PRUNE else "rejected"
                self._pending = None

            elif kind == TRACE_WIPEOUT:
                self._path[-1].dead_at = index

            elif kind == TRACE_UNDO:
                if len(self._path) > 1:
                    self._path.pop().undone_at = index

            elif kind == TRACE_SOLUTION:
                node = self._path[-1]
                if node is not self.root:
                    node.solution_at = index
                    self.solution_nodes.append(node)

    def _finish(self, trace):
        """Marks what the trace leaves behind. Placements still on the branch when
        the trace ends are finished, not current. Greedy never undoes anything, so
        its single chain is a complete assignment once the trace ends."""
        for node in self._path[1:]:
            node.end_at = len(trace)
        if self.tries == 0 and len(self._path) > 1 and not self.truncated:
            last = self._path[-1]
            last.solution_at = last.placed_at
            self.solution_nodes.append(last)

    def _layout(self):
        """Each leaf gets its own row, in depth-first order. A branch sits at the
        middle of its children's rows, so each subtree stays together."""
        order = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            order.append(node)
            stack.extend(reversed(node.children))
        self.leaf_count = 0
        for node in order:
            if not node.children:
                node.row = float(self.leaf_count)
                self.leaf_count += 1
        for node in reversed(order):
            if node.children:
                node.row = sum(c.row for c in node.children) / len(node.children)

    # ----- replay -----

    def style(self, node, pos):
        """Dot style of one node after the first `pos` records, or None if not yet drawn."""
        if node.created >= pos:
            return None
        if node is self.root:
            return "root"
        if node.solution_at is not None and node.solution_at < pos:
            return "solution"
        if node.resolved_at is not None:
            return node.resolved_as if node.resolved_at < pos else "trying"
        if node.placed_at is None or node.placed_at >= pos:
            return "trying"
        if node.dead_at is not None and node.dead_at < pos:
            return "dead"
        if node.undone_at is not None and node.undone_at < pos:
            return "faded"
        if node.end_at is not None and node.end_at <= pos:
            return "faded"
        return "path"

    def best_node(self, pos):
        """The complete assignment found most recently by pos, or None."""
        best = None
        for node in self.solution_nodes:
            if node.solution_at < pos:
                best = node
        return best

    def best_path_ids(self, pos):
        """Ids of the placements on the path to the best complete assignment."""
        ids = set()
        node = self.best_node(pos)
        while node is not None and node is not self.root:
            ids.add(node.id)
            node = node.parent
        return ids

    def full_snapshot(self, pos):
        """Returns (dots, links, counts) after the first `pos` records.
        dots maps node id to a dot style, links maps node id to a link style
        (the link from its parent). Nodes not yet drawn are left out of both.
        counts holds the totals shown in the panel."""
        pos = max(0, min(pos, self.cut_pos))
        on_best = self.best_path_ids(pos)
        dots = {}
        links = {}
        counts = {"tries": 0, "dead": 0, "pruned": 0, "rejected": 0,
                  "solutions": 0, "deepest": 0}
        buckets = {"dead": "dead", "pruned": "pruned", "rejected": "rejected",
                   "solution": "solutions"}
        for node in self.nodes:
            style = self.style(node, pos)
            if style is None:
                continue
            if style in ("path", "faded") and node.id in on_best:
                style = "complete"
            dots[node.id] = style
            if node is self.root:
                continue
            counts["tries"] += 1
            counts["deepest"] = max(counts["deepest"], node.depth)
            if style in buckets:
                counts[buckets[style]] += 1
            if node.id in on_best:
                link = "complete"
            elif style == "path":
                link = "path"
            elif style == "faded":
                link = "faded"
            else:
                link = "edge"
            links[node.id] = link
        return dots, links, counts

    def snapshot(self, pos):
        """Returns (styles, counts). styles is indexed by node id (None = not drawn yet)."""
        dots, _links, counts = self.full_snapshot(pos)
        return [dots.get(node.id) for node in self.nodes], counts


class TreeCanvas:
    """Draws a SearchTree on a Tk canvas of `width` x `height` pixels.
    Items are created once. show() changes only the items whose style changed."""

    PAD_X = 18                  # room for the first and last column
    PAD_TOP = 22                # room for the column labels
    PAD_BOTTOM = 10

    def __init__(self, canvas, tree, colors, width, height, label_font):
        self.cv = canvas
        self.tree = tree
        self.c = colors
        self.width = width
        self.height = height
        self._dot_shown = {}
        self._link_shown = {}
        self._pos = None
        self._counts = None
        self._xy = {}
        self._dots = {}
        self._links = {}
        self._place(label_font)

    def _place(self, label_font):
        tree, cv, c = self.tree, self.cv, self.c
        cols = max(1, tree.max_depth)
        usable_w = self.width - 2 * self.PAD_X
        usable_h = self.height - self.PAD_TOP - self.PAD_BOTTOM
        col_w = usable_w / cols
        spacing = usable_h / max(1, tree.leaf_count)
        self.r = max(1.5, min(4.0, spacing * 0.42))

        # Column guides and labels. The end labels are anchored inside the canvas
        # so they are never clipped.
        label_step = max(1, ceil(23 / col_w))
        for d in range(cols + 1):
            x = round(self.PAD_X + d * col_w)
            cv.create_line(x, self.PAD_TOP - 2, x, self.height - self.PAD_BOTTOM,
                           fill=c["guide"])
            if d == 0:
                cv.create_text(2, 3, text="start", anchor="nw", fill=c["muted"],
                               font=label_font)
            elif d == cols or (d % label_step == 0 and cols - d >= label_step):
                cv.create_text(x, 3, text=f"#{d}", anchor="n", fill=c["muted"],
                               font=label_font)

        for node in tree.nodes:
            x = round(self.PAD_X + node.depth * col_w)
            y = round(self.PAD_TOP + (node.row + 0.5) * spacing)
            self._xy[node.id] = (x, y)

        # Links first, one item per layer, so the dots are drawn on top of them
        for layer, _colour, width in LINK_LAYERS:
            for node in tree.nodes:
                if node.parent is None:
                    continue
                px, py = self._xy[node.parent.id]
                x, y = self._xy[node.id]
                item = cv.create_line(px, py, x, y, fill=self._link_colour(layer),
                                      width=width, capstyle="round", state="hidden")
                self._links.setdefault(node.id, {})[layer] = item

        for node in tree.nodes:
            x, y = self._xy[node.id]
            self._dots[node.id] = cv.create_oval(x, y, x, y, fill="", outline="",
                                                 state="hidden")

    def _link_colour(self, layer):
        for name, colour_key, _width in LINK_LAYERS:
            if name == layer:
                return self.c[colour_key]
        raise KeyError(layer)

    def _look(self, style):
        """(fill, outline, outline width, radius) for one dot style."""
        c, r = self.c, self.r
        return {
            "root":     (c["root"], "", 0, r + 1.5),
            "trying":   (c["bg"], c["trying"], 1.5, r),
            "path":     (c["path"], "", 0, r + 0.5),
            "complete": (c["good"], "", 0, r + 0.5),
            "faded":    (c["faded"], "", 0, r),
            "dead":     (c["dead"], "", 0, r + 0.5),
            "pruned":   (c["bg"], c["muted"], 1, max(1.0, r - 0.5)),
            "rejected": (c["bg"], c["dead"], 1, max(1.0, r - 0.5)),
            "solution": (c["good"], c["bg"], 1, r + 2),
        }[style]

    def _apply_dot(self, node, style):
        cv = self.cv
        dot = self._dots[node.id]
        if style is None:
            cv.itemconfigure(dot, state="hidden")
            return
        x, y = self._xy[node.id]
        fill, outline, width, rad = self._look(style)
        cv.coords(dot, x - rad, y - rad, x + rad, y + rad)
        cv.itemconfigure(dot, state="normal", fill=fill, outline=outline, width=width)

    def _apply_link(self, node, style):
        items = self._links.get(node.id)
        if items is None:
            return
        for layer, item in items.items():
            self.cv.itemconfigure(item, state="normal" if layer == style else "hidden")

    def show(self, pos):
        """Draws the tree after the first `pos` records. Returns the panel counts."""
        pos = max(0, min(pos, self.tree.cut_pos))
        if pos == self._pos and self._counts is not None:
            return self._counts
        dots, links, counts = self.tree.full_snapshot(pos)
        for node in self.tree.nodes:
            style = dots.get(node.id)
            if self._dot_shown.get(node.id, _UNSET) != style:
                self._dot_shown[node.id] = style
                self._apply_dot(node, style)
            link = links.get(node.id)
            if self._link_shown.get(node.id, _UNSET) != link:
                self._link_shown[node.id] = link
                self._apply_link(node, link)
        self._pos = pos
        self._counts = counts
        return counts
