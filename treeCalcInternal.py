"""treeCalcInternal - internal machinery behind the treeCalc notebook (v03).

This module holds everything the notebook's public camelCase functions rely
on: the TreeInputError / CanonTree classes, the leading-underscore helper
functions, and the private constants. The notebook loads all of it with

    from treeCalcInternal import *

A star-import normally skips names that start with an underscore; the
__all__ list below overrides that, so the underscore names reach the
notebook's namespace (where the public functions, defined in the notebook,
look them up).

Nothing here is meant to be called directly by students - see the notebook
for the public interface and its documentation.

v03: the input validator, public as inputChk through v02, moved here as
_input_chk; the notebook's treeCheck is its public replacement for
validating an input without solving. Everything else is verbatim from v02.
"""
import math
from dataclasses import dataclass

import pandas as pd

__all__ = [
    'TreeInputError',
    'CanonTree',
    '_is_num',
    '_idx_str',
    '_CONTROL_DEFAULTS',
    '_check_controls',
    '_DATA_KEYS',
    '_LABEL_KEYS',
    '_check_paylist',
    '_check_problist',
    '_complete_probs',
    '_infer_chance',
    '_check_sublists',
    '_spec_depth',
    '_spec_get',
    '_build_labels',
    '_input_chk',
    '_at',
    '_reduce',
    '_rollback',
    '_end_payoffs',
    '_path_probs',
    '_map_nested',
    '_apply_utility',
    '_select',
    '_eval_policy',
    '_IDX_NAMES',
    '_label_col',
    '_build_frames',
    '_col_kind',
    '_strategy_dists',
]


class TreeInputError(Exception):
    """Raised when the tree dictionary or controls dictionary is invalid."""


@dataclass(frozen=True)
class CanonTree:
    """Canonical, fully expanded internal form produced by _input_chk.

    stages    : list over stages s = 1..S; entry s-1 is
                  ('D', payoffs)         for a decision stage
                  ('C', probs, payoffs)  for a chance stage
                where payoffs/probs are fully expanded nested lists
                (nesting depth = s: one index per stage down to the branch)
    labels    : per stage, nested branch labels (same shape as payoffs)
    n         : per stage, branch counts (int at stage 1, nested lists deeper)
    realStage : per stage, True if supplied by the user, False if padded
    depth     : number of levels supplied by the user (1-4)
    """
    stages: list
    labels: list
    n: list
    realStage: list
    depth: int


def _is_num(v):
    """True for int/float but not bool (bool is a subclass of int in Python)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _idx_str(key, idx):
    """Node path in the user's 1-based notation, e.g. 'p4[1][2][1]'."""
    return key + ''.join(f'[{c + 1}]' for c in idx)


_CONTROL_DEFAULTS = {'utility': None, 'probTol': 1e-6, 'tieTol': 1e-9}


def _check_controls(controls):
    """Validate the controls dict and fill in defaults."""
    if controls is None:
        controls = {}
    if not isinstance(controls, dict):
        raise TreeInputError('controls must be a dict (or None)')
    unknown = sorted(set(controls) - set(_CONTROL_DEFAULTS))
    if unknown:
        raise TreeInputError(f'controls has unknown key(s) {unknown}; '
                             f'valid keys are {sorted(_CONTROL_DEFAULTS)}')
    ctrl = {**_CONTROL_DEFAULTS, **controls}
    u = ctrl['utility']
    if u is not None and not callable(u):
        ok = (isinstance(u, tuple) and len(u) == 2 and u[0] == 'exp'
              and _is_num(u[1]) and u[1] > 0)
        if not ok:
            raise TreeInputError("controls['utility'] must be None, "
                                 "('exp', R) with R > 0, or a callable")
    for key in ('probTol', 'tieTol'):
        if not _is_num(ctrl[key]) or ctrl[key] < 0:
            raise TreeInputError(f"controls['{key}'] must be a nonnegative number")
    return ctrl


_DATA_KEYS = ['x1', 'p2', 'x2', 'x3', 'p4', 'x4']
_LABEL_KEYS = ['d1', 'e2', 'd3', 'e4']


def _check_paylist(lst, key, idx):
    """Verify a branch payoff list; return it as floats."""
    if not isinstance(lst, list) or len(lst) == 0:
        raise TreeInputError(f'{_idx_str(key, idx)} must be a nonempty list of payoffs')
    for pos, v in enumerate(lst):
        if not _is_num(v):
            raise TreeInputError(f'{_idx_str(key, idx + (pos,))} is {v!r} - '
                                 'payoffs must be numbers')
    return [float(v) for v in lst]


def _check_problist(lst, key, idx):
    """Verify a raw probability list (each value in [0, 1]; the sum is checked later)."""
    if not isinstance(lst, list) or len(lst) == 0:
        raise TreeInputError(f'{_idx_str(key, idx)} must be a nonempty list of probabilities')
    for pos, v in enumerate(lst):
        if not _is_num(v) or v < 0 or v > 1:
            raise TreeInputError(f'{_idx_str(key, idx + (pos,))} = {v!r} is not a '
                                 'probability in [0, 1]')


def _complete_probs(pl, nb, tol, key, idx):
    """Full probability list for a chance node with nb branches.

    Accepts nb probabilities (must sum to 1 within tol) or nb-1 probabilities
    (the last is completed as the complement).
    """
    _check_problist(pl, key, idx)
    s = sum(pl)
    if len(pl) == nb:
        if abs(s - 1.0) > tol:
            raise TreeInputError(f'{_idx_str(key, idx)} sums to {s:g} '
                                 f'(must sum to 1 within tolerance {tol:g})')
        return [float(v) for v in pl]
    if len(pl) == nb - 1:
        rem = 1.0 - s
        if rem < -tol:
            raise TreeInputError(f'{_idx_str(key, idx)} sums to {s:g} > 1 - '
                                 'cannot complete the last probability')
        return [float(v) for v in pl] + [max(rem, 0.0)]
    raise TreeInputError(f'{_idx_str(key, idx)} has {len(pl)} probabilities but the node '
                         f'has {nb} branches (supply {nb} or {nb - 1})')


def _infer_chance(pl, tol, pkey, idx, xkey):
    """Branch count from the probability list alone (payoff [0] shorthand in use):
    the list must then be full and sum to 1."""
    _check_problist(pl, pkey, idx)
    s = sum(pl)
    if abs(s - 1.0) > tol:
        if s < 1.0:
            raise TreeInputError(f'{_idx_str(pkey, idx)}: cannot infer the branch count - '
                                 f'supply full probabilities (these sum to {s:g} < 1) '
                                 f'or an explicit {xkey!r}')
        raise TreeInputError(f'{_idx_str(pkey, idx)} sums to {s:g} '
                             f'(must sum to 1 within tolerance {tol:g})')
    return [float(v) for v in pl]


def _check_sublists(outer, key, idx, want, refnote):
    """Verify a list with exactly one entry per branch of the parent node."""
    if not isinstance(outer, list):
        raise TreeInputError(f'{_idx_str(key, idx)} must be a list ({refnote})')
    if len(outer) != want:
        raise TreeInputError(f'{_idx_str(key, idx)} has {len(outer)} entries but {want} '
                             f'are needed ({refnote})')


def _spec_depth(spec, key):
    """Nesting depth of a label spec (list levels down to the first string)."""
    d, t = 0, spec
    while isinstance(t, list):
        if len(t) == 0:
            raise TreeInputError(f'{key!r} label spec contains an empty list')
        d, t = d + 1, t[0]
    if not isinstance(t, str):
        raise TreeInputError(f'{key!r} labels must be strings')
    return d


def _spec_get(spec, coords, key, node):
    """Fetch a label from a spec using the last len(coords) indices of a branch."""
    t = spec
    for c in coords:
        if not isinstance(t, list) or c >= len(t):
            raise TreeInputError(f'{key!r} label spec does not match the branch counts '
                                 f'at {_idx_str(key, node)}')
        t = t[c]
    if not isinstance(t, str):
        raise TreeInputError(f'{key!r} label spec does not match the branch counts '
                             f'at {_idx_str(key, node)}')
    return t


def _build_labels(counts, spec, key, letter, s):
    """Fully expanded labels for stage s.

    A spec nested d < s deep is broadcast: its last-d indices are matched against
    the last-d indices of every branch (design Section 4.4). Missing labels
    default to 'D1-1', 'E2-1', etc.
    """
    d_spec = _spec_depth(spec, key) if spec is not None else 0
    if spec is not None and d_spec > s:
        raise TreeInputError(f'{key!r} labels are nested {d_spec} deep; at most {s} levels '
                             'are allowed for this stage')

    def rec(cs, idx):
        if isinstance(cs, int):
            out = []
            for b in range(cs):
                node = idx + (b,)
                if spec is None:
                    out.append(f'{letter}{s}-{b + 1}')
                else:
                    out.append(_spec_get(spec, node[-d_spec:], key, node))
            return out
        return [rec(c, idx + (pos,)) for pos, c in enumerate(cs)]

    return rec(counts, ())


def _input_chk(tree, controls=None):
    """Validate and expand a tree dictionary into the canonical form (CanonTree).

    Called by treeCalc, treeCheck, and treeView (public inputChk through v02).
    Raises TreeInputError with a node-specific message on any problem.
    """
    ctrl = _check_controls(controls)
    tol = ctrl['probTol']

    if not isinstance(tree, dict):
        raise TreeInputError('tree must be a dict')
    unknown = sorted(set(tree) - set(_DATA_KEYS) - set(_LABEL_KEYS))
    if unknown:
        raise TreeInputError(f'tree has unknown key(s) {unknown}; '
                             f'valid keys are {_DATA_KEYS + _LABEL_KEYS}')
    if 'x1' not in tree:
        raise TreeInputError("tree must include 'x1' (stage-1 decision payoffs)")

    # depth supplied by the user; deeper keys imply the stages in between
    depth = 1
    if 'p2' in tree or 'x2' in tree:
        depth = 2
    if 'x3' in tree:
        depth = 3
    if 'p4' in tree or 'x4' in tree:
        depth = 4
    if depth >= 2 and 'p2' not in tree:
        raise TreeInputError("'p2' is required whenever stage-2 or deeper keys are supplied")
    if depth >= 4 and 'p4' not in tree:
        raise TreeInputError("'p4' is required whenever stage-4 keys are supplied")

    # ---------- stage 1: decision ----------
    x1 = _check_paylist(tree['x1'], 'x1', ())
    n1 = len(x1)

    # ---------- stage 2: chance ----------
    if depth >= 2:
        p2raw = tree['p2']
        x2raw = tree.get('x2', [0])
        _check_sublists(p2raw, 'p2', (), n1, "one probability list per 'x1' branch")
        zero2 = x2raw == [0]
        if not zero2:
            _check_sublists(x2raw, 'x2', (), n1,
                            "one payoff list per 'x1' branch, or the [0] shorthand")
        p2, x2, n2 = [], [], []
        for i in range(n1):
            if zero2:
                pf = _infer_chance(p2raw[i], tol, 'p2', (i,), 'x2')
                xl = [0.0] * len(pf)
            else:
                xl = _check_paylist(x2raw[i], 'x2', (i,))
                pf = _complete_probs(p2raw[i], len(xl), tol, 'p2', (i,))
            p2.append(pf)
            x2.append(xl)
            n2.append(len(xl))
    else:                                   # pad: null chance nodes
        p2 = [[1.0] for _ in range(n1)]
        x2 = [[0.0] for _ in range(n1)]
        n2 = [1] * n1

    # ---------- stage 3: decision ----------
    if depth >= 3:
        x3raw = tree['x3']
        zero3 = x3raw == [0]
        if zero3 and depth == 4:
            # zero shorthand for a whole decision stage: branch counts from p4
            p4raw = tree['p4']
            _check_sublists(p4raw, 'p4', (), n1, "one entry per 'x1' branch")
            x3, n3 = [], []
            for i in range(n1):
                _check_sublists(p4raw[i], 'p4', (i,), n2[i], 'one entry per stage-2 branch')
                row_x, row_n = [], []
                for j in range(n2[i]):
                    node = p4raw[i][j]
                    if not isinstance(node, list) or len(node) == 0:
                        raise TreeInputError(f"{_idx_str('p4', (i, j))} must be a list with "
                                             'one probability list per stage-3 branch')
                    row_x.append([0.0] * len(node))
                    row_n.append(len(node))
                x3.append(row_x)
                n3.append(row_n)
        elif zero3:                         # 3-level tree, [0] = single pass-through branch
            x3 = [[[0.0] for _ in range(n2[i])] for i in range(n1)]
            n3 = [[1] * n2[i] for i in range(n1)]
        else:
            _check_sublists(x3raw, 'x3', (), n1, "one entry per 'x1' branch")
            x3, n3 = [], []
            for i in range(n1):
                _check_sublists(x3raw[i], 'x3', (i,), n2[i],
                                'one payoff list per stage-2 branch')
                row_x = [_check_paylist(x3raw[i][j], 'x3', (i, j)) for j in range(n2[i])]
                x3.append(row_x)
                n3.append([len(v) for v in row_x])
    else:                                   # pad: single continue branch
        x3 = [[[0.0] for _ in range(n2[i])] for i in range(n1)]
        n3 = [[1] * n2[i] for i in range(n1)]

    # ---------- stage 4: chance ----------
    if depth >= 4:
        p4raw = tree['p4']
        x4raw = tree.get('x4', [0])
        zero4 = x4raw == [0]
        _check_sublists(p4raw, 'p4', (), n1, "one entry per 'x1' branch")
        if not zero4:
            _check_sublists(x4raw, 'x4', (), n1,
                            "one entry per 'x1' branch, or the [0] shorthand")
        p4, x4, n4 = [], [], []
        for i in range(n1):
            _check_sublists(p4raw[i], 'p4', (i,), n2[i], 'one entry per stage-2 branch')
            if not zero4:
                _check_sublists(x4raw[i], 'x4', (i,), n2[i], 'one entry per stage-2 branch')
            pi, xi, ni = [], [], []
            for j in range(n2[i]):
                _check_sublists(p4raw[i][j], 'p4', (i, j), n3[i][j],
                                'one probability list per stage-3 branch')
                if not zero4:
                    _check_sublists(x4raw[i][j], 'x4', (i, j), n3[i][j],
                                    'one payoff list per stage-3 branch')
                pij, xij, nij = [], [], []
                for k in range(n3[i][j]):
                    if zero4:
                        pf = _infer_chance(p4raw[i][j][k], tol, 'p4', (i, j, k), 'x4')
                        xl = [0.0] * len(pf)
                    else:
                        xl = _check_paylist(x4raw[i][j][k], 'x4', (i, j, k))
                        pf = _complete_probs(p4raw[i][j][k], len(xl), tol, 'p4', (i, j, k))
                    pij.append(pf)
                    xij.append(xl)
                    nij.append(len(xl))
                pi.append(pij)
                xi.append(xij)
                ni.append(nij)
            p4.append(pi)
            x4.append(xi)
            n4.append(ni)
    else:                                   # pad: null chance nodes
        p4 = [[[[1.0] for _ in range(n3[i][j])] for j in range(n2[i])] for i in range(n1)]
        x4 = [[[[0.0] for _ in range(n3[i][j])] for j in range(n2[i])] for i in range(n1)]
        n4 = [[[1] * n3[i][j] for j in range(n2[i])] for i in range(n1)]

    # ---------- labels ----------
    labels = [
        _build_labels(n1, tree.get('d1'), 'd1', 'D', 1),
        _build_labels(n2, tree.get('e2'), 'e2', 'E', 2),
        _build_labels(n3, tree.get('d3'), 'd3', 'D', 3),
        _build_labels(n4, tree.get('e4'), 'e4', 'E', 4),
    ]

    return CanonTree(
        stages=[('D', x1), ('C', p2, x2), ('D', x3), ('C', p4, x4)],
        labels=labels,
        n=[n1, n2, n3, n4],
        realStage=[True, depth >= 2, depth >= 3, depth >= 4],
        depth=depth,
    )


def _at(nested, idx):
    """Element of a nested list at an index tuple (0-based)."""
    for c in idx:
        nested = nested[c]
    return nested


def _reduce(vals, kind, probs, tieTol, depth):
    """Reduce the innermost (branch) level of a nested value structure.

    kind 'C': probability-weighted sum, probs mirroring the vals nesting.
    kind 'D': max, plus the 1-based indices of all branches tied within tieTol.
    Returns (reduced values, tie structure); ties are None for 'C'.
    """
    if depth == 1:
        if kind == 'C':
            return sum(p * v for p, v in zip(probs, vals)), None
        best = max(vals)
        ties = [b + 1 for b, v in enumerate(vals) if v >= best - tieTol]
        return best, ties
    out_v, out_t = [], []
    for pos, sub in enumerate(vals):
        v, t = _reduce(sub, kind, probs[pos] if kind == 'C' else None, tieTol, depth - 1)
        out_v.append(v)
        out_t.append(t)
    return out_v, out_t


def _rollback(canon, endvals, tieTol):
    """Generic backward pass over stages.

    endvals: nested end-node values, one per (i, j, k, l) - path payoffs when
    risk neutral, utilities of path payoffs when a utility is active.
    Returns {'y': {s: values of the stage-s nodes}, 'opts': {s: tie lists at
    decision stage s}}; y[1] is the root value, opts[1] the optimal stage-1
    decision(s) (1-based, lowest index first).
    """
    S = len(canon.stages)
    y, opts = {}, {}
    cur = endvals
    for s in range(S, 0, -1):
        stage = canon.stages[s - 1]
        if stage[0] == 'C':
            cur, _ = _reduce(cur, 'C', stage[1], tieTol, s)
        else:
            cur, ties = _reduce(cur, 'D', None, tieTol, s)
            opts[s] = ties
        y[s] = cur
    return {'y': y, 'opts': opts}


def _end_payoffs(canon):
    """Total path payoff x1 + x2 + x3 + x4 at every end node (nested [i][j][k][l])."""
    S = len(canon.stages)

    def rec(s, idx, acc):
        pays = _at(canon.stages[s][-1], idx)      # branch payoffs at this node
        out = []
        for b, xp in enumerate(pays):
            total = acc + xp
            out.append(total if s == S - 1 else rec(s + 1, idx + (b,), total))
        return out

    return rec(0, (), 0.0)


def _path_probs(canon, roll):
    """condProb, onPolicy, pathProb at every end node (nested like the payoffs).

    condProb: product of chance probabilities along the path (any policy).
    pathProb: condProb if every decision on the path is optimal (lowest index
    under ties), else 0. On-policy pathProb sums to 1 over the tree.
    """
    S = len(canon.stages)

    def rec(s, idx, cond, onpol):
        stage = canon.stages[s]
        nb = len(_at(stage[-1], idx))
        if stage[0] == 'C':
            plist = _at(stage[1], idx)
            factors = [(plist[b], True) for b in range(nb)]
        else:
            chosen = _at(roll['opts'][s + 1], idx)[0] - 1    # opts is 1-based by stage
            factors = [(1.0, b == chosen) for b in range(nb)]
        outC, outO, outP = [], [], []
        for b in range(nb):
            f, keep = factors[b]
            c = cond * f
            o = onpol and keep
            if s == S - 1:
                outC.append(c)
                outO.append(o)
                outP.append(c if o else 0.0)
            else:
                rc, ro, rp = rec(s + 1, idx + (b,), c, o)
                outC.append(rc)
                outO.append(ro)
                outP.append(rp)
        return outC, outO, outP

    cond, onpol, pathp = rec(0, (), 1.0, True)
    return {'condProb': cond, 'onPolicy': onpol, 'pathProb': pathp}


def _map_nested(f, nested):
    """Apply f to every leaf of a nested list (or to a scalar)."""
    if isinstance(nested, list):
        return [_map_nested(f, e) for e in nested]
    return f(nested)


def _apply_utility(spec, pathX):
    """Return (u, u_inv) for the utility control.

    ('exp', R): u(x) = 1 - exp(-x/R), with the closed-form inverse
                u_inv(v) = -R ln(1 - v).
    callable:   used as given (must be increasing over the payoff range);
                u_inv by bisection over [min pathX, max pathX] - the CE
                always lies in that range.
    """
    if isinstance(spec, tuple):
        R = float(spec[1])

        def u(x):
            return 1.0 - math.exp(-x / R)

        def u_inv(v):
            return -R * math.log(1.0 - v)

        return u, u_inv

    u = spec
    flat = []

    def collect(t):
        for e in t:
            if isinstance(e, list):
                collect(e)
            else:
                flat.append(e)

    collect(pathX)
    lo, hi = min(flat), max(flat)
    ulo, uhi = u(lo), u(hi)
    if not (_is_num(ulo) and _is_num(uhi)):
        raise TreeInputError('the utility callable must return numbers')
    if uhi < ulo:
        raise TreeInputError('the utility callable must be increasing in the payoff')

    def u_inv(v):
        a, b = lo, hi
        if u(a) >= v:
            return a
        if u(b) <= v:
            return b
        for _ in range(100):
            m = 0.5 * (a + b)
            if u(m) <= v:
                a = m
            else:
                b = m
        return 0.5 * (a + b)

    return u, u_inv


def _select(vals, ties, depth):
    """Pick the policy branch (lowest tied index) at the innermost level."""
    if depth == 1:
        return vals[ties[0] - 1]
    return [_select(v, t, depth - 1) for v, t in zip(vals, ties)]


def _eval_policy(canon, endvals, opts):
    """Node values of a FIXED policy: follow the given optimal decisions but
    aggregate endvals (raw payoffs) - the EV measure of design Section 5.1."""
    S = len(canon.stages)
    y = {}
    cur = endvals
    for s in range(S, 0, -1):
        stage = canon.stages[s - 1]
        if stage[0] == 'C':
            cur, _ = _reduce(cur, 'C', stage[1], 0.0, s)
        else:
            cur = _select(cur, opts[s], s)
        y[s] = cur
    return y


_IDX_NAMES = ['i', 'j', 'k', 'l', 'm', 'n']


def _label_col(canon, s):
    """Label column name for stage s: d1, e2, d3, e4, ..."""
    return ('d' if canon.stages[s - 1][0] == 'D' else 'e') + str(s)


def _build_frames(canon, opts, vals, pathU, pp, ctrl):
    """Assemble the results dictionary of DataFrames (design Section 8).

    opts : tie lists per decision stage (from the deciding rollback)
    vals : ordered {column name: {s: node values}} - {'EV': ...} risk neutral,
           {'EU': ..., 'EV': ..., 'CE': ...} with a utility
    pathU: nested end-node utilities, or None
    """
    S = len(canon.stages)
    stage_rows = {s: [] for s in range(1, S)}
    end_rows = []

    def rec(s, idx, acc, path_labels):
        stage = canon.stages[s - 1]
        kind = stage[0]
        pays = _at(stage[-1], idx)
        probs = _at(stage[1], idx) if kind == 'C' else None
        labs = _at(canon.labels[s - 1], idx)
        for b, xp in enumerate(pays):
            node = idx + (b,)
            cum = acc + xp
            labels_here = {**path_labels, _label_col(canon, s): labs[b]}
            row = {nm: c + 1 for nm, c in zip(_IDX_NAMES, node)}
            row.update(labels_here)
            if kind == 'C':
                row['p' + str(s)] = probs[b]
            row['x' + str(s)] = xp
            if s < S:
                if kind == 'C':
                    row['cumX'] = cum
                for name, y in vals.items():
                    row[name] = _at(y[s + 1], node)   # value of the child node
                if kind == 'D':
                    row['opt'] = (b + 1) in _at(opts[s], idx)
                stage_rows[s].append(row)
                rec(s + 1, node, cum, labels_here)
            else:                                     # last stage: end nodes
                row['pathX'] = cum
                if pathU is not None:
                    row['pathU'] = _at(pathU, idx)[b]
                row['condProb'] = _at(pp['condProb'], idx)[b]
                row['onPolicy'] = _at(pp['onPolicy'], idx)[b]
                row['pathProb'] = _at(pp['pathProb'], idx)[b]
                end_rows.append(row)

    rec(1, (), 0.0, {})

    u = ctrl['utility']
    echo = 'None' if u is None else (f"('exp', {u[1]:g})" if isinstance(u, tuple)
                                     else 'callable')
    iOpt = opts[1][0]
    summ = {'root' + name: y[1] for name, y in vals.items()}
    summ.update({'iOpt': iOpt,
                 'd1Opt': canon.labels[0][iOpt - 1],
                 'depth': canon.depth,
                 'nEnd': len(end_rows),
                 'utility': echo})
    results = {'summary': pd.DataFrame([summ])}
    for s in range(1, S):
        results['stage' + str(s)] = pd.DataFrame(stage_rows[s])
    results['end'] = pd.DataFrame(end_rows)
    return results


def _col_kind(col):
    """Quantity class of a results column: 'p' probability, 'x' payoff-scale,
    'u' utility-scale, or None (indices, labels, flags)."""
    if col in ('EU', 'pathU', 'rootEU'):
        return 'u'
    if col in ('condProb', 'pathProb') or (col[0] == 'p' and col[1:].isdigit()):
        return 'p'
    if col in ('cumX', 'pathX', 'EV', 'CE', 'rootEV', 'rootCE') or \
       (col[0] == 'x' and col[1:].isdigit()):
        return 'x'
    return None


def _strategy_dists(results, compare):
    """Payoff distributions used by riskProfile.

    Returns a list of (label, distribution, is_optimal) - each distribution
    is a pandas Series: index = distinct path payoffs, values = probabilities
    summing to 1. Every stage-1 alternative is evaluated under optimal
    downstream decisions (lowest tied index, matching pathProb).
    """
    end = results['end']
    st1 = results['stage1']
    st3 = results['stage3']
    iOpt = int(results['summary'].iloc[0]['iOpt'])
    # lowest-index optimal stage-3 branch per (i, j)
    kopt = st3[st3['opt']].groupby(['i', 'j'], as_index=False)['k'].min()
    pol = end.merge(kopt, on=['i', 'j', 'k'])

    def dist(i):
        rows = pol[pol['i'] == i]
        d = rows.groupby('pathX')['condProb'].sum().sort_index()
        return d[d > 0]

    if compare:
        return [(r['d1'], dist(int(r['i'])), int(r['i']) == iOpt)
                for _, r in st1.iterrows()]
    return [(results['summary'].iloc[0]['d1Opt'], dist(iOpt), True)]
