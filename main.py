#!/usr/bin/env python3
"""Lights Out Puzzle Blitz - exact solver (light chasing, basis probing).

Chasing the lights down forces every row's presses from the row above, so
a board is solved once its first row's presses are known.  The last row's
residual light pattern is an affine function of those presses; probing the
chase with the zero vector and each unit vector (C+1 chases of pure int
row operations) yields the small GF(2) system for the first row.  Boards
are transposed first when that makes the top row shorter.
"""
import sys, os, glob


def read_input():
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            return f.read(), None
    ins = sorted(glob.glob('/input/*.in'))
    if len(ins) == 1:
        with open(ins[0]) as f:
            data = f.read()
        stem = os.path.splitext(os.path.basename(ins[0]))[0]
        return data, '/output/%s.out' % stem
    return sys.stdin.read(), None


def write_output(text, outpath):
    if outpath:
        os.makedirs('/output', exist_ok=True)
        with open(outpath, 'w') as f:
            f.write(text)
    else:
        sys.stdout.write(text)


def solve_board(R, C, rows):
    # rows[r]: bit (C-1-c) is the light at (r, c).  All bit work is in
    # bit-position space; adjacency is symmetric under that mirror, so the
    # chase and the output formatting stay consistent.
    transposed = False
    if C > R:
        t = [0] * C
        for r in range(R):
            v = rows[r]
            m = 1 << (R - 1 - r)
            for c in range(C):
                if (v >> (C - 1 - c)) & 1:
                    t[c] |= m
        rows = t
        R, C = C, R
        transposed = True
    mask = (1 << C) - 1
    last = R - 1

    def chase(x, collect):
        # Presses forced by first-row press pattern x; returns the last
        # row's residual lights (and the press rows when collect is set).
        p_prev = 0
        p_cur = x
        presses = [p_cur] if collect else None
        for r in range(last):
            p_next = (rows[r] ^ p_cur ^ p_prev ^ ((p_cur << 1) & mask)
                      ^ (p_cur >> 1)) & mask
            p_prev, p_cur = p_cur, p_next
            if collect:
                presses.append(p_cur)
        resid = (rows[last] ^ p_cur ^ p_prev ^ ((p_cur << 1) & mask)
                 ^ (p_cur >> 1)) & mask
        return presses, resid

    # Probe the affine residual map: F(x) = F(0) ^ sum_j x_j * (F(e_j)^F(0)).
    _, r0 = chase(0, False)
    cols = []
    for j in range(C):
        _, rj = chase(1 << j, False)
        cols.append(rj ^ r0)
    # One equation per last-row bit position b: sum_j cols[j]_b * x_j = r0_b.
    eqs = []
    for b in range(C):
        v = 0
        for j in range(C):
            if (cols[j] >> b) & 1:
                v |= 1 << j
        eqs.append([v, (r0 >> b) & 1])
    # Gauss-Jordan over the C unknowns; free unknowns stay unpressed.
    where = [-1] * C
    row = 0
    for col in range(C):
        piv = -1
        for i in range(row, C):
            if (eqs[i][0] >> col) & 1:
                piv = i
                break
        if piv < 0:
            continue
        eqs[row], eqs[piv] = eqs[piv], eqs[row]
        where[col] = row
        er = eqs[row]
        for i in range(C):
            if i != row and ((eqs[i][0] >> col) & 1):
                eqs[i][0] ^= er[0]
                eqs[i][1] ^= er[1]
        row += 1
        if row == C:
            break
    x = 0
    for col in range(C):
        w = where[col]
        if w >= 0 and eqs[w][1]:
            x |= 1 << col

    presses, _ = chase(x, True)
    if not transposed:
        return ['{:0{w}b}'.format(p, w=C) for p in presses]
    # Transpose the press grid back to the original orientation.
    out = []
    for orr in range(C):
        v = 0
        shift = C - 1 - orr
        for ocol in range(R):
            if (presses[ocol] >> shift) & 1:
                v |= 1 << (R - 1 - ocol)
        out.append('{:0{w}b}'.format(v, w=R))
    return out


def main():
    data, outpath = read_input()
    toks = data.split()
    if not toks:
        return
    out_lines = []
    i = 0
    n = len(toks)
    while i < n:
        R = int(toks[i])
        C = int(toks[i + 1])
        i += 2
        rows = []
        for _ in range(R):
            rows.append(int(toks[i], 2))
            i += 1
        out_lines.extend(solve_board(R, C, rows))
    write_output('\n'.join(out_lines) + '\n', outpath)


if __name__ == '__main__':
    main()
