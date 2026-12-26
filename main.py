#!/usr/bin/env python3
"""Lights Out Puzzle Blitz - exact solver (GF(2), bitset Gaussian elimination)."""
import sys, os, glob


def read_input():
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            return f.read(), None
    ins = glob.glob('/input/*.in')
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


def solve_board(R, C, board):
    n = R * C
    # rows[i] : bits 0..n-1 = coefficients, bit n = RHS
    rows = []
    for r in range(R):
        for c in range(C):
            mask = 0
            for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C:
                    mask |= 1 << (nr * C + nc)
            if board[r][c]:
                mask |= 1 << n
            rows.append(mask)
    where = [-1] * n
    row = 0
    for col in range(n):
        bit = 1 << col
        piv = -1
        for i in range(row, n):
            if rows[i] & bit:
                piv = i
                break
        if piv == -1:
            continue
        rows[row], rows[piv] = rows[piv], rows[row]
        where[col] = row
        prow = rows[row]
        for i in range(row + 1, n):
            if rows[i] & bit:
                rows[i] ^= prow
        row += 1
        if row == n:
            break
    # inconsistency check
    varmask = (1 << n) - 1
    for i in range(n):
        if (rows[i] & varmask) == 0 and (rows[i] >> n) & 1:
            return None
    x = [0] * n  # free variables = 0
    for col in range(n - 1, -1, -1):
        r = where[col]
        if r == -1:
            continue
        # x[col] = rhs XOR sum_{j>col} coeff_j * x[j]
        rest = rows[r] & varmask & ~((1 << (col + 1)) - 1)
        # parity of (rest AND the already-solved x bits above col)
        xbits = 0
        for j in range(col + 1, n):
            if x[j]:
                xbits |= 1 << j
        val = ((rows[r] >> n) & 1) ^ ((rest & xbits).bit_count() & 1)
        x[col] = val
    return x


def main():
    data, outpath = read_input()
    lines = [ln.strip() for ln in data.strip().splitlines() if ln.strip() != '']
    if not lines:
        return
    R, C = map(int, lines[0].split())
    board = []
    for i in range(R):
        s = lines[1 + i].strip()
        board.append([1 if ch == '1' else 0 for ch in s[:C]])
    x = solve_board(R, C, board)
    if x is None:
        x = [0] * (R * C)
    out = []
    for r in range(R):
        out.append(''.join(str(x[r * C + c]) for c in range(C)))
    write_output('\n'.join(out) + '\n', outpath)


if __name__ == '__main__':
    main()
