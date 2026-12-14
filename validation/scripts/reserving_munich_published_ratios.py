"""Check Liu and Verrall (2010), Tables 8-10, including rounding.

Run with Python 3 from any directory. The figures are the entries on pp.
134-135 of https://www.casact.org/sites/default/files/2021-07/Boostrap-Estimation-Liu-Verrall.pdf
in order of origin, 2002 through 2010, then the total. The first origin
has no percentage. No claim or reserve model enters this arithmetic check.
"""

from fractions import Fraction


# Each row holds a Table 8 reserve, a Table 9 error and a Table 10 percentage.
# Use the Bootstrap reserve column for Munich and the CL column for CL.
TABLES = {
    "Munich paid": [
        (24, 10, 43), (78, 16, 21), (146, 32, 22), (252, 47, 19),
        (383, 78, 20), (590, 204, 35), (1345, 324, 24), (3758, 573, 15),
        (9874, 1762, 18), (16451, 1911, 12),
    ],
    "Munich incurred": [
        (138, 10, 7), (245, 32, 13), (236, 27, 11), (357, 62, 17),
        (455, 97, 21), (614, 249, 41), (1355, 372, 27), (3811, 592, 16),
        (9962, 1818, 18), (17218, 1994, 12),
    ],
    "CL paid": [
        (15, 2, 69), (63, 11, 27), (143, 39, 28), (220, 43, 20),
        (400, 92, 23), (829, 166, 20), (1850, 391, 21), (4081, 987, 23),
        (8765, 1940, 22), (16367, 2277, 14),
    ],
    "CL incurred": [
        (15, 2, 14), (62, 11, 18), (142, 38, 27), (215, 44, 20),
        (395, 96, 24), (825, 168, 20), (1820, 382, 21), (4042, 973, 24),
        (8698, 1963, 23), (16214, 2305, 14),
    ],
}


def percentage_interval(reserve, error):
    """Allow half a unit on each printed input, including ties."""
    if reserve <= 0 or error < 0:
        raise ValueError("Need a positive reserve and a nonnegative error")
    lower = Fraction(100 * max(2 * error - 1, 0), 2 * reserve + 1)
    upper = Fraction(100 * (2 * error + 1), 2 * reserve - 1)
    return lower, upper


def inconsistent_rows(rows):
    """Yield rows where even the most generous rounding intervals miss."""
    for origin, (reserve, error, percent) in zip([*range(2002, 2011), "total"], rows, strict=True):
        lo, hi = percentage_interval(reserve, error)
        if 2 * lo > 2 * percent + 1 or 2 * hi < 2 * percent - 1:
            yield origin, percent, lo, hi


if __name__ == "__main__":
    for column, rows in TABLES.items():
        inconsistent = list(inconsistent_rows(rows))
        print(f"{column}  {len(rows) - len(inconsistent)}/{len(rows)} compatible")
        for origin, percent, lo, hi in inconsistent:
            print(f"  {origin}  printed {percent}%  possible {float(lo):.2f}% to {float(hi):.2f}%")
