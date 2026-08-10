def calc_fantasy_points(row):
    """
    Standard fantasy basketball scoring (adjust as needed).
    Input: one row of game log
    Output: fantasy points
    """
    pts = row.get("PTS", 0)
    reb = row.get("REB", 0)
    ast = row.get("AST", 0)
    stl = row.get("STL", 0)
    blk = row.get("BLK", 0)
    tov = row.get("TO", 0)

    fp = (
        pts
        + 1.5 * reb
        + 1.5 * ast
        + 2 * stl
        + 2 * blk
        - tov
    )

    return fp
