def free_windows(window, busy, minimum=1):
    """Return available intervals within a booking window."""
    cursor, end = window
    result = []
    for start, stop in sorted(busy):
        if start - cursor >= minimum:
            result.append((cursor, start))
        cursor = stop
    if end - cursor >= minimum:
        result.append((cursor, end))
    return result
