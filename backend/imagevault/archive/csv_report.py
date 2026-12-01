"""Stream CSV rows without holding the report in memory."""
import csv
from io import StringIO

from fastapi.responses import StreamingResponse


def _cell(value):
    if isinstance(value, str) and value.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def csv_report(filename, columns, rows):
    def stream():
        with StringIO(newline="") as buffer:
            writer = csv.writer(buffer)
            writer.writerow(columns)
            yield buffer.getvalue()
            for row in rows:
                buffer.seek(0)
                buffer.truncate()
                writer.writerow(_cell(row[column]) for column in columns)
                yield buffer.getvalue()

    return StreamingResponse(stream(), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{filename}"'})
