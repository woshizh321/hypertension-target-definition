"""Write Tables 1 and 2 from the FIGTAB01 REV1 typed table matrix."""

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def render_page(workbook, page):
    sheet = workbook.create_sheet(page["sheet"])
    sheet.sheet_view.showGridLines = False
    for column, pixels in enumerate(page["widths"], start=1):
        sheet.column_dimensions[get_column_letter(column)].width = pixels / 7

    ink, muted, tint = "172A39", "486071", "EAF1F5"
    sheet.cell(2, 1, page["title"]).font = Font(name="Arial", size=14, bold=True, color=ink)
    sheet.cell(3, 1, page["note"]).font = Font(name="Arial", size=10, italic=True, color=muted)
    sheet.row_dimensions[2].height = 24
    sheet.row_dimensions[5].height = 21
    for column, heading in enumerate(page["headers"], start=1):
        cell = sheet.cell(5, column, heading)
        cell.fill = PatternFill("solid", fgColor=ink)
        cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="left" if column == 1 else "center", vertical="center")

    index = 6
    width = len(page["headers"])
    for group, rows in page["groups"].items():
        if group:
            for column in range(1, width + 1):
                cell = sheet.cell(index, column, group if column == 1 else None)
                cell.fill = PatternFill("solid", fgColor=tint)
                cell.font = Font(name="Arial", size=10, bold=True, color=ink)
            index += 1
        for values in rows:
            for column, value in enumerate(values, start=1):
                cell = sheet.cell(index, column, value)
                cell.font = Font(name="Arial", size=10, color=ink)
                is_count = page["sheet"] == "Table 1" and column > 1
                cell.alignment = Alignment(horizontal="right" if is_count else "left" if column <= 2 else "center",
                                           vertical="center")
                if is_count:
                    cell.number_format = "#,##0"
                if page["sheet"] == "Table 2B" and column in (4, 7):
                    cell.number_format = "0.000"
                if page["sheet"] == "Table 2A" and index > 6 and index % 2 == 0:
                    cell.border = Border(top=Side(style="thin", color="D0DEE7"))
            sheet.row_dimensions[index].height = 17.25
            index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path, help="JSON emitted by prepare_revision.py")
    parser.add_argument("--output", required=True, type=Path, help="Destination XLSX file")
    args = parser.parse_args()
    workbook = Workbook()
    workbook.remove(workbook.active)
    for page in json.loads(args.matrix.read_text(encoding="utf-8")):
        render_page(workbook, page)
    workbook.save(args.output)


if __name__ == "__main__":
    main()
