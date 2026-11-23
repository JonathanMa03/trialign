"""Portable Excel export for the importance-review contract (no model calls)."""

from __future__ import annotations

import os
import re
import textwrap
from pathlib import Path
from zipfile import ZipFile

from trialign.data.importance_review import DECISIONS, HEADERS
from trialign.data.paths import PROJECT_ROOT, data_path


def normalize_table_relationships(path):
    """Keep native tables readable by ExcelJS-based viewers as well as Excel.

    openpyxl emits valid absolute /xl/tables targets. Office Viewer's ExcelJS
    loader fails to resolve them and silently displays an empty Sheet1.
    Relative targets resolve to the same ZIP parts without changing any cells.
    """
    path = Path(path)
    staged = path.with_name(path.name + f".{os.getpid()}.rels.tmp")
    try:
        with ZipFile(path) as source, ZipFile(staged, "w") as output:
            for entry in source.infolist():
                data = source.read(entry.filename)
                if re.fullmatch(r"xl/worksheets/_rels/sheet\d+\.xml\.rels", entry.filename):
                    data = re.sub(
                        rb'Target="/xl/tables/([^"/]+)"',
                        rb'Target="../tables/\1"',
                        data,
                    )
                output.writestr(entry, data)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def workbook_layout(payload):
    """One layout shared by the CLI exporter and artifact rendering workflow."""
    return [
        {
            "name": "Importance review",
            "headers": HEADERS,
            "rows": payload["rows"],
            "widths": [
                27,
                18,
                27,
                15,
                58,
                17,
                13,
                49,
                45,
                36,
                18,
                19,
                27,
                23,
                49,
                45,
                18,
                17,
                21,
                25,
                25,
                25,
            ],
            "editable": [10, 11, 12, 13, 14, 15, 16],
        },
        {
            "name": "Criterion sources",
            "headers": [
                "Criterion ID",
                "Trial ID",
                "Trial title",
                "Clinical concept",
                "Role",
                "Source text",
                "Parent statement",
                "Governing context",
                "Surrounding context",
                "Retrieved protocol context",
                "Boolean operator",
                "Qualifier",
                "Timing",
                "Full structured record (JSON)",
                "Source URL",
                "Source version",
                "Source quality issues",
            ],
            "rows": payload["sources"],
            "widths": [27, 18, 50, 27, 15, 58, 65, 55, 65, 65, 20, 35, 35, 65, 44, 25, 45],
        },
        {
            "name": "Trial context",
            "headers": [
                "Trial ID",
                "Trial title",
                "Criteria",
                "Frozen split",
                "Review mode",
                "Proposal status",
                "Failure type",
                "Requested model",
                "Resolved models",
                "Elapsed seconds",
                "API calls",
                "Input tokens",
                "Output tokens",
            ],
            "rows": payload["trials"],
            "widths": [18, 70, 14, 17, 21, 22, 29, 25, 32, 20, 15, 20, 20],
        },
        {
            "name": "Guide",
            "headers": ["TRIALIGN • IMPORTANCE REVIEW", "Instructions and provenance"],
            "rows": payload["guide"],
            "widths": [35, 116],
        },
    ]


def row_height(row, widths):
    # Excel's maximum row height is 409 pt. Long context remains in the cell/formula bar.
    lines = max(
        sum(
            max(1, len(textwrap.wrap(line, max(12, int(width) - 3))))
            for line in str(value or "").split("\n")
        )
        for value, width in zip(row, widths, strict=True)
    )
    return min(409, max(48, lines * 15 + 10))


def protect_existing_reviews(path):
    from openpyxl import load_workbook

    if not Path(path).exists():
        return
    wb = load_workbook(path, data_only=False)
    if "Importance review" in wb.sheetnames:
        sheet = wb["Importance review"]
        if any(
            c.value is not None
            for row in sheet.iter_rows(min_row=2, min_col=11, max_col=17)
            for c in row
        ):
            raise ValueError(
                "Existing human reviews would be overwritten. Choose a new output file."
            )
    elif "Importance" in wb.sheetnames:
        starts = {
            "Importance": 9,
            "Matched agreement": 11,
            "Unmatched check": 10,
            "Trial review": 7,
        }
        for name, start in starts.items():
            if name in wb.sheetnames and any(
                c.value is not None
                for row in wb[name].iter_rows(min_row=2, min_col=start)
                for c in row
            ):
                raise ValueError(
                    "The old template contains review inputs. Choose a new output file."
                )
    else:
        raise ValueError("Refusing to replace an unrelated workbook.")


def write_workbook(payload, output):
    """CLI exporter using the project's existing Excel dependency."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.worksheet.table import Table, TableStyleInfo

    output = data_path(PROJECT_ROOT, output)
    protect_existing_reviews(output)
    wb = Workbook()
    wb.remove(wb.active)
    for number, spec in enumerate(workbook_layout(payload), 1):
        sheet = wb.create_sheet(spec["name"])
        sheet.sheet_view.showGridLines = False
        for row in [spec["headers"], *spec["rows"]]:
            sheet.append(row)
        for index, width in enumerate(spec["widths"], 1):
            sheet.column_dimensions[get_column_letter(index)].width = width
        for row in sheet:
            for cell in row:
                if isinstance(cell.value, str):
                    cell.value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", cell.value)
                    if len(cell.value) > 32767:
                        raise ValueError(
                            "Source cell exceeds Excel's limit; do not truncate evidence."
                        )
                    cell.data_type = "s"
                cell.font = Font(name="Arial", size=11)
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.fill = PatternFill(
                    "solid",
                    fgColor="FFF2CC" if cell.column - 1 in spec.get("editable", []) else "F1F5F8",
                )
            if row[0].row > 1:
                sheet.row_dimensions[row[0].row].height = row_height(
                    [c.value for c in row], spec["widths"]
                )
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="233746")
            cell.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
        sheet.row_dimensions[1].height = 44
        sheet.freeze_panes = "C2" if spec["name"] != "Guide" else "A2"
        if spec["name"] != "Guide":
            table = Table(displayName=f"ImportanceTable{number}", ref=sheet.dimensions)
            table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=False)
            sheet.add_table(table)
        if spec["name"] == "Importance review":
            last = sheet.max_row
            for columns, kind, low, high in [
                (["F", "K"], "decimal", 0, 1),
                (["G", "L"], "whole", 1, 10000),
            ]:
                for column in columns:
                    validation = DataValidation(
                        type=kind, operator="between", formula1=low, formula2=high, allow_blank=True
                    )
                    validation.errorTitle = "Invalid review value"
                    validation.error = f"Enter a number from {low} to {high}, or leave blank."
                    validation.errorStyle = "stop"
                    validation.showErrorMessage = True
                    sheet.add_data_validation(validation)
                    validation.add(f"{column}2:{column}{last}")
            validation = DataValidation(
                type="list", formula1='"' + ",".join(DECISIONS) + '"', allow_blank=True
            )
            validation.showErrorMessage = True
            validation.errorStyle = "stop"
            sheet.add_data_validation(validation)
            validation.add(f"M2:M{last}")
            for row in range(2, last + 1):
                for column in [6, 11]:
                    sheet.cell(row, column).number_format = "0.00######"
                sheet.cell(row, 17).number_format = "yyyy-mm-dd"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + f".{os.getpid()}.tmp.xlsx")
    wb.save(temporary)
    normalize_table_relationships(temporary)
    os.replace(temporary, output)
    return output
