"""Erasmus+ Official Learning Agreement Exporter Module.

Generates standardized European Commission Erasmus+ Learning Agreement documents
(Table A: Study programme at Receiving Institution, Table B: Recognition at Sending Institution)
in printable, self-contained HTML/PDF formats.
"""

from __future__ import annotations

import html
from datetime import date
from src.models import ErasmusCorrelationReport


def generate_learning_agreement_html(
    report: ErasmusCorrelationReport,
    student_name: str = "Student Candidate",
    sending_institution: str = "Home University",
    academic_year: str = "2025/2026",
) -> str:
    """Generate self-contained HTML of the official Erasmus+ Learning Agreement.

    Adheres to the official European Commission Erasmus+ Higher Education Learning Agreement
    structure (Section to be completed BEFORE THE MOBILITY).
    """
    today_str = date.today().strftime("%d/%m/%Y")

    table_a_rows = ""
    table_b_rows = ""
    total_receiving_ects = 0
    total_sending_ects = 0

    row_index = 1
    safe_target_uni = html.escape(report.target_university)
    safe_student = html.escape(student_name)
    safe_sending = html.escape(sending_institution)
    safe_year = html.escape(academic_year)

    for match_res in report.results:
        home_c = match_res.home_course
        total_sending_ects += home_c.ects

        if match_res.has_valid_match and match_res.top_matches:
            top = match_res.top_matches[0]
            total_receiving_ects += top.total_host_ects

            host_names = "<br>+ ".join(
                f"{html.escape(c.course_name)} (<em>{c.ects} ECTS</em>)" for c in top.host_courses
            )
            table_a_rows += f"""
            <tr>
                <td>{row_index}</td>
                <td>{safe_target_uni}</td>
                <td>{host_names}</td>
                <td>Autumn / Spring</td>
                <td style="text-align: center; font-weight: bold;">{top.total_host_ects}</td>
            </tr>
            """
        else:
            table_a_rows += f"""
            <tr style="background-color: #FEF2F2;">
                <td>{row_index}</td>
                <td>{safe_target_uni}</td>
                <td style="color: #991B1B; font-style: italic;">No equivalent course selected</td>
                <td>--</td>
                <td style="text-align: center;">0</td>
            </tr>
            """

        table_b_rows += f"""
        <tr>
            <td>{row_index}</td>
            <td>{html.escape(home_c.course_code or f"CS-{100 + row_index}")}</td>
            <td>{html.escape(home_c.course_name)}</td>
            <td>Semester 1 / 2</td>
            <td style="text-align: center; font-weight: bold;">{home_c.ects}</td>
        </tr>
        """
        row_index += 1

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Erasmus+ Learning Agreement - {safe_student}</title>
<style>
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        margin: 2.5cm 2cm;
        color: #1E293B;
        font-size: 11pt;
        line-height: 1.4;
    }}
    .header-box {{
        border-bottom: 3px solid #003399;
        padding-bottom: 12px;
        margin-bottom: 24px;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
    }}
    .eu-flag {{
        font-size: 24pt;
        font-weight: bold;
        color: #003399;
    }}
    .document-title {{
        font-size: 18pt;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
    }}
    .document-subtitle {{
        font-size: 10pt;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .info-table, .data-table {{
        width: 100%;
        border-collapse: collapse;
        margin-bottom: 20px;
    }}
    .info-table td {{
        padding: 6px 10px;
        border: 1px solid #CBD5E1;
        font-size: 10pt;
    }}
    .info-table td.label {{
        background-color: #F1F5F9;
        font-weight: 600;
        width: 25%;
    }}
    .section-title {{
        font-size: 12pt;
        font-weight: bold;
        background-color: #E2E8F0;
        padding: 6px 10px;
        margin-top: 20px;
        margin-bottom: 8px;
        border-left: 4px solid #003399;
    }}
    .data-table th, .data-table td {{
        border: 1px solid #94A3B8;
        padding: 8px 10px;
        font-size: 9.5pt;
    }}
    .data-table th {{
        background-color: #F8FAFC;
        font-weight: 600;
        text-align: left;
    }}
    .total-row {{
        background-color: #F1F5F9;
        font-weight: bold;
    }}
    .signatures-table {{
        width: 100%;
        border-collapse: collapse;
        margin-top: 40px;
    }}
    .signatures-table td {{
        border: 1px solid #CBD5E1;
        padding: 12px;
        vertical-align: top;
        font-size: 9pt;
        height: 80px;
        width: 33.3%;
    }}
    @media print {{
        body {{ margin: 1cm; font-size: 10pt; }}
        .no-print {{ display: none; }}
    }}
</style>
</head>
<body>

<div class="no-print" style="margin-bottom: 20px; text-align: right;">
    <button onclick="window.print()" style="background: #003399; color: white; padding: 10px 18px; border: none; border-radius: 6px; cursor: pointer; font-weight: bold;">
        🖨️ Print / Save as Official PDF
    </button>
</div>

<div class="header-box">
    <div>
        <div class="eu-flag">🇪🇺 Erasmus+</div>
        <h1 class="document-title">Learning Agreement for Studies</h1>
        <div class="document-subtitle">Higher Education Mobility • Academic Year {safe_year}</div>
    </div>
    <div style="text-align: right; font-size: 9pt; color: #64748B;">
        Generated on: {today_str}<br>
        Status: Automated Evaluation
    </div>
</div>

<table class="info-table">
    <tr>
        <td class="label">Student Name</td>
        <td>{safe_student}</td>
        <td class="label">Academic Year</td>
        <td>{safe_year}</td>
    </tr>
    <tr>
        <td class="label">Sending Institution</td>
        <td>{safe_sending}</td>
        <td class="label">Receiving Institution</td>
        <td>{safe_target_uni}</td>
    </tr>
</table>

<div class="section-title">TABLE A: Study Programme at the Receiving Institution</div>
<table class="data-table">
    <thead>
        <tr>
            <th style="width: 5%;">#</th>
            <th style="width: 25%;">Host University</th>
            <th style="width: 45%;">Component Title at Receiving Institution</th>
            <th style="width: 15%;">Semester</th>
            <th style="width: 10%; text-align: center;">ECTS</th>
        </tr>
    </thead>
    <tbody>
        {table_a_rows}
        <tr class="total-row">
            <td colspan="4" style="text-align: right;">Total ECTS at Receiving Institution:</td>
            <td style="text-align: center;">{total_receiving_ects}</td>
        </tr>
    </tbody>
</table>

<div class="section-title">TABLE B: Recognition at the Sending Institution</div>
<table class="data-table">
    <thead>
        <tr>
            <th style="width: 5%;">#</th>
            <th style="width: 20%;">Component Code</th>
            <th style="width: 50%;">Component Title at Sending Institution</th>
            <th style="width: 15%;">Semester</th>
            <th style="width: 10%; text-align: center;">ECTS</th>
        </tr>
    </thead>
    <tbody>
        {table_b_rows}
        <tr class="total-row">
            <td colspan="4" style="text-align: right;">Total ECTS Recognized at Sending Institution:</td>
            <td style="text-align: center;">{total_sending_ects}</td>
        </tr>
    </tbody>
</table>

<div class="section-title">Commitment of the Three Parties</div>
<p style="font-size: 8.5pt; color: #475569;">
By signing this document, the student, the Sending Institution, and the Receiving Institution confirm that they approve the proposed Learning Agreement and that they will comply with all the arrangements agreed by all parties.
</p>

<table class="signatures-table">
    <tr>
        <td>
            <strong>Student</strong><br>
            Name: {safe_student}<br>
            Date:<br><br>
            Signature:
        </td>
        <td>
            <strong>Responsible Person (Sending Inst.)</strong><br>
            Institution: {safe_sending}<br>
            Date:<br><br>
            Signature:
        </td>
        <td>
            <strong>Responsible Person (Receiving Inst.)</strong><br>
            Institution: {safe_target_uni}<br>
            Date:<br><br>
            Signature:
        </td>
    </tr>
</table>

</body>
</html>
"""
    return html_content


def generate_learning_agreement_pdf(
    report: ErasmusCorrelationReport,
    student_name: str = "Student Candidate",
    sending_institution: str = "Home University",
    academic_year: str = "2025/2026",
) -> bytes:
    """Generate a clean, simple PDF summary of the Learning Agreement (info, courses, and ECTS)."""
    import io
    import pymupdf

    today_str = date.today().strftime("%d/%m/%Y")
    total_home_ects = sum(r.home_course.ects for r in report.results)
    total_host_ects = sum(
        r.top_matches[0].total_host_ects
        for r in report.results
        if r.has_valid_match and r.top_matches
    )
    matched_count = sum(1 for r in report.results if r.has_valid_match and r.top_matches)

    rows_html: list[str] = []
    for idx, match_res in enumerate(report.results, start=1):
        hc = match_res.home_course
        home_label = html.escape(hc.course_name)
        if hc.course_code:
            home_label = f"{home_label}<br><span class='muted'>{html.escape(hc.course_code)}</span>"

        if match_res.has_valid_match and match_res.top_matches:
            top = match_res.top_matches[0]
            host_label = "<br>".join(
                f"{html.escape(c.course_name)} <span class='muted'>({c.ects} ECTS)</span>"
                for c in top.host_courses
            )
            host_ects_str = str(top.total_host_ects)
            score_str = f"{top.similarity_percentage}%"
        else:
            host_label = "<span class='unmatched'>No equivalent selected</span>"
            host_ects_str = "0"
            score_str = "—"

        rows_html.append(
            f"<tr>"
            f"<td class='center'>{idx}</td>"
            f"<td>{home_label}</td>"
            f"<td class='center'><strong>{hc.ects}</strong></td>"
            f"<td>{host_label}</td>"
            f"<td class='center'><strong>{host_ects_str}</strong></td>"
            f"<td class='center'>{score_str}</td>"
            f"</tr>"
        )

    doc_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{
    font-family: Helvetica, Arial, sans-serif;
    font-size: 9.5pt;
    color: #1E293B;
    line-height: 1.35;
  }}
  .header {{
    border-bottom: 2px solid #2563EB;
    padding-bottom: 8px;
    margin-bottom: 12px;
  }}
  h1 {{
    font-size: 16pt;
    margin: 0 0 4px 0;
    color: #0F172A;
  }}
  .sub {{
    font-size: 9.5pt;
    color: #475569;
    margin: 0;
  }}
  .meta {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 8px 10px;
    margin-bottom: 14px;
    font-size: 9pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
  }}
  th {{
    background: #EFF6FF;
    color: #1E3A8A;
    text-align: left;
    padding: 6px 7px;
    border: 1px solid #CBD5E1;
    font-size: 8.5pt;
  }}
  td {{
    padding: 6px 7px;
    border: 1px solid #CBD5E1;
    vertical-align: top;
  }}
  tr.total td {{
    background: #F1F5F9;
    font-weight: bold;
  }}
  .center {{ text-align: center; }}
  .muted {{ color: #64748B; font-size: 8pt; }}
  .unmatched {{ color: #B91C1C; font-style: italic; }}
</style>
</head>
<body>
  <div class="header">
    <h1>Learning Agreement Summary</h1>
    <p class="sub">{html.escape(student_name)} &middot; Academic Year {html.escape(academic_year)} &middot; {today_str}</p>
  </div>
  <div class="meta">
    <strong>Home University:</strong> {html.escape(sending_institution)}<br>
    <strong>Host University:</strong> {html.escape(report.target_university)}<br>
    <strong>Overview:</strong> {matched_count}/{len(report.results)} courses matched &middot; {total_home_ects} Home ECTS &rarr; {total_host_ects} Host ECTS
  </div>
  <table>
    <thead>
      <tr>
        <th style="width: 5%;">#</th>
        <th style="width: 34%;">Home Course</th>
        <th style="width: 9%;" class="center">ECTS</th>
        <th style="width: 34%;">Host Course(s)</th>
        <th style="width: 9%;" class="center">ECTS</th>
        <th style="width: 9%;" class="center">Match</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
      <tr class="total">
        <td colspan="2">Total ECTS</td>
        <td class="center">{total_home_ects}</td>
        <td>Matched Host Total</td>
        <td class="center">{total_host_ects}</td>
        <td class="center">&mdash;</td>
      </tr>
    </tbody>
  </table>
</body>
</html>"""

    story = pymupdf.Story(html=doc_html)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, pymupdf.Matrix(1, 1))
        writer.end_page()
    writer.close()
    return buf.getvalue()

