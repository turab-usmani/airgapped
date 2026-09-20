"""Deterministic synthetic intranet pack for the fictional engineering firm "Meridian Systems".

Creates in data/intranet/:
  engineering_sop_v2.pdf   (tier: engineering)
  hr_leave_policy.pdf      (tier: hr)
  company_handbook.pdf     (tier: public)
  q3_project_budget.xlsx   (tier: finance)  sheets: Hardware_BOM, Department_Spend
  operations.db            (tier: engineering + finance) tables: projects, incidents
  manifest.json            access tags for every source (read by the ingestion pipeline)

Run:  python scripts/generate_data.py
"""
from __future__ import annotations

import datetime as dt
import json
import random
import sqlite3
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

rl_config.invariant = 1  # byte-identical PDFs across runs (no timestamps / random IDs)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "intranet"
FIXED_TS = dt.datetime(2025, 9, 30, 9, 0, 0)

_styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1x", parent=_styles["Heading1"], fontName="Times-Bold", fontSize=18, spaceAfter=8)
H2 = ParagraphStyle("H2x", parent=_styles["Heading2"], fontName="Times-Bold", fontSize=13, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("Bodyx", parent=_styles["BodyText"], fontName="Helvetica", fontSize=10, leading=14, spaceAfter=4)
META = ParagraphStyle("Metax", parent=BODY, fontSize=8, textColor=colors.HexColor("#555555"))


def _table(rows: list[list[str]], widths: list[float] | None = None) -> Table:
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#BBBBBB")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def _build_pdf(path: Path, title: str, classification: str, blocks: list) -> None:
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title, author="Meridian Systems",
                            leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm)

    def _footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.drawString(20 * mm, 10 * mm, f"Meridian Systems  |  {title}  |  Classification: {classification}")
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Page {d.page}")
        canvas.restoreState()

    story = [Paragraph(title, H1), Paragraph(f"Classification: {classification}. Owner: Meridian Systems.", META), Spacer(1, 6)]
    for b in blocks:
        if isinstance(b, tuple) and b[0] == "h":
            story.append(Paragraph(b[1], H2))
        elif isinstance(b, tuple) and b[0] == "table":
            story.append(_table(b[1], b[2] if len(b) > 2 else None))
            story.append(Spacer(1, 6))
        elif b == "pagebreak":
            story.append(PageBreak())
        else:
            story.append(Paragraph(b, BODY))
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


# --------------------------------------------------------------------------- PDFs
def engineering_sop() -> list:
    return [
        ("h", "1. Purpose and Scope"),
        "This Standard Operating Procedure (SOP) defines how Meridian Systems engineering teams deploy, operate and "
        "recover production services. It applies to every service running in the Leeds (LDS-1) and Frankfurt (FRA-2) "
        "data centres. Version 2 supersedes SOP v1.4 and is mandatory from 1 July 2025.",
        "Deviations from this SOP require written approval from the Head of Platform Engineering and must be recorded "
        "in the change ticket.",
        ("h", "2. Deployment Checklist"),
        "Every production deployment must complete the following checklist in order:",
        "Step 1. Raise a change ticket (CHG) in the ServiceDesk tracker. The change ticket must be approved at least "
        "48 hours before the planned production deployment.",
        "Step 2. Obtain two peer code-review approvals, at least one from a senior engineer on the owning team.",
        "Step 3. Deploy to staging and complete a staging soak period of at least 24 hours with no P1 or P2 alerts.",
        "Step 4. Attach a tested rollback plan to the change ticket, including the exact previous artefact version.",
        "Step 5. Deploy only inside the approved deployment window: Tuesday to Thursday, 22:00 to 02:00 UTC. "
        "Deployments on Fridays, weekends or public holidays are prohibited unless classified as an emergency change.",
        "Step 6. Announce the deployment in the #prod-changes channel 30 minutes before starting.",
        "Step 7. Monitor dashboards for 60 minutes after deployment and close the change ticket with evidence.",
        "A production change freeze applies from 15 December to 5 January each year. Only emergency changes approved "
        "by the duty Engineering Director may be deployed during the freeze.",
        "pagebreak",
        ("h", "3. Server SLA Limits"),
        "The following service level limits apply to all customer-facing production services:",
        ("table", [
            ["Metric", "Limit", "Measurement"],
            ["Production API p95 latency", "<= 250 ms", "Rolling 5-minute window"],
            ["Production API p99 latency", "<= 800 ms", "Rolling 5-minute window"],
            ["Monthly uptime", ">= 99.95%", "Calendar month"],
            ["Error rate (HTTP 5xx)", "< 0.5%", "Rolling 15-minute window"],
            ["Sustained CPU utilisation", "< 80%", "10 consecutive minutes"],
            ["Disk utilisation", "< 85%", "Per volume"],
        ], [70 * mm, 35 * mm, 55 * mm]),
        "If sustained CPU utilisation exceeds 80% for 10 consecutive minutes, the autoscaler must add capacity and the "
        "on-call engineer is paged. A disk utilisation alert at 85% must be remediated within 24 hours.",
        ("h", "4. Incident Response Targets"),
        ("table", [
            ["Severity", "Response time", "Resolution target", "Escalation"],
            ["P1 (Critical)", "15 minutes", "4 hours", "Engineering Director"],
            ["P2 (High)", "1 hour", "8 hours", "Platform Lead"],
            ["P3 (Medium)", "4 hours", "3 business days", "Team Lead"],
            ["P4 (Low)", "1 business day", "10 business days", "None"],
        ], [35 * mm, 35 * mm, 40 * mm, 50 * mm]),
        "A post-incident review must be published within 5 business days of resolving any P1 incident.",
        "pagebreak",
        ("h", "5. Hardware Specification"),
        "Standard server classes approved for procurement in FY2025:",
        ("table", [
            ["Server class", "vCPU", "RAM", "Storage", "Typical role"],
            ["MS-Edge-1", "8", "32 GB", "1 TB NVMe", "Edge cache / ingress"],
            ["MS-Core-2", "32", "128 GB", "4 TB NVMe", "Application cluster node"],
            ["MS-Data-3", "64", "512 GB", "24 TB SSD RAID-10", "Database primary"],
            ["MS-Build-4", "16", "64 GB", "2 TB NVMe", "CI build agent"],
        ], [30 * mm, 15 * mm, 20 * mm, 40 * mm, 55 * mm]),
        "All servers must run the hardened Meridian Linux baseline image and be enrolled in the configuration "
        "management system before receiving production traffic.",
        ("h", "6. Rollback Procedure"),
        "A deployment must be rolled back if the HTTP 5xx error rate exceeds 2% for more than 5 minutes, or if p95 "
        "latency exceeds the SLA limit for more than 10 minutes after the release. The rollback must be completed "
        "within 30 minutes of the decision. The on-call engineer has authority to roll back without further approval.",
        ("h", "7. On-call and Access"),
        "Production access is granted just-in-time through the access broker for a maximum of 8 hours per session. "
        "The primary on-call rotation is one week, handed over every Monday at 10:00 UTC.",
    ]


def hr_leave_policy() -> list:
    return [
        ("h", "1. Scope"),
        "This policy applies to all permanent and fixed-term employees of Meridian Systems. Contractors are covered by "
        "the terms of their agency agreement and are not covered by this policy.",
        ("h", "2. Annual Leave Entitlement"),
        "Full-time employees receive 25 days of paid annual leave per leave year, in addition to public holidays. "
        "Part-time employees receive a pro-rata entitlement based on contracted hours.",
        "Annual leave accrues at 2.08 days per completed month of service. The leave year runs from 1 January to "
        "31 December.",
        "Employees may carry over a maximum of 5 unused days into the next leave year. Carried-over days expire if "
        "they are not taken by 31 March.",
        "After 5 years of continuous service, the annual leave entitlement increases by 1 day per year of further "
        "service, up to a maximum of 30 days.",
        ("h", "3. Other Leave Types"),
        ("table", [
            ["Leave type", "Entitlement", "Pay"],
            ["Sick leave", "10 days per year", "Full pay"],
            ["Primary carer parental leave", "16 weeks", "Full pay"],
            ["Secondary carer parental leave", "4 weeks", "Full pay"],
            ["Bereavement leave", "5 days", "Full pay"],
            ["Jury service", "As required", "Full pay"],
            ["Unpaid leave", "Up to 3 months", "Unpaid"],
        ], [65 * mm, 50 * mm, 40 * mm]),
        "A medical certificate is required for sickness absence of more than 3 consecutive days.",
        "pagebreak",
        ("h", "4. Approval Chain"),
        "All leave requests must be submitted through the PeopleDesk HR system at least 14 days before the first day "
        "of leave, except sick leave and bereavement leave.",
        "Requests of up to 5 days are approved by the employee's line manager.",
        "Requests of 6 to 10 days require approval from the line manager and the department head.",
        "Requests longer than 10 days require approval from the line manager, the department head and the HR Business "
        "Partner.",
        "Unpaid leave of any length additionally requires approval from a Director.",
        ("h", "5. Confidentiality"),
        "Leave records are confidential personnel data. Medical information relating to sick leave may only be "
        "accessed by the HR team and must never be shared with line managers without the employee's written consent.",
        "Leave records are retained for 7 years after the end of employment and then securely destroyed.",
        "Breaches of this confidentiality rule are treated as gross misconduct.",
    ]


def company_handbook() -> list:
    return [
        ("h", "1. Welcome to Meridian Systems"),
        "Meridian Systems was founded in 2009 and designs, builds and operates mission-critical control software for "
        "the energy and transport sectors. Our headquarters are in Leeds, with an engineering office in Frankfurt.",
        "This handbook is available to every member of staff and explains how we work day to day.",
        ("h", "2. Office Hours"),
        "Our offices are open from 07:00 to 20:00, Monday to Friday. Core working hours are 10:00 to 16:00; all staff "
        "are expected to be available for meetings during core hours.",
        "Hybrid working is supported: staff are expected in the office at least 2 days per week, agreed with their "
        "team. Visitors must be signed in at reception and escorted at all times.",
        ("h", "3. Onboarding"),
        "New starters receive their laptop and building badge on day 1. Every new starter must complete the "
        "information security awareness training within the first 30 days. Your line manager will assign an "
        "onboarding buddy for your first 3 months.",
        "pagebreak",
        ("h", "4. IT Security Rules"),
        "Passwords must be at least 14 characters long and must not be reused across systems. Multi-factor "
        "authentication (MFA) is mandatory for email, VPN and all internal applications.",
        "Lock your screen whenever you leave your desk. Devices lock automatically after 5 minutes of inactivity.",
        "USB mass-storage devices are prohibited on company laptops. Remote access to internal systems is only "
        "permitted through the corporate VPN.",
        "Report suspected phishing emails to the Security Operations team within 1 hour using the Report Phishing "
        "button. Never forward suspicious emails to colleagues.",
        "Lost or stolen devices must be reported to the IT Service Desk immediately so that they can be remotely wiped.",
        ("h", "5. Getting Help"),
        "IT Service Desk: extension 4400, staffed 08:00 to 18:00. For questions about HR policies, please contact "
        "your HR Business Partner.",
    ]


# --------------------------------------------------------------------------- XLSX
HARDWARE_BOM = [
    # item_id, item, category, server_class, unit_cost_usd, quantity, project
    ("HW-001", "Application cluster node", "Server", "MS-Core-2", 9800.00, 12, "Falcon Edge Rollout"),
    ("HW-002", "Edge cache node", "Server", "MS-Edge-1", 3400.00, 20, "Falcon Edge Rollout"),
    ("HW-003", "Database primary", "Server", "MS-Data-3", 28500.00, 2, "Borealis Data Lake"),
    ("HW-004", "CI build agent", "Server", "MS-Build-4", 5200.00, 6, "Cobalt CI Pipeline"),
    ("HW-005", "Top-of-rack switch 100G", "Network", "-", 14250.00, 4, "Falcon Edge Rollout"),
    ("HW-006", "Core firewall pair", "Network", "-", 22000.00, 1, "Juniper Security Hardening"),
    ("HW-007", "NVMe expansion drive 4TB", "Storage", "-", 640.00, 48, "Borealis Data Lake"),
    ("HW-008", "Hardware security module", "Security", "-", 18750.00, 2, "Juniper Security Hardening"),
    ("HW-009", "Rack PDU (metered)", "Power", "-", 1150.00, 10, "Falcon Edge Rollout"),
    ("HW-010", "Engineering laptop", "End-user", "-", 2350.00, 25, "Cobalt CI Pipeline"),
    ("HW-011", "Monitoring appliance", "Observability", "-", 7600.00, 3, "Granite Observability"),
    ("HW-012", "UPS module 20kVA", "Power", "-", 12400.00, 2, "Falcon Edge Rollout"),
]

DEPARTMENT_SPEND = [
    # department, q3_budget_cap_usd, q3_spent_usd, headcount
    ("Engineering", 850000.00, 712400.00, 64),
    ("Operations", 420000.00, 431250.00, 28),
    ("IT", 310000.00, 268900.00, 15),
    ("Finance", 180000.00, 151300.00, 11),
    ("HR", 150000.00, 122750.00, 9),
    ("Sales", 260000.00, 244600.00, 18),
]


def build_xlsx(path: Path) -> None:
    wb = Workbook()
    wb.properties.creator = "Meridian Systems Finance"
    wb.properties.created = FIXED_TS
    wb.properties.modified = FIXED_TS
    bold = Font(bold=True)

    ws = wb.active
    ws.title = "Hardware_BOM"
    ws.append(["item_id", "item", "category", "server_class", "unit_cost_usd", "quantity", "total_cost_usd", "project"])
    for item_id, item, cat, sc, unit, qty, proj in HARDWARE_BOM:
        ws.append([item_id, item, cat, sc, unit, qty, round(unit * qty, 2), proj])
    for c in ws[1]:
        c.font = bold

    ws2 = wb.create_sheet("Department_Spend")
    ws2.append(["department", "q3_budget_cap_usd", "q3_spent_usd", "remaining_usd", "utilization_pct", "headcount"])
    for dept, cap, spent, hc in DEPARTMENT_SPEND:
        ws2.append([dept, cap, spent, round(cap - spent, 2), round(spent / cap * 100, 1), hc])
    for c in ws2[1]:
        c.font = bold
    wb.save(path)


# --------------------------------------------------------------------------- SQLite
PROJECTS = [
    # id, name, department, budget_usd, spent_usd, status
    (1, "Atlas Gateway", "Engineering", 420000, 318500, "Active"),
    (2, "Borealis Data Lake", "Engineering", 650000, 512300, "Active"),
    (3, "Cobalt CI Pipeline", "Engineering", 180000, 176200, "Completed"),
    (4, "Delta HRIS Migration", "HR", 140000, 96400, "Active"),
    (5, "Ember Payroll Upgrade", "Finance", 95000, 101250, "Completed"),
    (6, "Falcon Edge Rollout", "Operations", 780000, 402900, "Active"),
    (7, "Granite Observability", "Engineering", 210000, 88700, "Active"),
    (8, "Harbor Finance Ledger", "Finance", 260000, 15000, "Planned"),
    (9, "Ion Customer Portal", "Engineering", 330000, 121800, "On Hold"),
    (10, "Juniper Security Hardening", "IT", 175000, 149600, "Active"),
    (11, "Kestrel Mobile App", "Engineering", 240000, 0, "Planned"),
    (12, "Lumen Analytics", "Operations", 155000, 154100, "Completed"),
]

SEVERITIES = ["Critical", "High", "Medium", "Low"]
RES_RANGES = {"Critical": (45, 240), "High": (60, 480), "Medium": (120, 1440), "Low": (240, 4320)}


def build_db(path: Path) -> None:
    if path.exists():
        path.unlink()
    rng = random.Random(42)
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE projects (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            budget_usd REAL NOT NULL,
            spent_usd REAL NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE incidents (
            id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL REFERENCES projects(id),
            severity TEXT NOT NULL,
            resolution_minutes INTEGER NOT NULL,
            resolved_date TEXT NOT NULL
        );
        """
    )
    con.executemany("INSERT INTO projects VALUES (?,?,?,?,?,?)", PROJECTS)
    start = dt.date(2025, 7, 1)
    rows = []
    for i in range(1, 41):
        pid = rng.choice([p[0] for p in PROJECTS if p[5] != "Planned"])
        sev = rng.choices(SEVERITIES, weights=[1, 2, 4, 3])[0]
        lo, hi = RES_RANGES[sev]
        minutes = rng.randint(lo, hi)
        day = start + dt.timedelta(days=rng.randint(0, 91))
        rows.append((i, pid, sev, minutes, day.isoformat()))
    con.executemany("INSERT INTO incidents VALUES (?,?,?,?,?)", rows)
    con.commit()
    con.close()


# --------------------------------------------------------------------------- main
MANIFEST = {
    "_comment": "Access tags per source. allowed_roles lists the TIERS (public/engineering/hr/finance) allowed to read it.",
    "documents": {
        "engineering_sop_v2.pdf": {"allowed_roles": ["engineering"], "title": "Engineering SOP v2"},
        "hr_leave_policy.pdf": {"allowed_roles": ["hr"], "title": "HR Leave Policy"},
        "company_handbook.pdf": {"allowed_roles": ["public"], "title": "Company Handbook"},
        "q3_project_budget.xlsx": {"allowed_roles": ["finance"], "title": "Q3 Project Budget"},
    },
    "databases": {
        "operations.db": {
            "allowed_roles": ["engineering", "finance"],
            "tables": {
                "projects": "Portfolio of internal projects: department, budget_usd, spent_usd and status (Active, Completed, On Hold, Planned).",
                "incidents": "Production incidents per project with severity (Critical, High, Medium, Low), resolution_minutes and resolved_date.",
            },
        }
    },
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    _build_pdf(OUT / "engineering_sop_v2.pdf", "Engineering SOP v2: Production Deployment and Operations",
               "INTERNAL - ENGINEERING", engineering_sop())
    _build_pdf(OUT / "hr_leave_policy.pdf", "HR Leave Policy", "CONFIDENTIAL - HR", hr_leave_policy())
    _build_pdf(OUT / "company_handbook.pdf", "Meridian Systems Company Handbook", "PUBLIC - ALL STAFF",
               company_handbook())
    build_xlsx(OUT / "q3_project_budget.xlsx")
    build_db(OUT / "operations.db")

    manifest_path = OUT / "manifest.json"
    existing = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}
    merged = dict(MANIFEST)
    # keep tags for user-uploaded documents across regenerations
    merged["documents"] = {**existing.get("documents", {}), **MANIFEST["documents"]}
    manifest_path.write_text(json.dumps(merged, indent=2), "utf-8")

    for f in sorted(OUT.iterdir()):
        if f.is_file():
            print(f"  {f.name:<28} {f.stat().st_size:>8,} bytes")
    print(f"Synthetic intranet pack written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
