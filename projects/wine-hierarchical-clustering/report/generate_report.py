"""
generate_report.py
------------------
Builds the publication-grade, 14-section PDF Project Report required by
`Project Instruction.pdf` for DS-206 Data Mining Final Individual Project (I22).

Reads all verified metrics and tables directly from `outputs/tables/` and embeds
all 10 high-resolution figures from `outputs/figures/`.
"""

from pathlib import Path
import matplotlib
import pandas as pd
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Paths & Fonts
# ---------------------------------------------------------------------------
REPORT_DIR = Path(__file__).resolve().parent
PROJ_DIR = REPORT_DIR.parent
TBL_DIR = PROJ_DIR / "outputs" / "tables"
FIG_DIR = PROJ_DIR / "outputs" / "figures"
LOGO_PATH = PROJ_DIR.parent.parent / "labs" / "labs_8_to_15_assets" / "uet_logo_color.png"
OUT_PDF = REPORT_DIR / "Muhammad_Arsalan_24PWAI0015_Data_Mining_Project_Report.pdf"

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-Italic", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BI", str(FONT_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-Mono", str(FONT_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-Bold", italic="DV-Italic", boldItalic="DV-BI")

# Color Palette (Academic Navy + Wine Burgundy Accent)
NAVY = colors.HexColor("#1B365D")
BURGUNDY = colors.HexColor("#7B1E3A")
SLATE = colors.HexColor("#2C3E50")
MUTED = colors.HexColor("#5D6D7E")
LIGHT_BG = colors.HexColor("#F4F6F9")
WINE_TINT = colors.HexColor("#FBF4F6")
BORDER = colors.HexColor("#CBD5E1")
ZEBRA = colors.HexColor("#F8FAFC")
HIGHLIGHT_ROW = colors.HexColor("#EBF5FB")

PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 3.6 * cm  # 1.8 cm left/right margins


# ---------------------------------------------------------------------------
# Custom Numbered Canvas ("Page X of Y" + clean header/footer on pages >= 2)
# ---------------------------------------------------------------------------
class AcademicCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int):
        pnum = self._pageNumber
        if pnum == 1:
            # Subtle top & bottom wine-navy accent bars on Cover Page
            self.setFillColor(NAVY)
            self.rect(0, PAGE_H - 0.55 * cm, PAGE_W, 0.55 * cm, stroke=0, fill=1)
            self.setFillColor(BURGUNDY)
            self.rect(0, PAGE_H - 0.72 * cm, PAGE_W, 0.17 * cm, stroke=0, fill=1)
            self.setFillColor(NAVY)
            self.rect(0, 0, PAGE_W, 0.45 * cm, stroke=0, fill=1)
            return

        # Running header
        self.saveState()
        self.setFont("DV-Bold", 8)
        self.setFillColor(NAVY)
        self.drawString(1.8 * cm, PAGE_H - 1.25 * cm, "DS-206 DATA MINING  |  FINAL INDIVIDUAL PROJECT (ID: I22)")
        self.setFont("DV", 8)
        self.setFillColor(MUTED)
        self.drawRightString(PAGE_W - 1.8 * cm, PAGE_H - 1.25 * cm, "Wine Sample Grouping with Hierarchical Clustering")
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.6)
        self.line(1.8 * cm, PAGE_H - 1.42 * cm, PAGE_W - 1.8 * cm, PAGE_H - 1.42 * cm)

        # Running footer
        self.line(1.8 * cm, 1.38 * cm, PAGE_W - 1.8 * cm, 1.38 * cm)
        self.setFont("DV", 8)
        self.setFillColor(MUTED)
        self.drawString(1.8 * cm, 0.95 * cm, "Muhammad Arsalan (24PWAI0015)  •  Department of AI & Data Science, UET Peshawar")
        self.setFont("DV-Bold", 8)
        self.setFillColor(NAVY)
        self.drawRightString(PAGE_W - 1.8 * cm, 0.95 * cm, f"Page {pnum} of {total_pages}")
        self.restoreState()


# ---------------------------------------------------------------------------
# Typography & Helper Builders
# ---------------------------------------------------------------------------
def build_styles():
    ss = getSampleStyleSheet()
    return {
        "title_uni": ParagraphStyle("tu", fontName="DV-Bold", fontSize=14, leading=18, alignment=TA_CENTER, textColor=NAVY),
        "title_dept": ParagraphStyle("td", fontName="DV", fontSize=10.5, leading=14, alignment=TA_CENTER, textColor=SLATE),
        "title_main": ParagraphStyle("tm", fontName="DV-Bold", fontSize=20, leading=25, alignment=TA_CENTER, textColor=NAVY, spaceBefore=6, spaceAfter=6),
        "title_sub": ParagraphStyle("ts", fontName="DV-Italic", fontSize=11, leading=15, alignment=TA_CENTER, textColor=BURGUNDY),
        "h1": ParagraphStyle("h1", fontName="DV-Bold", fontSize=13.5, leading=17, textColor=NAVY, spaceBefore=12, spaceAfter=5, keepWithNext=True),
        "h2": ParagraphStyle("h2", fontName="DV-Bold", fontSize=10.8, leading=14, textColor=BURGUNDY, spaceBefore=8, spaceAfter=3, keepWithNext=True),
        "body": ParagraphStyle("bd", fontName="DV", fontSize=9.4, leading=13.6, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=5),
        "body_left": ParagraphStyle("bdl", fontName="DV", fontSize=9.2, leading=13, textColor=SLATE, alignment=TA_LEFT, spaceAfter=4),
        "bullet": ParagraphStyle("bl", fontName="DV", fontSize=9.2, leading=13.2, textColor=SLATE, leftIndent=12, spaceAfter=3, alignment=TA_JUSTIFY),
        "caption": ParagraphStyle("cap", fontName="DV-Italic", fontSize=8.3, leading=11.2, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8),
        "callout": ParagraphStyle("co", fontName="DV", fontSize=9.0, leading=13.0, textColor=SLATE, alignment=TA_JUSTIFY),
        "code": ParagraphStyle("cd", fontName="DV-Mono", fontSize=7.4, leading=9.8, textColor=colors.HexColor("#1E293B")),
        "th": ParagraphStyle("th", fontName="DV-Bold", fontSize=7.8, leading=10.0, textColor=colors.white, alignment=TA_CENTER),
        "td": ParagraphStyle("tdc", fontName="DV", fontSize=7.6, leading=9.8, textColor=SLATE, alignment=TA_CENTER),
        "td_l": ParagraphStyle("tdl", fontName="DV", fontSize=7.6, leading=9.8, textColor=SLATE, alignment=TA_LEFT),
        "td_b": ParagraphStyle("tdb", fontName="DV-Bold", fontSize=7.6, leading=9.8, textColor=NAVY, alignment=TA_CENTER),
        "ref": ParagraphStyle("rf", fontName="DV", fontSize=8.2, leading=10.6, textColor=SLATE, leftIndent=15, firstLineIndent=-15, spaceAfter=2.2, alignment=TA_JUSTIFY),
        "toc_item": ParagraphStyle("toc", fontName="DV", fontSize=9.5, leading=15, textColor=SLATE),
    }


def section_header(num: int, title: str, st: dict) -> KeepTogether:
    return KeepTogether([
        Paragraph(f"{num}. {title}", st["h1"]),
        HRFlowable(width="100%", thickness=1.1, color=BURGUNDY, spaceBefore=0, spaceAfter=6),
    ])


def callout_box(title: str, html_body: str, st: dict, bg=LIGHT_BG, bar=NAVY) -> Table:
    content = Paragraph(f"<b><font color='#1B365D'>{title}</font></b><br/>{html_body}", st["callout"])
    t = Table([[content]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3.5, bar),
        ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def code_box(title: str, code_text: str, st: dict) -> KeepTogether:
    hdr = Paragraph(f"<b><font color='white'>{title}</font></b>", ParagraphStyle("ch", fontName="DV-Bold", fontSize=8.2, textColor=colors.white))
    pre = Preformatted(code_text.strip("\n"), st["code"])
    t = Table([[hdr], [pre]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, 0), 4),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
        ("TOPPADDING", (0, 1), (-1, 1), 6),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
    ]))
    return KeepTogether([t, Spacer(1, 6)])


def figure_block(filename: str, caption: str, st: dict, max_w: float = CONTENT_W, max_h: float = 10.5 * cm) -> KeepTogether:
    img_path = FIG_DIR / filename
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    img = Image(str(img_path), width=iw * ratio, height=ih * ratio)
    img.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 3), img, Paragraph(caption, st["caption"])])


def styled_table(headers: list[str], rows: list[list], col_widths: list[float], st: dict, left_cols: set[int] = None, highlight_rows: set[int] = None) -> Table:
    left_cols = left_cols or set()
    highlight_rows = highlight_rows or set()
    data = [[Paragraph(str(h), st["th"]) for h in headers]]
    for r_idx, row in enumerate(rows):
        styled_row = []
        for c_idx, val in enumerate(row):
            if r_idx in highlight_rows:
                style = st["td_l"] if c_idx in left_cols else st["td_b"]
                styled_row.append(Paragraph(f"<b>{val}</b>", style))
            else:
                style = st["td_l"] if c_idx in left_cols else st["td"]
                styled_row.append(Paragraph(str(val), style))
        data.append(styled_row)

    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("BOX", (0, 0), (-1, -1), 0.7, NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    for r_idx in range(len(rows)):
        bg = HIGHLIGHT_ROW if r_idx in highlight_rows else (ZEBRA if r_idx % 2 == 1 else colors.white)
        cmds.append(("BACKGROUND", (0, r_idx + 1), (-1, r_idx + 1), bg))
    t.setStyle(TableStyle(cmds))
    return t


def bullet_list(items: list[str], st: dict) -> ListFlowable:
    return ListFlowable(
        [ListItem(Paragraph(it, st["bullet"]), leftIndent=10, value="•") for it in items],
        bulletType="bullet",
        bulletFontName="DV-Bold",
        bulletColor=BURGUNDY,
        spaceBefore=2,
        spaceAfter=5,
    )


# ---------------------------------------------------------------------------
# Main PDF Builder
# ---------------------------------------------------------------------------
def build_pdf():
    st = build_styles()

    # Load verified result CSV tables generated by main.py
    df_audit = pd.read_csv(TBL_DIR / "01_dataset_audit.csv")
    df_stats = pd.read_csv(TBL_DIR / "02_descriptive_statistics.csv")
    df_var = pd.read_csv(TBL_DIR / "04_variance_normalization_impact.csv")
    df_prep = pd.read_csv(TBL_DIR / "05_preprocessing_sensitivity_k3.csv")
    df_eval_all = pd.read_csv(TBL_DIR / "06_linkage_evaluation_k2_to_k8.csv")
    df_eval_k3 = pd.read_csv(TBL_DIR / "07_linkage_comparison_k3.csv")
    df_prof_comp = pd.read_csv(TBL_DIR / "08_complete_k3_profiles_original.csv")
    df_prof_avg = pd.read_csv(TBL_DIR / "10_average_k3_profiles_original.csv")
    df_prof_ward = pd.read_csv(TBL_DIR / "11_ward_k3_profiles_original.csv")
    df_bonus = pd.read_csv(TBL_DIR / "12_bonus_combined_red_white_validation.csv")

    story = []

    # =======================================================================
    # 1. TITLE PAGE (Compact layout so Executive Summary fits cleanly on Page 1)
    # =======================================================================
    story.append(Spacer(1, 0.25 * cm))
    if LOGO_PATH.exists():
        logo = Image(str(LOGO_PATH), width=2.45 * cm, height=2.45 * cm)
        logo.hAlign = "CENTER"
        story.append(logo)
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("UNIVERSITY OF ENGINEERING &amp; TECHNOLOGY, PESHAWAR", st["title_uni"]))
    story.append(Paragraph("Department of Artificial Intelligence &amp; Data Science", st["title_dept"]))
    story.append(Paragraph("BS Artificial Intelligence &amp; Data Science — 5th Semester", st["title_dept"]))
    story.append(Spacer(1, 0.35 * cm))

    badge = Table(
        [[Paragraph("<b><font color='white'>DS-206 DATA MINING  •  FINAL INDIVIDUAL PROJECT  •  PROJECT ID: I22 (INTERMEDIATE)</font></b>",
                    ParagraphStyle("bg", fontName="DV-Bold", fontSize=8.6, alignment=TA_CENTER, textColor=colors.white))]],
        colWidths=[CONTENT_W],
    )
    badge.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BURGUNDY),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(badge)
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("Wine Sample Grouping with Hierarchical Clustering", st["title_main"]))
    story.append(Paragraph("A Comparative Empirical Study of Single, Complete, and Average Linkage<br/>(with Ward's Benchmark &amp; Unsupervised Cross-Variety Validation)", st["title_sub"]))
    story.append(Spacer(1, 0.45 * cm))

    meta_rows = [
        ["Student Name", "Muhammad Arsalan"],
        ["Registration Number", "24PWAI0015"],
        ["Project ID & Level", "I22 — Intermediate (Individual Project)"],
        ["Course & Code", "Data Mining (DS-206)"],
        ["Course Instructor", "Mr. Hasnain Shakeel"],
        ["Dataset Source", "UCI Machine Learning Repository — Wine Quality (ID: 186)"],
        ["GitHub Repository", '<a href="https://github.com/24pwai0015-max/data-mining/tree/main/projects/wine-hierarchical-clustering" color="#1B365D"><u>github.com/24pwai0015-max/data-mining</u></a> (projects/wine-hierarchical-clustering)'],
        ["Submission Date", "20 December 2026"],
    ]
    meta_tbl = Table(
        [[Paragraph(f"<b>{k}</b>", ParagraphStyle("mk", fontName="DV-Bold", fontSize=8.7, textColor=NAVY)),
          Paragraph(v, ParagraphStyle("mv", fontName="DV", fontSize=8.5, textColor=SLATE))] for k, v in meta_rows],
        colWidths=[4.6 * cm, CONTENT_W - 4.6 * cm],
    )
    meta_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.9, NAVY),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("TOPPADDING", (0, 0), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 0.35 * cm))

    story.append(callout_box(
        "Executive Summary",
        "This study applies bottom-up Agglomerative Hierarchical Clustering to the official UCI Wine Quality dataset "
        "using strictly unsupervised physicochemical features (excluding sensory quality labels from all clustering inputs). "
        "We demonstrate quantitatively that without Z-score normalization, two sulfur dioxide attributes account for "
        "<b>99.5% of raw Euclidean variance</b>, masking nine critical chemical properties, and that gentle 1st–99th "
        "percentile Winsorization prevents extreme chemical outliers from collapsing top-level dendrogram merges while "
        "retaining all 1,359 unique red wine records. Comparing the three required linkage methods—<b>Single</b>, "
        "<b>Complete</b>, and <b>Average</b> (plus <b>Ward's linkage</b> as a reference benchmark)—reveals a clear trade-off: "
        "Single linkage fails via severe chaining (99.7% in one cluster, Calinski–Harabasz = 8.72); Average linkage "
        "achieves the highest dendrogram distance faithfulness (Cophenetic <i>r</i> = 0.7547) and isolates niche anomalies; "
        "and <b>Complete linkage at K = 3</b> delivers the strongest balanced, practically interpretable wine taxonomy "
        "(1,092 core balanced dry reds, 177 high-acidity full-bodied reds, and 90 sweet/high-SO<sub>2</sub> reds). "
        "In a bonus cross-variety experiment on 5,320 combined Red and White wines with variety labels hidden, "
        "Complete linkage independently rediscovers Red vs. White chemistry at <b>87.1% purity (ARI = 0.534)</b> "
        "and Ward's benchmark reaches <b>97.1% purity (ARI = 0.883)</b>.",
        st, bg=WINE_TINT, bar=BURGUNDY,
    ))
    story.append(PageBreak())

    # =======================================================================
    # TABLE OF CONTENTS (Quick Navigation Page before Section 2)
    # =======================================================================
    story.append(Paragraph("Table of Contents", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1.1, color=BURGUNDY, spaceBefore=0, spaceAfter=8))
    toc_entries = [
        ("1.", "Title Page &amp; Executive Summary", "Page 1"),
        ("2.", "Introduction", "Page 3"),
        ("3.", "Problem Statement", "Page 3"),
        ("4.", "Project Objectives", "Page 3"),
        ("5.", "Dataset Description and Source", "Page 4"),
        ("6.", "Data Preprocessing (Deduplication, Outlier Capping &amp; Normalization Proof)", "Page 5"),
        ("7.", "Exploratory Data Analysis (EDA)", "Page 6"),
        ("8.", "Methodology and Algorithms (Agglomerative Clustering, Linkage Criteria &amp; Metrics)", "Page 8"),
        ("9.", "Python Implementation &amp; Software Architecture", "Page 9"),
        ("10.", "Results and Performance Evaluation (Dendrograms, K = 2..8 &amp; Bonus Validation)", "Page 10"),
        ("11.", "Discussion and Findings (Oenological Cluster Profiling &amp; Post-Hoc Quality)", "Page 13"),
        ("12.", "Limitations", "Page 14"),
        ("13.", "Conclusion", "Page 15"),
        ("14.", "References &amp; Academic Integrity Acknowledgment", "Page 15"),
    ]
    toc_rows = [[Paragraph(f"<b>{n}</b>", st["td_b"]), Paragraph(t, st["td_l"]), Paragraph(p, st["td"])] for n, t, p in toc_entries]
    toc_tbl = Table(toc_rows, colWidths=[1.1 * cm, CONTENT_W - 3.3 * cm, 2.2 * cm])
    toc_tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.3, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(toc_tbl)
    story.append(Spacer(1, 0.6 * cm))
    story.append(callout_box(
        "Reproducibility &amp; Repository Deliverables Checklist",
        '<b>Full Source Repository:</b><br/>'
        '<a href="https://github.com/24pwai0015-max/data-mining/tree/main/projects/wine-hierarchical-clustering" color="#1B365D">'
        '<u>https://github.com/24pwai0015-max/data-mining/tree/main/projects/wine-hierarchical-clustering</u></a><br/>'
        "All results, tables, and high-DPI figures in this report are generated reproducibly by <b>main.py</b> "
        "and the modular <b>src/</b> Python package. The standalone, Google Colab-ready Jupyter Notebook "
        "(<b>Wine_Hierarchical_Clustering.ipynb</b>) automatically fetches the official UCI Wine Quality archive "
        "if executed outside the repository. Also included in the repository are the interactive Streamlit demo app "
        "(<b>app.py</b>), raw and clustered CSV datasets in <b>data/</b>, exported CSV tables in <b>outputs/tables/</b>, "
        "and all 10 high-resolution 300-DPI figures in <b>outputs/figures/</b>.",
        st,
    ))
    story.append(PageBreak())

    # =======================================================================
    # 2. INTRODUCTION
    # =======================================================================
    story.append(section_header(2, "Introduction", st))
    story.append(Paragraph(
        "Unsupervised data mining enables analysts to uncover hidden structures, natural taxonomies, and anomalous "
        "sub-populations in multivariate datasets without relying on pre-assigned class labels. In modern viticulture "
        "and oenology (wine science), routine laboratory testing measures physicochemical attributes—such as acidity, "
        "residual sugar, chlorides, sulfur dioxide preservatives, density, pH, sulphates, and alcohol content—far faster "
        "and more objectively than human sensory panels. Grouping wine samples directly from these laboratory measurements "
        "helps winemakers standardize production batches, detect chemical anomalies, identify distinct style profiles "
        "(e.g., dry full-bodied vs. sweet preserved wines), and support targeted quality control.",
        st["body"],
    ))
    story.append(Paragraph(
        "Among clustering paradigms taught in DS-206 Data Mining (Lectures 9–11), <b>Hierarchical Agglomerative Clustering</b> "
        "offers two decisive advantages over partitioning methods like K-Means for exploratory wine analysis: "
        "(1) it does <i>not</i> require specifying the number of groups <i>K</i> in advance, and (2) it produces a "
        "<b>dendrogram</b>—a transparent tree diagram that reveals both fine-grained chemical niches and broad style families "
        "simultaneously. However, hierarchical clustering outcomes depend critically on feature normalization, extreme outlier "
        "handling, and the choice of <b>linkage criterion</b> (Single, Complete, Average, or Ward). This project systematically "
        "implements, visualizes, evaluates, and interprets these linkage methods on the benchmark UCI Wine Quality dataset.",
        st["body"],
    ))

    # =======================================================================
    # 3. PROBLEM STATEMENT
    # =======================================================================
    story.append(section_header(3, "Problem Statement", st))
    story.append(Paragraph(
        "Given multivariate physicochemical measurements of wine samples without using sensory quality scores or variety "
        "labels as clustering inputs, how can we reliably discover natural, chemically coherent wine groups using "
        "agglomerative hierarchical clustering? Three core technical challenges make this problem non-trivial:",
        st["body"],
    ))
    story.append(bullet_list([
        "<b>Severe Scale Disparity Across Features:</b> Raw physicochemical attributes span four orders of magnitude "
        "(e.g., <i>chlorides</i> around 0.08 g/dm<sup>3</sup> vs. <i>total sulfur dioxide</i> up to 289 mg/dm<sup>3</sup>). "
        "Unscaled Euclidean distance becomes dominated by a single large-range variable, discarding multivariate chemistry.",
        "<b>Right-Skewed Chemical Outliers:</b> Real fermentation and preservation processes create legitimate extreme readings "
        "(e.g., chlorides at +10.6σ and residual sugar at +9.6σ) that can force hierarchical trees to peel off 1–2 samples "
        "at top merge heights instead of revealing major population structure.",
        "<b>Linkage Sensitivity &amp; Metric Pitfalls:</b> Single, Complete, and Average linkage define inter-cluster distance "
        "differently, leading to dramatically different dendrograms. Moreover, standard scalar metrics such as mean Silhouette "
        "Score can appear artificially high when a linkage method suffers from <i>chaining</i> (assigning 99% of data to one "
        "cluster and isolating 1–2 outliers). Choosing both the best linkage method and a sensible cut height <i>K</i> therefore "
        "requires combining dendrogram inspection with multiple complementary evaluation metrics and domain profiling.",
    ], st))

    # =======================================================================
    # 4. PROJECT OBJECTIVES
    # =======================================================================
    story.append(section_header(4, "Project Objectives", st))
    story.append(Paragraph("Aligned strictly with assigned Project ID <b>I22</b>, this study pursues six measurable objectives:", st["body"]))
    story.append(bullet_list([
        "<b>Objective 1 (Data Auditing &amp; Unsupervised Preprocessing):</b> Acquire the official UCI Wine Quality dataset, "
        "audit missing values and exact duplicates, separate purely physicochemical inputs from sensory labels, restrain "
        "extreme outlier leverage via 1st–99th percentile Winsorization, and apply Z-score standardization with quantitative justification.",
        "<b>Objective 2 (Exploratory Data Analysis):</b> Characterize all 11 chemical features using summary statistics, "
        "skewness, IQR outlier counts, distribution plots, and a Pearson correlation matrix.",
        "<b>Objective 3 (Linkage Implementation &amp; Dendrogram Visualization):</b> Implement Agglomerative Hierarchical "
        "Clustering using the three required linkage rules—<b>Single</b>, <b>Complete</b>, and <b>Average</b>—plus <b>Ward's "
        "linkage</b> as a Lecture 10–11 benchmark, and construct annotated dendrograms to determine a sensible cut level <i>K</i>.",
        "<b>Objective 4 (Multi-Metric Quality Comparison):</b> Evaluate all linkage methods across <i>K</i> = 2 to 8 using "
        "<b>Silhouette Score</b>, per-sample Silhouette plots, <b>Cophenetic Correlation Coefficient (<i>r</i>)</b>, "
        "<b>Davies–Bouldin Index</b>, <b>Calinski–Harabasz Index</b>, and cluster-balance diagnostics.",
        "<b>Objective 5 (Chemical Profiling &amp; Post-Hoc Interpretation):</b> Interpret each discovered wine cluster in "
        "original physical units and standardized Z-scores via PCA 2D projection and centroid heatmaps, then examine post-hoc "
        "relationships with sensory quality.",
        "<b>Objective 6 (Bonus External Unsupervised Validation):</b> Validate linkage effectiveness on the combined Red + "
        "White UCI dataset (<i>n</i> = 5,320 unique samples) with variety labels hidden, quantifying unsupervised recovery "
        "via Variety Purity and Adjusted Rand Index (ARI).",
    ], st))

    # =======================================================================
    # 5. DATASET DESCRIPTION AND SOURCE
    # =======================================================================
    story.append(section_header(5, "Dataset Description and Source", st))
    story.append(Paragraph(
        "The dataset is the official <b>Wine Quality</b> benchmark collected by Cortez et al. (2009) from red and white "
        "variants of the Portuguese <i>Vinho Verde</i> wine, hosted at the <b>UCI Machine Learning Repository</b> "
        "(Dataset ID 186; <u>https://archive.ics.uci.edu/dataset/186/wine+quality</u>). The archive provides two "
        "semicolon-delimited CSV files: <b>winequality-red.csv</b> (1,599 instances; our primary clustering dataset for crisp "
        "dendrogram legibility and detailed chemical profiling) and <b>winequality-white.csv</b> (4,898 instances; combined "
        "with Red Wine in our bonus 5,320-sample unsupervised cross-variety validation). Each record contains 11 continuous "
        "laboratory measurements and 1 discrete sensory quality score (0–10, median of at least three wine experts).",
        st["body"],
    ))

    audit_headers = ["Dataset", "Raw Rows", "Cols", "Features", "Missing", "Exact Dups", "Unique Rows"]
    audit_rows = [[r["dataset"], r["raw_rows"], r["columns"], r["feature_count"], r["missing_values"], r["exact_duplicate_rows"], r["unique_rows"]] for _, r in df_audit.iterrows()]
    story.append(styled_table(audit_headers, audit_rows, [4.6*cm, 2.0*cm, 1.3*cm, 1.8*cm, 1.7*cm, 2.1*cm, 2.3*cm], st, left_cols={0}, highlight_rows={0}))
    story.append(Paragraph("Table 1: Official UCI Wine Quality Dataset Audit (Primary Study: Red Wine; Bonus Validation: Red + White Combined).", st["caption"]))

    schema_headers = ["#", "Attribute Name", "Physical Unit", "Oenological Meaning", "Role in Pipeline"]
    schema_rows = [
        ["1", "fixed acidity", "g(tartaric acid)/dm³", "Non-volatile acids (structure &amp; crispness)", "Clustering Input"],
        ["2", "volatile acidity", "g(acetic acid)/dm³", "Steam-distillable acids (excess gives vinegar taste)", "Clustering Input"],
        ["3", "citric acid", "g/dm³", "Adds freshness and bright flavor", "Clustering Input"],
        ["4", "residual sugar", "g/dm³", "Sugar remaining after fermentation stops", "Clustering Input"],
        ["5", "chlorides", "g(NaCl)/dm³", "Salt content / mineral salinity", "Clustering Input"],
        ["6", "free sulfur dioxide", "mg/dm³", "Active SO₂ preventing microbial growth &amp; oxidation", "Clustering Input"],
        ["7", "total sulfur dioxide", "mg/dm³", "Free + bound SO₂ (high levels noticeable in aroma)", "Clustering Input"],
        ["8", "density", "g/cm³", "Mass per volume (increases with sugar, drops with alcohol)", "Clustering Input"],
        ["9", "pH", "0–14 scale", "Acidity intensity (lower pH = more acidic)", "Clustering Input"],
        ["10", "sulphates", "g(K₂SO₄)/dm³", "Additive supporting SO₂ antimicrobial stability", "Clustering Input"],
        ["11", "alcohol", "% by volume", "Ethanol percentage from grape fermentation", "Clustering Input"],
        ["12", "quality", "Score (3–8 observed)", "Median sensory rating by human wine experts", "EXCLUDED (Post-Hoc Only)"],
    ]
    t_schema = styled_table(schema_headers, schema_rows, [0.8*cm, 3.2*cm, 3.0*cm, 6.2*cm, 2.6*cm], st, left_cols={1, 2, 3}, highlight_rows={11})
    t_schema.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 2.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8)]))
    story.append(KeepTogether([
        t_schema,
        Paragraph("Table 2: Attribute Schema of the UCI Wine Quality Dataset (Strict Unsupervised Feature Separation Enforced).", st["caption"]),
    ]))

    # =======================================================================
    # 6. DATA PREPROCESSING
    # =======================================================================
    story.append(section_header(6, "Data Preprocessing", st))
    story.append(Paragraph(
        "Distance-based clustering algorithms are uniquely sensitive to duplicate records, unscaled feature magnitudes, "
        "and extreme outliers. Every preprocessing step below was selected empirically and verified quantitatively:",
        st["body"],
    ))
    story.append(bullet_list([
        "<b>Step 1 — Missing Value Verification:</b> Automated inspection confirmed <b>0 missing values</b> across all 12 "
        "columns in both the Red (1,599 rows) and White (4,898 rows) datasets; therefore, no imputation was required.",
        "<b>Step 2 — Exact Duplicate Removal:</b> The Red Wine CSV contains <b>240 exact duplicate rows</b> (15.0% of raw "
        "records), likely arising from repeated tastings of identical wine lots. Leaving duplicates intact artificially "
        "inflates local cluster density and creates zero-distance merges at the base of the dendrogram. Dropping exact "
        "duplicates yields <b>1,359 unique Red Wine samples</b> (and 3,961 unique White Wine samples).",
        "<b>Step 3 — Strict Target Exclusion:</b> The sensory <i>quality</i> column (and <i>wine_type</i> in the bonus "
        "experiment) was removed prior to scaling and distance calculation, guaranteeing 100% unsupervised grouping.",
        "<b>Step 4 — Outlier Investigation &amp; 1st–99th Percentile Winsorization:</b> IQR screening revealed heavy right "
        "skewness in <i>chlorides</i> (skew = +5.50, max Z = +10.6σ), <i>residual sugar</i> (skew = +4.55, max Z = +9.6σ), "
        "<i>sulphates</i> (skew = +2.41), and <i>total sulfur dioxide</i> (skew = +1.54). Rather than deleting rows—which "
        "would discard legitimate specialty wines (e.g., sweet late-harvest or high-SO₂ lots)—we applied gentle "
        "<b>1st–99th percentile Winsorization</b> (capping only the outermost 1% tails per feature). This retains all "
        "<b>1,359 unique wines</b> while stopping extreme singletons from dominating top dendrogram splits (Figure 1).",
        "<b>Step 5 — Z-Score Standardization (StandardScaler):</b> Each feature was transformed via "
        "<i>z = (x − μ) / σ</i> so every attribute has mean 0 and unit variance (1/11 = 9.09% share of total Euclidean "
        "variance). As Table 3 and Figure 2 prove, without normalization <i>total sulfur dioxide</i> (90.6%) and "
        "<i>free sulfur dioxide</i> (8.9%) alone account for <b>99.5% of total raw variance</b>—reducing an 11-feature "
        "clustering problem into a 1-dimensional SO₂ sort!",
    ], st))

    var_headers = ["Feature", "Raw Std (σ)", "Raw Variance", "Raw Variance Share (%)", "Scaled Variance Share (%)"]
    var_rows = [[r["Feature"], f"{r['Raw Std']:.4f}", f"{r['Raw Variance']:.4f}", f"{r['Raw Variance Share (%)']:.3f}%", f"{r['Scaled Variance Share (%)']:.2f}%"] for _, r in df_var.iterrows()]
    story.append(KeepTogether([
        styled_table(var_headers, var_rows, [4.2*cm, 2.5*cm, 2.8*cm, 3.2*cm, 3.1*cm], st, left_cols={0}, highlight_rows={0, 1}),
        Paragraph("Table 3: Proof of Scale Dominance — Raw vs. Z-Score Standardized Euclidean Variance Contribution.", st["caption"]),
    ]))

    story.append(figure_block("fig02_eda_boxplots_outliers.png", "Figure 1: Standardized Feature Boxplots Before vs. After 1st–99th Percentile Winsorization (n = 1,359).", st, max_h=8.4 * cm))

    # Preprocessing sensitivity table (Complete Linkage at K=3)
    df_prep_c = df_prep[df_prep["Linkage"] == "Complete"].reset_index(drop=True)
    p_headers = ["Preprocessing Pipeline (Complete, K=3)", "Coph. r", "Silh.", "Davies-<br/>Bouldin", "Calinski-<br/>Harabasz", "Max<br/>Clust %", "Cluster Sizes"]
    p_rows = [[r["Preprocessing"], f"{r['Cophenetic r']:.4f}", f"{r['Silhouette']:.4f}", f"{r['Davies-Bouldin']:.3f}", f"{r['Calinski-Harabasz']:.1f}", f"{r['Largest Cluster %']:.1f}%", r["Cluster Sizes"]] for _, r in df_prep_c.iterrows()]
    story.append(KeepTogether([
        styled_table(p_headers, p_rows, [5.0*cm, 1.5*cm, 1.5*cm, 1.7*cm, 1.9*cm, 1.6*cm, 2.6*cm], st, left_cols={0}, highlight_rows={2}),
        Paragraph("Table 4: Quantitative Sensitivity of Complete Linkage (K = 3) to Normalization and Outlier Capping.", st["caption"]),
    ]))

    story.append(figure_block("fig04_normalization_impact.png", "Figure 2: (a) Feature Variance Dominance Before vs. After Z-Score Scaling; (b) Complete Linkage Sensitivity Across Preprocessing Choices.", st, max_h=6.8 * cm))

    # =======================================================================
    # 7. EXPLORATORY DATA ANALYSIS
    # =======================================================================
    story.append(section_header(7, "Exploratory Data Analysis", st))
    story.append(Paragraph(
        "Before clustering, we examined univariate distributions, skewness, outlier prevalence, and pairwise linear "
        "correlations across the 1,359 unique Red Wine samples (Table 5, Figure 3, and Figure 4). Key patterns emerged:",
        st["body"],
    ))
    story.append(bullet_list([
        "<b>Asymmetric vs. Symmetric Chemistry:</b> <i>Density</i> (skew = +0.04) and <i>pH</i> (skew = +0.23) are nearly "
        "bell-shaped, whereas <i>chlorides</i> (+5.50, 87 IQR outliers), <i>residual sugar</i> (+4.55, 126 IQR outliers), "
        "and <i>sulphates</i> (+2.41, 55 IQR outliers) exhibit pronounced right tails representing sweet or mineral-heavy wines.",
        "<b>Strong Physical &amp; Chemical Correlations (Figure 4):</b> <i>Fixed acidity</i> correlates negatively with "
        "<i>pH</i> (<i>r</i> = −0.69, reflecting acid chemistry) and positively with both <i>citric acid</i> (<i>r</i> = +0.67) "
        "and <i>density</i> (<i>r</i> = +0.67). <i>Free</i> and <i>total sulfur dioxide</i> correlate tightly (<i>r</i> = +0.67), "
        "while <i>alcohol</i> correlates negatively with <i>density</i> (<i>r</i> = −0.50, since ethanol is less dense than water).",
        "<b>Post-Hoc Quality Signals:</b> Although excluded from clustering, sensory <i>quality</i> shows its strongest positive "
        "correlation with <i>alcohol</i> (<i>r</i> = +0.48) and negative correlation with <i>volatile acidity</i> (<i>r</i> = −0.40). "
        "This provides an objective domain lens for interpreting our unsupervised clusters later.",
    ], st))

    st_headers = ["Feature", "Mean", "Std", "Min", "Median", "Max", "Skew", "IQR Out."]
    st_rows = [[r["Feature"], f"{r['Mean']:.3f}", f"{r['Std']:.3f}", f"{r['Min']:.3f}", f"{r['Median']:.3f}", f"{r['Max']:.3f}", f"{r['Skewness']:+.2f}", f"{r['IQR Outliers']} ({r['Outlier %']:.1f}%)"] for _, r in df_stats.iterrows()]
    story.append(KeepTogether([
        styled_table(st_headers, st_rows, [3.5*cm, 1.5*cm, 1.5*cm, 1.5*cm, 1.6*cm, 1.7*cm, 1.5*cm, 3.0*cm], st, left_cols={0}, highlight_rows={11}),
        Paragraph("Table 5: Descriptive Statistics, Skewness, and 1.5×IQR Outlier Counts for Unique Red Wine Samples (n = 1,359).", st["caption"]),
    ]))

    story.append(figure_block("fig01_eda_distributions.png", "Figure 3: Distributions, Medians (Dashed Lines), and Skewness of All 11 Physicochemical Features and Post-Hoc Quality.", st, max_h=9.6 * cm))
    story.append(figure_block("fig03_correlation_heatmap.png", "Figure 4: Annotated Lower-Triangle Pearson Correlation Matrix of Red Wine Physicochemical Measurements.", st, max_h=9.6 * cm))

    # =======================================================================
    # 8. METHODOLOGY AND ALGORITHMS
    # =======================================================================
    story.append(section_header(8, "Methodology and Algorithms", st))
    story.append(Paragraph("8.1 Bottom-Up Agglomerative Hierarchical Clustering", st["h2"]))
    story.append(Paragraph(
        "Agglomerative clustering constructs a nested hierarchy from the bottom up: (1) initialize each of the <i>n</i> = 1,359 "
        "standardized wine vectors as its own singleton cluster; (2) compute the <i>n × n</i> pairwise <b>Euclidean distance "
        "matrix</b> d(x, y) = √[∑<sub>j=1..11</sub> (x<sub>j</sub> − y<sub>j</sub>)<sup>2</sup>]; (3) repeatedly locate and merge "
        "the two clusters <i>A</i> and <i>B</i> minimizing the chosen inter-cluster <b>linkage distance</b> D(A, B); and "
        "(4) record every merge height in the <i>(n − 1) × 4</i> linkage matrix <b>Z</b> until all samples unite into a single "
        "root cluster. Cutting the resulting <b>dendrogram</b> horizontally at height <i>h</i> yields <i>K</i> disjoint clusters "
        "equal to the number of vertical branches intersected by the cut line.",
        st["body"],
    ))

    story.append(Paragraph("8.2 Linkage Criteria Compared", st["h2"]))
    lnk_headers = ["Linkage Method", "Mathematical Formula D(A, B)", "Geometric Behavior &amp; Trade-Offs"]
    lnk_rows = [
        ["Single (Required)", "min { d(a, b) : a ∈ A, b ∈ B }", "Merges by closest pair. Detects elongated shapes, but suffers severely from the chaining effect on overlapping real-world data."],
        ["Complete (Required)", "max { d(a, b) : a ∈ A, b ∈ B }", "Merges by farthest pair (cluster diameter). Strongly resists chaining and yields compact, balanced clusters; moderately sensitive to extreme outliers (mitigated by our Winsorization)."],
        ["Average / UPGMA (Required)", "(1 / |A||B|) ∑<sub>a∈A</sub> ∑<sub>b∈B</sub> d(a, b)", "Compromise between Single and Complete using mean pairwise distance. Preserves global pairwise distances faithfully (highest Cophenetic r), though can isolate niche sub-groups."],
        ["Ward's Method (Benchmark)", "√[ (2|A||B|)/(|A|+|B|) ] · ‖μ<sub>A</sub> − μ<sub>B</sub>‖<sub>2</sub>", "Minimizes total within-cluster sum-of-squares (SSE) increase at each merge. Produces highly compact, equal-sized spherical clusters (reference from Lectures 10–11)."],
    ]
    story.append(styled_table(lnk_headers, lnk_rows, [3.0*cm, 5.2*cm, 7.6*cm], st, left_cols={0, 1, 2}, highlight_rows={1}))
    story.append(Paragraph("Table 6: Mathematical Definitions and Characteristics of the Four Linkage Criteria Evaluated.", st["caption"]))

    story.append(Paragraph("8.3 Cluster Quality Evaluation Framework", st["h2"]))
    story.append(Paragraph(
        "Because no single metric tells the whole story in unsupervised learning, we combine five complementary metrics:",
        st["body"],
    ))
    story.append(bullet_list([
        "<b>Silhouette Score s(i) = (b(i) − a(i)) / max(a(i), b(i)) ∈ [−1, +1]:</b> Compares intra-cluster cohesion <i>a(i)</i> "
        "against nearest-neighbor cluster separation <i>b(i)</i>. Values near +1 denote strong fit. <i>Crucially, we also plot "
        "per-sample Silhouette distributions and cluster sizes</i> because tiny outlier clusters inflate mean Silhouette artificially.",
        "<b>Cophenetic Correlation Coefficient (<i>r</i> ∈ [−1, +1]):</b> Pearson correlation between original pairwise "
        "Euclidean distances and the dendrogram's cophenetic (merge-height) distances. Values above 0.70 indicate that the "
        "tree structure faithfully represents the original 11-dimensional geometry.",
        "<b>Calinski–Harabasz Index (CH, higher is better):</b> Ratio of between-cluster dispersion to within-cluster dispersion; "
        "immediately penalizes degenerate chaining partitions (where CH collapses near single digits).",
        "<b>Davies–Bouldin Index (DB, lower is better):</b> Average worst-case ratio of within-cluster scatter to between-cluster "
        "centroid separation; rewards compact, well-separated clusters.",
        "<b>External Validation (Bonus Study Only — Purity &amp; Adjusted Rand Index, ARI):</b> Used strictly post-hoc on the "
        "combined Red + White dataset to measure agreement with hidden variety labels (ARI = 1.0 perfect recovery; 0.0 random).",
    ], st))

    # =======================================================================
    # 9. PYTHON IMPLEMENTATION
    # =======================================================================
    story.append(section_header(9, "Python Implementation", st))
    story.append(Paragraph(
        "The project is implemented cleanly in Python 3.12 using <b>Pandas</b>, <b>NumPy</b>, <b>SciPy</b>, "
        "<b>Scikit-Learn</b>, <b>Matplotlib</b>, and <b>Seaborn</b>. Code is separated into modular, single-responsibility "
        "files under <i>projects/wine-hierarchical-clustering/</i> and executed identically inside both <b>main.py</b> and "
        "<b>Wine_Hierarchical_Clustering.ipynb</b>.",
        st["body"],
    ))

    arch_headers = ["File / Module", "Responsibility in Pipeline"]
    arch_rows = [
        ["src/data_loader.py", "Loads semicolon-delimited UCI Red/White CSVs, audits missing values/duplicates, computes IQR statistics."],
        ["src/preprocessing.py", "Deduplicates rows, isolates 11 unsupervised features, applies 1st–99th pct Winsorization &amp; Z-score scaling."],
        ["src/clustering.py", "Fits Single/Complete/Average/Ward linkage matrices, Cophenetic r, K=2..8 metrics, profiles &amp; bonus validation."],
        ["src/visualization.py", "Generates all 10 publication-grade 300-DPI figures (EDA, dendrograms, Silhouette, PCA, heatmaps)."],
        ["main.py &amp; .ipynb", "Reproducible CLI entry point and executed interactive Jupyter Notebook exporting CSV tables &amp; figures."],
    ]
    story.append(styled_table(arch_headers, arch_rows, [4.2*cm, CONTENT_W - 4.2*cm], st, left_cols={0, 1}))
    story.append(Paragraph("Table 7: Modular Software Architecture of the Project Implementation.", st["caption"]))

    story.append(code_box(
        "Listing 1 — Unsupervised Preprocessing: Deduplication, Winsorization & Z-Score Scaling (src/preprocessing.py)",
        """df_dedup = df.drop_duplicates().reset_index(drop=True)
X_raw = df_dedup[FEATURE_COLUMNS].copy()              # 11 physicochemical features only (quality excluded)

X_win = X_raw.copy()
for col in FEATURE_COLUMNS:                           # Gentle 1st-99th percentile Winsorization
    lo, hi = X_raw[col].quantile([0.01, 0.99])
    X_win[col] = X_raw[col].clip(lower=lo, upper=hi)

scaler = StandardScaler()                             # Z-score normalization: mean = 0, std = 1
X_scaled_win = scaler.fit_transform(X_win)""",
        st,
    ))

    story.append(code_box(
        "Listing 2 — Agglomerative Linkage Fitting, Cophenetic r & Multi-Metric Evaluation (src/clustering.py)",
        """pairwise_dist = pdist(X_scaled_win, metric="euclidean")
for method in ["single", "complete", "average", "ward"]:
    Z = linkage(X_scaled_win, method=method, metric="euclidean")
    coph_r, _ = cophenet(Z, pairwise_dist)            # Dendrogram distance faithfulness
    for k in range(2, 9):
        labels = fcluster(Z, t=k, criterion="maxclust")
        sil = silhouette_score(X_scaled_win, labels)
        db  = davies_bouldin_score(X_scaled_win, labels)
        ch  = calinski_harabasz_score(X_scaled_win, labels)""",
        st,
    ))

    # =======================================================================
    # 10. RESULTS AND PERFORMANCE EVALUATION
    # =======================================================================
    story.append(section_header(10, "Results and Performance Evaluation", st))
    story.append(Paragraph("10.1 Dendrogram Comparison &amp; Choosing K = 3", st["h2"]))
    story.append(Paragraph(
        "Figure 5 contrasts the truncated dendrograms (last 25 merges) of the three required linkage methods—<b>Single</b>, "
        "<b>Complete</b>, and <b>Average</b>—and Figure 6 examines horizontal cut levels on Complete linkage alongside Ward's "
        "benchmark. Visually inspecting the trees reveals immediate structural differences:",
        st["body"],
    ))
    story.append(bullet_list([
        "<b>Single Linkage (Figure 5, left):</b> Exhibits the classic staircase <i>chaining</i> signature—hundreds of samples "
        "fuse sequentially at low heights (2.6–3.2), leaving a giant merged trunk (1,355 samples) while splitting off two "
        "isolated pairs at heights 3.29 and 3.55.",
        "<b>Complete Linkage (Figure 5, middle &amp; Figure 6a):</b> Forms three clean, well-proportioned primary sub-trees "
        "with a clear vertical gap between <i>h</i> = 10.46 and <i>h</i> = 11.49. Cutting horizontally at <b><i>h</i> = 10.95</b> "
        "cleanly partitions the 1,359 wines into <b>K = 3 balanced clusters</b> of sizes <b>1,092, 177, and 90</b>. Cutting "
        "lower at <i>K</i> = 4 (<i>h</i> = 9.94) merely chips 21 wines off Cluster 2 without improving Calinski–Harabasz.",
        "<b>Average Linkage (Figure 5, right):</b> Achieves the highest <b>Cophenetic Correlation (<i>r</i> = 0.7547)</b>, "
        "meaning its branch heights preserve original 11D Euclidean distances most accurately. Cutting at <i>h</i> = 6.41 "
        "(<i>K</i> = 3) isolates two compact specialty niches (<i>n</i> = 35 and <i>n</i> = 24) from the mainstream core (<i>n</i> = 1,300).",
    ], st))

    story.append(figure_block("fig05_dendrograms_three_linkages.png", "Figure 5: Truncated Dendrograms (Last 25 Merges) of Single, Complete, and Average Linkage with Annotated K = 3 Cut Lines.", st, max_h=7.2 * cm))
    story.append(figure_block("fig06_dendrogram_complete_and_ward.png", "Figure 6: (a) Reading Horizontal Cut Levels (K = 2, 3, 4) on Complete Linkage; (b) Bonus Ward's Minimum-Variance Dendrogram.", st, max_h=7.0 * cm))

    story.append(Paragraph("10.2 Quantitative Comparison Across Linkages &amp; Cluster Counts (K = 2..8)", st["h2"]))
    k3_headers = ["Linkage", "Role", "Cut h", "Coph. r", "Silh.", "Davies-<br/>Bouldin", "Calinski-<br/>Harabasz", "Max %", "Cluster Sizes"]
    k3_rows = [[r["Linkage"], r["Role"], f"{r['Cut Height']:.2f}", f"{r['Cophenetic r']:.4f}", f"{r['Silhouette']:.4f}", f"{r['Davies-Bouldin']:.3f}", f"{r['Calinski-Harabasz']:.2f}", f"{r['Largest Cluster %']:.1f}%", r["Cluster Sizes"]] for _, r in df_eval_k3.iterrows()]
    story.append(KeepTogether([
        styled_table(k3_headers, k3_rows, [1.8*cm, 2.0*cm, 1.2*cm, 1.4*cm, 1.4*cm, 1.6*cm, 1.9*cm, 1.4*cm, 3.1*cm], st, left_cols={0}, highlight_rows={1}),
        Paragraph("Table 8: Primary Multi-Metric Comparison of All Linkage Methods at Chosen K = 3 (Red Wine, n = 1,359).", st["caption"]),
    ]))

    # Compact K=2..5 summary table across linkages
    df_k25 = df_eval_all[df_eval_all["K"].isin([2, 3, 4, 5])].copy()
    k25_headers = ["Linkage", "K", "Silhouette", "Davies-<br/>Bouldin", "Calinski-<br/>Harabasz", "Max<br/>Cluster %", "Cluster Sizes"]
    k25_rows = [[r["Linkage"], r["K"], f"{r['Silhouette']:.4f}", f"{r['Davies-Bouldin']:.3f}", f"{r['Calinski-Harabasz']:.2f}", f"{r['Largest Cluster %']:.1f}%", r["Cluster Sizes"]] for _, r in df_k25.iterrows()]
    story.append(KeepTogether([
        styled_table(k25_headers, k25_rows, [2.1*cm, 0.9*cm, 2.0*cm, 2.2*cm, 2.5*cm, 2.2*cm, 3.9*cm], st, left_cols={0}, highlight_rows={5}),
        Paragraph("Table 9: Cluster-Quality Progression Across K = 2 to K = 5 for All Four Linkage Methods (Complete K = 3 Highlighted).", st["caption"]),
    ]))

    story.append(figure_block("fig07_metrics_across_k.png", "Figure 7: Multi-Metric Evaluation Curves Across K = 2..8 — Silhouette, Calinski–Harabasz, Davies–Bouldin, and Chaining Diagnosis.", st, max_h=9.2 * cm))
    story.append(figure_block("fig08_silhouette_analysis_k3.png", "Figure 8: Per-Sample Silhouette Diagrams at K = 3 Visually Exposing Single-Linkage Chaining vs. Complete &amp; Ward Balance.", st, max_h=6.3 * cm))

    story.append(Paragraph("10.3 Bonus Cross-Variety Unsupervised Validation (Red + White Combined, n = 5,320)", st["h2"]))
    story.append(Paragraph(
        "To test real-world generalization beyond internal geometry metrics, we combined all 1,359 unique Red wines and "
        "3,961 unique White wines (<i>n</i> = 5,320), hid the variety column completely, and ran each linkage method at "
        "<i>K</i> = 2. Table 10 and Figure 9 confirm our primary conclusions decisively: Single and Average linkage both "
        "collapse into a [5319, 1] split (ARI = 0.000), whereas <b>Complete linkage independently separates Red vs. White "
        "wine chemistry at 87.09% purity (ARI = 0.5336)</b>, and <b>Ward's benchmark achieves 97.14% purity (ARI = 0.8830)</b>, "
        "correctly placing 1,319/1,359 Red wines and 3,849/3,961 White wines into distinct clusters purely from lab measurements!",
        st["body"],
    ))
    b_headers = ["Linkage (K=2)", "Coph. r", "Silhouette", "Calinski-H.", "Cluster Sizes", "Variety Purity", "ARI"]
    b_rows = [[r["Linkage"], f"{r['Cophenetic r']:.4f}", f"{r['Silhouette (K=2)']:.4f}", f"{r['Calinski-Harabasz']:.1f}", r["Cluster Sizes"], f"{r['Variety Purity (%)']:.2f}%", f"{r['Adjusted Rand Index (ARI)']:.4f}"] for _, r in df_bonus.iterrows()]
    story.append(KeepTogether([
        styled_table(b_headers, b_rows, [2.3*cm, 1.7*cm, 1.9*cm, 2.1*cm, 3.0*cm, 2.5*cm, 2.3*cm], st, left_cols={0}, highlight_rows={1, 3}),
        Paragraph("Table 10: Bonus Unsupervised Red vs. White Variety Recovery (n = 5,320, Variety Labels Strictly Hidden During Clustering).", st["caption"]),
    ]))

    story.append(figure_block("fig10_bonus_combined_red_white.png", "Figure 9: Bonus Validation on Combined Red + White Dataset (n = 5,320) — Hidden Ground Truth vs. Complete Linkage Recovery &amp; ARI Comparison.", st, max_h=6.6 * cm))

    # =======================================================================
    # 11. DISCUSSION AND FINDINGS
    # =======================================================================
    story.append(section_header(11, "Discussion and Findings", st))
    story.append(Paragraph("11.1 Oenological Interpretation of Complete Linkage Clusters (K = 3)", st["h2"]))
    story.append(Paragraph(
        "Table 11 and Figure 10 translate the three Complete Linkage clusters into actionable wine-chemistry personas. "
        "Notably, the first two Principal Components explain 46.0% of total 11-dimensional variance (PC1 = 28.4% capturing "
        "acidity/density structure; PC2 = 17.6% capturing sulfur dioxide and sugar/alcohol trade-offs), visually confirming "
        "distinct cluster centroids:",
        st["body"],
    ))

    prof_headers = ["ID", "n (%)", "Fix.<br/>Acid", "Vol.<br/>Acid", "Citric", "Res.<br/>Sugar", "Chl.", "Tot.<br/>SO₂", "pH", "Sulp.", "Alc.<br/>%", "Qual.*"]
    prof_rows = []
    for _, r in df_prof_comp.iterrows():
        prof_rows.append([
            f"C{int(r['Cluster'])}",
            f"{int(r['Samples (n)'])} ({r['Share (%)']:.1f}%)",
            f"{r['fixed acidity']:.2f}", f"{r['volatile acidity']:.2f}", f"{r['citric acid']:.2f}",
            f"{r['residual sugar']:.2f}", f"{r['chlorides']:.3f}", f"{r['total sulfur dioxide']:.1f}",
            f"{r['pH']:.2f}", f"{r['sulphates']:.2f}", f"{r['alcohol']:.2f}", f"{r['quality']:.2f}",
        ])
    story.append(KeepTogether([
        styled_table(prof_headers, prof_rows, [0.9*cm, 2.3*cm, 1.3*cm, 1.2*cm, 1.2*cm, 1.3*cm, 1.2*cm, 1.4*cm, 1.1*cm, 1.3*cm, 1.3*cm, 1.3*cm], st, highlight_rows={1}),
        Paragraph("Table 11: Mean Physicochemical Profiles of Complete Linkage Clusters (K = 3) in Original Units (*Quality Evaluated Strictly Post-Hoc).", st["caption"]),
    ]))

    story.append(bullet_list([
        "<b>Cluster 1 — Core Balanced Dry Reds (n = 1,092; 80.4%):</b> Represents typical dry Portuguese red table wines "
        "with moderate fixed acidity (7.92 g/L), low residual sugar (2.21 g/L), low chlorides (0.082 g/L), moderate sulfur "
        "dioxide (44.9 mg/L), and solid alcohol (10.46%). Post-hoc sensory quality averages <b>5.61</b>.",
        "<b>Cluster 2 — High-Acidity, Full-Bodied &amp; Sulphate-Rich Reds (n = 177; 13.0%):</b> Characterized by sharply "
        "elevated fixed acidity (10.87 g/L, +1.46σ), citric acid (0.52 g/L, +1.24σ), sulphates (0.86 g/L, +1.15σ), and "
        "density (0.999, +1.05σ), paired with low pH (3.12, −1.23σ) and the <i>lowest volatile acidity</i> (0.48 g/L). "
        "Crucially, despite never seeing sensory labels, this group achieves the <b>highest post-hoc quality mean (5.73)</b>.",
        "<b>Cluster 3 — Sweet &amp; High-SO₂ Preserved Reds (n = 90; 6.6%):</b> Immediately distinguished by nearly "
        "<b>3× higher residual sugar</b> (6.15 g/L, +2.80σ), elevated total SO₂ (65.7 mg/L, +0.49σ) and free SO₂ "
        "(20.4 mg/L, +0.38σ), and higher volatile acidity (0.59 g/L). Post-hoc sensory quality is lowest (<b>5.56</b>), "
        "consistent with heavy preservative use in sweeter, higher-VA batches.",
    ], st))

    story.append(figure_block("fig09_pca_and_cluster_profiles.png", "Figure 10: (a) PCA 2D Projection of Complete Linkage (K = 3) Red Wine Clusters; (b) Standardized Chemical Signature Heatmap.", st, max_h=6.8 * cm))

    story.append(Paragraph("11.2 Critical Methodological Insights", st["h2"]))
    story.append(bullet_list([
        "<b>The 'High Silhouette Trap' in Hierarchical Clustering:</b> Single linkage (Sil = 0.3534) and unscaled raw "
        "Complete linkage (Sil = 0.5944, CH = 859.8) scored higher on single metrics than our selected pipeline (Sil = 0.2236), "
        "yet both were scientifically flawed—one chained 99.7% of wines together, and the other ignored 9 of 11 features! "
        "Inspecting per-sample Silhouette plots (Figure 8), cluster balance, and variance shares prevented a naive metric mistake.",
        "<b>Average Linkage as an Anomaly / Specialty Detector:</b> With the top Cophenetic <i>r</i> (0.7547), Average "
        "linkage cleanly pinpointed two tiny extreme niches: a 24-sample high-salinity/high-sulphate group (chlorides = "
        "0.392 g/L, nearly 5× normal; quality = 5.29) and a 35-sample very sweet/high-SO₂ group (sugar = 8.27 g/L, "
        "total SO₂ = 113.5 mg/L; quality = 5.37).",
        "<b>Ward's Benchmark Confirms Quality-Aligned Chemistry:</b> Ward's minimum-variance partition at <i>K</i> = 3 "
        "yielded near-equal clusters (488, 454, 417) where Cluster 1 (high alcohol 10.90%, low volatile acidity 0.41) "
        "averaged <b>5.97 quality</b> versus <b>5.43</b> for Cluster 2 (high volatile acidity 0.64, low citric acid 0.11)—a "
        "0.54-point sensory separation discovered purely from unsupervised chemistry.",
    ], st))

    # =======================================================================
    # 12. LIMITATIONS
    # =======================================================================
    story.append(section_header(12, "Limitations", st))
    story.append(bullet_list([
        "<b>Computational Scalability:</b> Standard agglomerative clustering computes and updates an <i>n × n</i> pairwise "
        "distance matrix, requiring <i>O(n<sup>2</sup>)</i> memory and <i>O(n<sup>2</sup> log n)</i> to <i>O(n<sup>3</sup>)</i> "
        "time. While fast for 1,359–5,320 wines (<15 seconds), datasets with hundreds of thousands of records require "
        "scalable alternatives such as Mini-Batch K-Means, BIRCH, or HDBSCAN.",
        "<b>Irreversible Greedy Merges:</b> As emphasized in Lectures 10–11, once two samples or sub-clusters are joined at "
        "a lower level of the dendrogram, the algorithm can never undo or reassign them later, meaning early noise merges "
        "propagate upward.",
        "<b>Continuous Chemical Overlap:</b> Unlike synthetic geometric blobs, real wine chemistry varies along smooth "
        "biological continua rather than sharply separated islands. Consequently, balanced multi-feature partitions naturally "
        "yield moderate Silhouette scores (~0.14–0.25) rather than near-1.0 textbook scores.",
        "<b>Choice of Scaling &amp; Distance Metric:</b> Results depend on Euclidean distance, Z-score scaling, and 1st–99th "
        "percentile Winsorization thresholds; alternative distance metrics (e.g., Manhattan or Mahalanobis) or log transforms "
        "can subtly shift cluster boundaries.",
        "<b>Geographic &amp; Varietal Scope:</b> The UCI dataset covers Portuguese <i>Vinho Verde</i> wines only; discovered "
        "chemical thresholds should be recalibrated before applying them to wines from other regions or grape cultivars.",
    ], st))

    # =======================================================================
    # 13. CONCLUSION
    # =======================================================================
    story.append(section_header(13, "Conclusion", st))
    story.append(Paragraph(
        "This project successfully implemented, evaluated, and interpreted Agglomerative Hierarchical Clustering for "
        "unsupervised wine sample grouping using the official UCI Wine Quality dataset. Through systematic auditing, "
        "deduplication (1,599 → 1,359 unique red wines), gentle 1st–99th percentile Winsorization, and Z-score normalization, "
        "we eliminated both single-feature scale dominance (99.5% SO₂ bias) and top-level outlier collapse while preserving "
        "every unique sample.",
        st["body"],
    ))
    story.append(Paragraph(
        "Comparing the three required linkage methods demonstrated clear, textbook-consistent behavior backed by real "
        "empirical data: <b>Single linkage</b> suffered severe chaining ([1355, 2, 2], CH = 8.72) and is unsuitable for "
        "wine segmentation; <b>Average linkage</b> achieved the highest dendrogram distance faithfulness (Cophenetic "
        "<i>r</i> = 0.7547) and excelled at flagging rare chemical niches; and <b>Complete linkage at K = 3</b> provided the "
        "most practical, well-separated, and oenologically interpretable taxonomy among the three required methods (Core "
        "Balanced Dry Reds, High-Acidity Full-Bodied Reds, and Sweet/High-SO₂ Reds), while also rediscovering Red vs. White "
        "wine varieties at <b>87.1% unsupervised purity</b> (ARI = 0.534) in our 5,320-sample bonus study. Including Ward's "
        "linkage as a benchmark (97.1% Red/White purity, ARI = 0.883) further illuminated the fundamental trade-off between "
        "preserving raw pairwise geometry and producing equal-sized variance-minimizing clusters.",
        st["body"],
    ))

    # =======================================================================
    # 14. REFERENCES & ACADEMIC INTEGRITY ACKNOWLEDGMENT
    # =======================================================================
    story.append(section_header(14, "References", st))
    refs = [
        "[1] Cortez, P., Cerdeira, A., Almeida, F., Matos, T., &amp; Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. <i>Decision Support Systems</i>, 47(4), 547–553. https://doi.org/10.1016/j.dss.2009.05.016",
        "[2] Cortez, P., Cerdeira, A., Almeida, F., Matos, T., &amp; Reis, J. (2009). <i>Wine Quality [Dataset]</i>. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/186/wine+quality",
        "[3] Han, J., Pei, J., &amp; Tong, H. (2022). <i>Data Mining: Concepts and Techniques</i> (4th ed.). Morgan Kaufmann.",
        "[4] Tan, P.-N., Steinbach, M., Karpatne, A., &amp; Kumar, V. (2019). <i>Introduction to Data Mining</i> (2nd ed.). Pearson.",
        "[5] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. <i>Journal of Computational and Applied Mathematics</i>, 20, 53–65.",
        "[6] Sokal, R. R., &amp; Rohlf, F. J. (1962). The comparison of dendrograms by objective methods. <i>Taxon</i>, 11(2), 33–40. (Origin of the Cophenetic Correlation Coefficient).",
        "[7] Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. <i>Nature Methods</i>, 17, 261–272. https://scipy.org/",
        "[8] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830. https://scikit-learn.org/",
        "[9] Shakeel, H. (2026). <i>DS-206 Data Mining Course Lectures: Lecture 2 (Data Preprocessing), Lecture 9 (Unsupervised Clustering), and Lectures 10–11 (Hierarchical and Divisive Clustering)</i>. Department of AI &amp; Data Science, UET Peshawar.",
    ]
    for r in refs:
        story.append(Paragraph(r, st["ref"]))

    story.append(Spacer(1, 0.18 * cm))
    ack_box = callout_box(
        "Academic Integrity &amp; Tool Acknowledgment (Per Project Instruction Section 7)",
        "This project was completed individually by <b>Muhammad Arsalan (24PWAI0015)</b> using open-source Python scientific "
        "libraries (Pandas, NumPy, SciPy, Scikit-Learn, Matplotlib, Seaborn, and ReportLab) and the official UCI Wine Quality "
        "dataset cited above. AI-assisted coding and documentation tools were utilized for code structuring, visualization "
        "polishing, and report formatting; all experiments, preprocessing choices, numerical outputs, and analytical "
        "interpretations were independently executed, verified, and reviewed for individual viva defense.",
        st, bg=LIGHT_BG, bar=NAVY,
    )
    ack_box.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(ack_box)

    # Build PDF
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        topMargin=1.85 * cm,
        bottomMargin=1.75 * cm,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        title="DS-206 Data Mining Project Report (I22) - Muhammad Arsalan (24PWAI0015)",
        author="Muhammad Arsalan (24PWAI0015)",
    )
    doc.build(story, canvasmaker=AcademicCanvas)
    print(f"Generated PDF report: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
