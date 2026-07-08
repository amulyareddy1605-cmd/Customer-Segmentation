"""Generate a PDF report and PowerPoint presentation from the segmentation outputs."""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from pptx import Presentation
from pptx.util import Inches, Pt


def generate_pdf_report(report_md: str, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    for line in report_md.splitlines():
        if line.startswith("#"):
            story.append(Paragraph(line, styles["Title"]))
        elif line.startswith("##"):
            story.append(Paragraph(line, styles["Heading2"]))
        else:
            story.append(Paragraph(line, styles["BodyText"]))
        story.append(Spacer(1, 6))
    doc.build(story)


def generate_presentation(summary_path: str, output_path: str) -> None:
    prs = Presentation()
    slides = [
        ("Customer Segmentation Project", "An end-to-end clustering project for business insights."),
        ("Objectives", "Understand customer behavior and support targeted marketing."),
        ("Dataset", "Synthetic customer data with demographics and purchase behavior."),
        ("EDA", "Distribution, correlation, and demographic analysis were performed."),
        ("Clustering Methods", "K-Means, Hierarchical, and DBSCAN were compared."),
        ("Results", "Clusters reveal premium, budget, and loyalty-driven customer groups."),
        ("Visualizations", "Scatter plots and PCA-style views highlight segment differences."),
        ("Business Insights", "Personalized offers and retention programs can be tailored by segment."),
        ("Conclusion", "Clustering provides actionable intelligence for marketing teams."),
        ("Future Work", "Extend to real transaction data and predictive churn modeling."),
    ]
    for title, subtitle in slides:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = subtitle

    prs.save(output_path)
