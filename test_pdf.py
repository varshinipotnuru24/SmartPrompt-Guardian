from services.task1_analyzer import analyze_task1
from utils.pdf_report import generate_pdf_report
from utils.error_handler import get_safe_error_message

task = """
Automate e-commerce customer support, including customer
queries, order tracking, product recommendations and refund
requests. Require human approval for high-value refunds.
"""

try:
    print("Generating AI analysis...")

    result = analyze_task1(task)

    print("Generating PDF report...")

    pdf_bytes = generate_pdf_report(
        "Task 1 - E-commerce Automation Analysis",
        result
    )

    with open("Task1_Analysis_Report.pdf", "wb") as file:
        file.write(pdf_bytes)

    print("\nPDF REPORT GENERATED SUCCESSFULLY!")
    print("File: Task1_Analysis_Report.pdf")
    print("File size:", len(pdf_bytes), "bytes")

except Exception as error:
    print("PDF GENERATION FAILED:", get_safe_error_message(error, "PDF Generation"))