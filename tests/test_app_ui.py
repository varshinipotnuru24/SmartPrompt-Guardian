import base64
import re
import zlib
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import BaseModel, Field, ValidationError
from streamlit.testing.v1 import AppTest

import app as app_module
from core.schemas import (
    CriticalityAssessment,
    CriticalityDimensionAssessment,
    CriticalityDimensions,
    MedicalSafetyPolicy,
    Task1Report,
    Task2Report,
    Task3Report,
    TechnologyComparisonPoint,
)
from services.hitl_assessment import calculate_hitl_assessment
from services.phase3_assessment import (
    calculate_readiness_assessment,
    calculate_risk_assessment,
)
from utils.error_handler import get_safe_error_message
from utils.report_renderer import (
    _render_comparison_table,
    _render_pdf_download,
    escape_markdown,
    generate_pdf_bytes_safe,
    render_hitl_assessment,
    render_medical_safety_policy,
    render_risk_and_readiness_assessments,
    validate_task_description,
)

APP_PATH: str = str(Path(__file__).resolve().parent.parent / "app.py")


def _sample_criticality_assessment(
    level: str = "MEDIUM",
    confidence: float = 86.0,
) -> CriticalityAssessment:
    return CriticalityAssessment(
        detected_criticality=level,
        estimated_confidence=confidence,
        confidence_disclaimer="Estimated confidence score (not statistically calibrated confidence).",
        classification_explanation=(
            f"The scenario is classified as {level} based on its operational scope, "
            "reversibility, financial exposure, and supervision needs."
        ),
        dimensions=CriticalityDimensions(
            potential_harm=CriticalityDimensionAssessment(
                level=level,
                explanation="Evaluates potential physical, clinical, or operational harm.",
            ),
            financial_impact=CriticalityDimensionAssessment(
                level=level,
                explanation="Evaluates exposure to monetary loss, refunds, or fraud.",
            ),
            privacy_impact=CriticalityDimensionAssessment(
                level=level,
                explanation="Evaluates sensitivity of personal or protected data processed.",
            ),
            reversibility=CriticalityDimensionAssessment(
                level=level,
                explanation="Evaluates whether automated actions can be reversed safely.",
            ),
            legal_regulatory_implications=CriticalityDimensionAssessment(
                level=level,
                explanation="Evaluates compliance duties under consumer or medical regulations.",
            ),
            human_supervision_requirements=CriticalityDimensionAssessment(
                level=level,
                explanation="Evaluates required level of human review or professional control.",
            ),
        ),
    )


def _sample_task1_report() -> Task1Report:
    return Task1Report(
        criticality_assessment=_sample_criticality_assessment("MEDIUM", 88.0),
        task_summary="Automate customer support, order tracking, recommendations, and standard refunds.",
        automation_feasibility="Medium-criticality e-commerce tasks can be automated with clear guardrails and human escalation.",
        automation_decision="SUITABLE_WITH_SUPERVISION",
        advantages=[
            "24/7 instant customer query resolution across common order questions.",
            "Consistent order status lookup integrated with fulfillment systems.",
            "Personalized product recommendations based on browsing context.",
            "Faster turnaround on low-value standard refund eligibility checks.",
            "Reduced workload on human support agents during peak traffic.",
        ],
        disadvantages=[
            "Lack of human empathy during emotionally charged or complex customer disputes.",
            "Difficulty interpreting ambiguous or multi-part customer complaints accurately.",
            "Heavy dependence on clean, up-to-date product catalog and policy data.",
            "Limited flexibility when handling unusual edge-case return requests.",
            "Ongoing engineering effort required for prompt tuning, monitoring, and upkeep.",
        ],
        risks=[
            "Incorrect refund approvals causing financial leakage ($500 to $1,000 losses).",
            "Hallucinated product compatibility or policy details.",
            "Exposure of customer PII if logs or prompts are mishandled.",
            "Prompt injection via customer chat inputs.",
            "Customer frustration when edge-case complaints are mishandled.",
        ],
        mitigation_strategies=[
            "Enforce deterministic refund caps requiring human sign-off.",
            "Ground responses in verified policy and catalog databases.",
            "Redact sensitive PII before passing context to models.",
            "Sanitize user inputs and isolate tool permissions.",
            "Provide one-click escalation to a human support specialist.",
        ],
        human_oversight="Human supervisors must approve high-value refunds, policy exceptions, and escalated complaints.",
        implementation_recommendations=[
            "Start in shadow mode on historical support tickets.",
            "Integrate read-only order tracking APIs before write actions.",
            "Set strict monetary thresholds for automated refunds.",
            "Log all AI recommendations for periodic quality audits.",
            "Monitor customer satisfaction and escalation rates weekly.",
        ],
        final_conclusion="Suitable for supervised automation with monetary thresholds and human escalation.",
    )


def _sample_task2_report() -> Task2Report:
    return Task2Report(
        criticality_assessment=_sample_criticality_assessment("HIGH", 94.0),
        task_summary="AI-assisted analysis of symptoms, medical history, and test results to support clinicians.",
        automation_feasibility="High-criticality clinical workflows must not be fully automated; AI is limited to advisory support.",
        advantages=[
            "Rapid synthesis of lengthy patient histories before appointments.",
            "Structured highlighting of abnormal diagnostic test values.",
            "Checklist support for potential follow-up examinations.",
            "Reduced administrative summarization burden for clinicians.",
            "Consistent cross-referencing against clinical reference guidelines.",
        ],
        disadvantages=[
            "Cannot physically examine patients or perceive subtle clinical cues.",
            "May misinterpret rare presentations or incomplete records.",
            "Risk of automation bias if clinicians over-rely on suggestions.",
            "Lack of native accountability for clinical outcomes.",
            "Sensitivity to training data distribution shifts across demographics.",
        ],
        risks=[
            "Missed or delayed recognition of life-threatening conditions.",
            "Patient health data privacy breaches under healthcare regulations.",
            "Demographic bias affecting diagnostic suggestion quality.",
            "Overconfidence in probabilistic model outputs during busy shifts.",
            "Unclear liability if advisory outputs are treated as directives.",
        ],
        mitigation_strategies=[
            "Keep qualified clinicians as mandatory final decision-makers.",
            "De-identify data and enforce encrypted healthcare storage.",
            "Validate models across diverse patient populations prior to deployment.",
            "Display uncertainty indicators and source evidence alongside notes.",
            "Mandate clinical sign-off and audit trails for every workflow step.",
        ],
        ai_assisted_activities=[
            "Summarizing intake symptom timelines for physician review.",
            "Flagging out-of-range lab results in patient charts.",
            "Drafting structured clinical documentation for clinician editing.",
            "Retrieving relevant peer-reviewed clinical guidelines.",
            "Suggesting candidate follow-up questions for the doctor to evaluate.",
        ],
        human_controlled_decisions=[
            "Confirming any medical diagnosis.",
            "Prescribing medications and determining dosages.",
            "Approving final treatment and care plans.",
            "Ordering invasive procedures or emergency interventions.",
            "Communicating final clinical judgments to patients.",
        ],
        human_oversight="Continuous supervision by licensed healthcare professionals is mandatory at every stage.",
        final_conclusion="High-criticality medical tasks must not be fully automated; AI may only serve as an advisory aid.",
        medical_safety_policy=MedicalSafetyPolicy(
            criticality_level="HIGH",
            restriction_applied=True,
            administrative_automation="Automate administration only with access controls and validation.",
            clinical_decision_support="Clinical decision support is advisory and clinician reviewed.",
            mandatory_human_approval=True,
            restriction_reason="HIGH medical criticality requires professional control.",
            final_recommendation="Do not automate consequential clinical decisions.",
        ),
    )


def _sample_task3_report(criticality: str = "MEDIUM") -> Task3Report:
    return Task3Report(
        criticality_assessment=_sample_criticality_assessment(criticality, 84.0),
        criticality_level=criticality,
        comparison_points=[
            TechnologyComparisonPoint(
                comparison_area="Technology Maturity",
                classical_ai="Mature, production-proven across NLP, vision, and tabular workflows.",
                quantum_computing="Experimental NISQ era with limited fault-tolerant systems.",
                practical_verdict="Classical AI is production-ready today; quantum remains experimental.",
            ),
            TechnologyComparisonPoint(
                comparison_area="Computational Capabilities",
                classical_ai="Strong on pattern recognition, language, and statistical inference.",
                quantum_computing="Problem-specific potential for niche optimization and simulation.",
                practical_verdict="Not universally faster; quantum advantage is strictly problem-specific.",
            ),
            TechnologyComparisonPoint(
                comparison_area="Cost & Accessibility",
                classical_ai="Widely accessible via cloud APIs and commodity GPUs.",
                quantum_computing="Expensive, scarce cloud QPU access with queue constraints.",
                practical_verdict="Classical AI is vastly more cost-effective and accessible.",
            ),
            TechnologyComparisonPoint(
                comparison_area="Reliability & Scalability",
                classical_ai="Deterministic pipelines and reproducible scaling with standard DevOps.",
                quantum_computing="Affected by qubit noise, decoherence, and error correction overhead.",
                practical_verdict="Classical AI offers reliable enterprise scalability today.",
            ),
            TechnologyComparisonPoint(
                comparison_area="Safety & Practical Suitability",
                classical_ai="Supports mature guardrails, logging, and human-in-the-loop reviews.",
                quantum_computing="Lacks standardized operational tooling for routine business tasks.",
                practical_verdict="Use classical AI with human oversight; reserve quantum for R&D.",
            ),
        ],
        ai_suitability="Highly suitable for supervised workflows with human checkpoints.",
        quantum_suitability="Currently unsuitable for operational automation; experimental research only.",
        limitations=[
            "Classical AI can hallucinate or reflect dataset bias without grounding.",
            "Classical AI requires governance to prevent unauthorized autonomous actions.",
            "Quantum hardware suffers from high noise rates and short decoherence times.",
            "Fault-tolerant quantum error correction demands far more physical qubits.",
            "Quantum computing offers no general speedup for typical enterprise automation.",
        ],
        safety_considerations=[
            "Maintain human approval gates for medium and high criticality decisions.",
            "Validate outputs against authoritative business or clinical rules.",
            "Protect sensitive input data in transit and at rest.",
            "Never substitute experimental hardware outputs for safety-critical judgment.",
            "Preserve full audit logs and fallback manual procedures.",
        ],
        final_recommendation="Classical AI with human supervision is far more practical today; neither technology replaces human judgment in high-criticality decisions.",
    )


def test_validate_task_description() -> None:
    with pytest.raises(ValueError):
        validate_task_description("")

    with pytest.raises(ValueError):
        validate_task_description("   \n\t  ")

    with pytest.raises(ValueError):
        validate_task_description("\x00\x01\x02")

    with pytest.raises(ValueError):
        validate_task_description("short")

    with pytest.raises(ValueError):
        validate_task_description("a" * 5001)

    cleaned = validate_task_description("  Automate order tracking and\x00 refunds.  ")
    assert cleaned == "Automate order tracking and refunds."


def test_escape_markdown_escapes_dollar_signs() -> None:
    assert (
        escape_markdown("Refunds over $500 up to $1,000")
        == r"Refunds over \$500 up to \$1,000"
    )


def test_error_handler_masks_sensitive_details() -> None:
    msg_503 = get_safe_error_message(
        RuntimeError("503 Service Unavailable AIzaSyFakeKey123"), "Task 1"
    )
    assert msg_503 == "Gemini is temporarily unavailable. Please wait and try again."
    assert "AIzaSy" not in msg_503

    msg_quota = get_safe_error_message(
        RuntimeError("429 RESOURCE_EXHAUSTED quota"), "Task 2"
    )
    assert "quota" in msg_quota.lower()

    msg_net = get_safe_error_message(TimeoutError("timed out"), "Task 3")
    assert "network" in msg_net.lower() or "timeout" in msg_net.lower()

    class _StrictModel(BaseModel):
        count: int = Field(gt=0)

    try:
        _StrictModel(count=-1)
    except ValidationError as exc:
        msg_val = get_safe_error_message(exc, "Task 1")
        assert "unexpected response format" in msg_val.lower()

    msg_pdf = get_safe_error_message(OSError("disk error"), "PDF Generation: Task 1")
    assert msg_pdf == "Unable to generate the PDF report. Please try again."


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Decode ReportLab ASCII85/FlateDecode PDF content streams to inspect rendered text."""
    chunks = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw_stream = match.group(1).strip()
        try:
            decoded = (
                base64.a85decode(raw_stream, adobe=True)
                if raw_stream.endswith(b"~>")
                else raw_stream
            )
            chunks.append(zlib.decompress(decoded).decode("latin-1", errors="ignore"))
        except Exception:  # noqa: BLE001 - retain undecodable PDF stream content.
            chunks.append(raw_stream.decode("latin-1", errors="ignore"))
    return "\n".join(chunks)


def _extract_pdf_page_texts(pdf_bytes: bytes) -> list[str]:
    """Decode individual ReportLab content streams for per-page layout checks."""
    pages = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw_stream = match.group(1).strip()
        try:
            decoded = (
                base64.a85decode(raw_stream, adobe=True)
                if raw_stream.endswith(b"~>")
                else raw_stream
            )
            pages.append(zlib.decompress(decoded).decode("latin-1", errors="ignore"))
        except Exception:  # noqa: BLE001 - retain undecodable PDF stream content.
            pages.append(raw_stream.decode("latin-1", errors="ignore"))
    return pages


def test_task1_disadvantages_schema_validation() -> None:
    valid_report = _sample_task1_report()
    assert len(valid_report.disadvantages) == 5

    base_data = valid_report.model_dump()

    with pytest.raises(ValidationError):
        Task1Report(**{**base_data, "disadvantages": base_data["disadvantages"][:4]})

    with pytest.raises(ValidationError):
        Task1Report(
            **{
                **base_data,
                "disadvantages": base_data["disadvantages"] + ["Extra sixth item."],
            }
        )


def test_all_task_pdfs_include_hitl_information() -> None:
    cases = (
        (
            "Task 1 - E-commerce Automation Analysis",
            _sample_task1_report(),
            "e-commerce",
            "Automate routine catalog and customer support tasks.",
        ),
        (
            "Task 2 - Medical Automation Analysis",
            _sample_task2_report(),
            "medical",
            "Support clinician review of patient records.",
        ),
        (
            "Task 3 - AI vs Quantum Computing Analysis",
            _sample_task3_report("MEDIUM"),
            "classical-ai-quantum",
            "Optimize supervised delivery routes and handle traffic disruptions.",
        ),
    )

    for title, report, domain, description in cases:
        risk = calculate_risk_assessment(
            description,
            report.criticality_assessment,
            report.risks if hasattr(report, "risks") else report.limitations,
        )
        readiness = calculate_readiness_assessment(
            report.criticality_assessment,
            risk,
        )
        hitl = calculate_hitl_assessment(
            report.criticality_assessment,
            risk,
            readiness,
            domain,
            description,
        )
        report = report.model_copy(
            update={
                "risk_assessment": risk,
                "readiness_assessment": readiness,
                "hitl_assessment": hitl,
            }
        )
        pdf_bytes, error = generate_pdf_bytes_safe(title, report)
        assert error is None
        assert pdf_bytes is not None
        pdf_text = _extract_pdf_text(pdf_bytes)
        for expected in (
            "Human-in-the-Loop",
            "Automation Mode",
            "Approval Status",
            "Required Human Reviewer Role",
            "Human Intervention Checkpoints",
            "AI-Permitted Activities",
            "Human-Controlled Activities",
        ):
            assert expected in pdf_text


def test_task3_widget_uses_one_session_state_value_path() -> None:
    app_source = Path(app_module.__file__).read_text(encoding="utf-8")
    text_area_start = app_source.index("scenario_description = st.text_area(")
    text_area_block = app_source[text_area_start : text_area_start + 700]
    assert "value=" not in text_area_block
    assert 'key="task3_scenario_input"' in text_area_block


def test_task1_pdf_includes_disadvantages() -> None:
    report = _sample_task1_report()
    pdf_bytes, err = generate_pdf_bytes_safe(
        "Task 1 - E-commerce Automation Analysis",
        report,
    )
    assert err is None
    assert pdf_bytes is not None

    pdf_stream_text = _extract_pdf_text(pdf_bytes)
    assert "Disadvantages" in pdf_stream_text
    for item in report.disadvantages:
        # Check the first few words of each disadvantage (ReportLab may wrap lines)
        prefix = item.split()[0] + " " + item.split()[1] + " " + item.split()[2]
        assert prefix in pdf_stream_text
    assert pdf_stream_text.index("Advantages") < pdf_stream_text.index("Disadvantages")
    assert pdf_stream_text.index("Disadvantages") < pdf_stream_text.index("Risks")


def test_all_task_pdfs_include_criticality_assessment() -> None:
    for title, report in [
        ("Task 1 - E-commerce Automation Analysis", _sample_task1_report()),
        ("Task 2 - Medical Automation Analysis", _sample_task2_report()),
        ("Task 3 - AI vs Quantum Computing Analysis", _sample_task3_report("HIGH")),
    ]:
        pdf_bytes, err = generate_pdf_bytes_safe(title, report)
        assert err is None
        assert pdf_bytes is not None
        pdf_text = _extract_pdf_text(pdf_bytes)
        assert "Criticality Assessment" in pdf_text
        assert "Estimated Confidence" in pdf_text
        assert "Classification Explanation" in pdf_text
        assert "Potential Harm" in pdf_text
        assert "Human Supervision" in pdf_text


def test_pdf_generation_for_all_tasks() -> None:
    for title, report in [
        ("Task 1 - E-commerce Automation Analysis", _sample_task1_report()),
        ("Task 2 - Medical Automation Analysis", _sample_task2_report()),
        ("Task 3 - AI vs Quantum Computing Analysis", _sample_task3_report("HIGH")),
    ]:
        pdf_bytes, err = generate_pdf_bytes_safe(title, report)
        assert err is None
        assert pdf_bytes is not None
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 1000


def test_individual_risk_sections_are_not_orphaned_in_all_task_pdfs() -> None:
    for title, report, description, risks in (
        (
            "Task 1 - E-commerce Automation Analysis",
            _sample_task1_report(),
            "Automate customer refunds with route-independent approval safeguards.",
            _sample_task1_report().risks,
        ),
        (
            "Task 2 - Medical Automation Analysis",
            _sample_task2_report(),
            "Support clinician review of patient records and medical decisions.",
            _sample_task2_report().risks,
        ),
        (
            "Task 3 - AI vs Quantum Computing Analysis",
            _sample_task3_report("HIGH"),
            "Optimize delivery routes using customer addresses, traffic, and warehouse data.",
            _sample_task3_report("HIGH").safety_considerations,
        ),
    ):
        risk = calculate_risk_assessment(
            description,
            report.criticality_assessment,
            risks,
        )
        readiness = calculate_readiness_assessment(
            report.criticality_assessment,
            risk,
        )
        report = report.model_copy(
            update={
                "risk_assessment": risk,
                "readiness_assessment": readiness,
            }
        )

        pdf_bytes, error = generate_pdf_bytes_safe(title, report)
        assert error is None
        assert pdf_bytes is not None

        page_texts = _extract_pdf_page_texts(pdf_bytes)
        for category in risk.categories:
            heading_fragment = f"{category.category}"
            matching_pages = [
                page_text
                for page_text in page_texts
                if heading_fragment in page_text
                and "Explanation:" in page_text
                and "Recommended Mitigation:" in page_text
            ]
            assert matching_pages, (
                f"{category.category} heading is missing or separated in {title}"
            )


def test_task2_and_task3_pdfs_render_risk_tables_and_readiness_details() -> None:
    for task_name, report, description, risks in (
        (
            "Task 1",
            _sample_task1_report(),
            "Automate customer refunds with financial approval safeguards.",
            _sample_task1_report().risks,
        ),
        (
            "Task 2",
            _sample_task2_report(),
            "Support clinician review of patient records and medical decisions.",
            _sample_task2_report().risks,
        ),
        (
            "Task 3",
            _sample_task3_report("HIGH"),
            "Compare AI and quantum approaches for emergency medical triage.",
            _sample_task3_report("HIGH").safety_considerations,
        ),
    ):
        criticality = report.criticality_assessment
        risk = calculate_risk_assessment(description, criticality, risks)
        readiness = calculate_readiness_assessment(criticality, risk)
        update = {
            "risk_assessment": risk,
            "readiness_assessment": readiness,
        }
        if task_name == "Task 2":
            update["medical_safety_policy"] = MedicalSafetyPolicy(
                criticality_level="HIGH",
                restriction_applied=True,
                administrative_automation="Automate administration only with access controls and validation.",
                clinical_decision_support="Clinical decision support is advisory and clinician reviewed.",
                mandatory_human_approval=True,
                restriction_reason="HIGH medical criticality requires professional control.",
                final_recommendation="Do not automate consequential clinical decisions.",
            )
        report = report.model_copy(update=update)
        pdf_bytes, error = generate_pdf_bytes_safe(task_name, report)
        assert error is None
        assert pdf_bytes is not None
        pdf_text = _extract_pdf_text(pdf_bytes)
        for expected in (
            "Risk Category Summary",
            "Security Risk",
            "Privacy Risk",
            "Operational Risk",
            "Financial Risk",
            "Ethical Risk",
            "Safety Risk",
            "Recommended Mitigation",
            "Weighted Contributions",
            "Weights",
            "Technical Feasibility",
            "Risk Management",
            "Human Supervision",
            "Privacy And Security",
            "Page 1",
        ):
            assert expected.lower() in pdf_text.lower()
        if task_name == "Task 2":
            assert "Do not automate consequential clinical decisions" in pdf_text
            assert (
                "Autonomous Clinical Decisions" not in pdf_text
                or "PROHIBITED" in pdf_text
            )
        elif task_name == "Task 3":
            assert "Technology Maturity" in pdf_text
            assert "Final Recommendation" in pdf_text


def test_pdf_generation_failure_is_handled() -> None:
    with patch(
        "utils.report_renderer.generate_pdf_report", side_effect=RuntimeError("boom")
    ):
        pdf_bytes, err = generate_pdf_bytes_safe("Task 1", _sample_task1_report())
        assert pdf_bytes is None
        assert err == "Unable to generate the PDF report. Please try again."


def test_pdf_generation_rejects_empty_output() -> None:
    with patch("utils.report_renderer.generate_pdf_report", return_value=b""):
        pdf_bytes, error_message = generate_pdf_bytes_safe(
            "Task 1",
            _sample_task1_report(),
        )

    assert pdf_bytes is None
    assert error_message == "Unable to generate the PDF report. Please try again."


def test_pdf_validation_error_uses_pdf_message_not_input_message() -> None:
    with patch(
        "utils.report_renderer.generate_pdf_report",
        side_effect=ValueError("invalid internal PDF layout"),
    ):
        pdf_bytes, error_message = generate_pdf_bytes_safe(
            "Task 1",
            _sample_task1_report(),
        )

    assert pdf_bytes is None
    assert error_message == "Unable to generate the PDF report. Please try again."


def test_pdf_download_caches_generated_bytes_and_reuses_cached_bytes() -> None:
    report = _sample_task1_report()
    session_state: dict[str, bytes] = {}
    with (
        patch("utils.report_renderer.st") as streamlit,
        patch(
            "utils.report_renderer.generate_pdf_bytes_safe",
            return_value=(b"%PDF generated", None),
        ) as generate_pdf,
    ):
        streamlit.session_state = session_state
        _render_pdf_download(
            "Task 1",
            report,
            "Download Task 1",
            "task1.pdf",
            "task1_pdf_bytes",
        )
        assert session_state["task1_pdf_bytes"] == b"%PDF generated"
        streamlit.download_button.assert_called_once()

        streamlit.download_button.reset_mock()
        _render_pdf_download(
            "Task 1",
            report,
            "Download Task 1",
            "task1.pdf",
            "task1_pdf_bytes",
        )

    generate_pdf.assert_called_once()
    assert streamlit.download_button.call_args.kwargs["data"] == b"%PDF generated"


def test_pdf_download_reports_generation_errors_without_download() -> None:
    with (
        patch("utils.report_renderer.st") as streamlit,
        patch(
            "utils.report_renderer.generate_pdf_bytes_safe",
            return_value=(None, "Unable to generate the PDF report."),
        ),
    ):
        streamlit.session_state = {}
        _render_pdf_download(
            "Task 1",
            _sample_task1_report(),
            "Download Task 1",
            "task1.pdf",
            "task1_pdf_bytes",
        )

    streamlit.error.assert_called_once_with("Unable to generate the PDF report.")
    streamlit.download_button.assert_not_called()


def test_pdf_report_escapes_markup_like_untrusted_text() -> None:
    report = _sample_task1_report().model_copy(
        update={
            "task_summary": (
                '<img src="C:/__smartprompt_missing__/no-file.png"/> '
                "Untrusted report text."
            )
        }
    )

    pdf_bytes, error_message = generate_pdf_bytes_safe("Task 1", report)

    assert error_message is None
    assert pdf_bytes is not None
    assert pdf_bytes.startswith(b"%PDF")
    assert "Untrusted report text" in _extract_pdf_text(pdf_bytes)


def test_risk_readiness_hitl_and_medical_sections_render() -> None:
    report = _sample_task1_report()
    assert report.criticality_assessment is not None
    task_description = "Automate routine product catalog reporting with safeguards."
    risk_assessment = calculate_risk_assessment(
        task_description,
        report.criticality_assessment,
        report.risks,
    )
    readiness_assessment = calculate_readiness_assessment(
        report.criticality_assessment,
        risk_assessment,
    )
    hitl_assessment = calculate_hitl_assessment(
        report.criticality_assessment,
        risk_assessment,
        readiness_assessment,
        task_domain="e-commerce",
        task_description=task_description,
    )
    medical_policy = _sample_task2_report().medical_safety_policy
    assert medical_policy is not None
    non_restricted_policy = medical_policy.model_copy(
        update={
            "restriction_applied": False,
            "restriction_reason": "No high medical restrictions were detected.",
        }
    )

    with patch("utils.report_renderer.st") as streamlit:
        render_risk_and_readiness_assessments(risk_assessment, readiness_assessment)
        render_hitl_assessment(hitl_assessment)
        render_medical_safety_policy(medical_policy)
        render_medical_safety_policy(non_restricted_policy)

    assert streamlit.metric.call_count >= 2
    assert streamlit.error.called
    assert streamlit.info.called


def test_task3_comparison_renderer_escapes_untrusted_html() -> None:
    report = _sample_task3_report()
    first_point = report.comparison_points[0].model_copy(
        update={"classical_ai": '<img src=x onerror="alert(1)">'}
    )
    report = report.model_copy(
        update={"comparison_points": [first_point, *report.comparison_points[1:]]}
    )

    with patch("utils.report_renderer.st") as streamlit:
        _render_comparison_table(report)

    rendered_html = streamlit.markdown.call_args.args[0]
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in rendered_html
    assert streamlit.markdown.call_args.kwargs["unsafe_allow_html"] is True


def test_apptest_navigation_default_and_about_page() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert app_module.NAV_OPTIONS == [
        "About",
        "Task 1 – E-commerce Automation",
        "Task 2 – Medical Automation",
        "Task 3 – AI vs Quantum Computing",
    ]
    assert at.sidebar.radio[0].value == "About"
    assert at.sidebar.radio[0].options == [
        app_module.NAV_LABELS[opt] for opt in app_module.NAV_OPTIONS
    ]

    all_text = " ".join(
        [el.value for el in at.title]
        + [el.value for el in at.subheader]
        + [el.value for el in at.header]
        + [el.value for el in at.markdown]
        + [el.value for el in at.info]
        + [el.value for el in at.warning]
    )
    assert "SMARTPROMPT GUARDIAN" in all_text
    assert "Criticality-Aware AI Task Automation Framework" in all_text
    assert "A. Project Overview" in all_text
    assert "B. Three Main Tasks" in all_text
    assert "C. Criticality Levels" in all_text
    assert "D. Workflow" in all_text
    assert "E. Safety Notice" in all_text


def test_apptest_task1_validation_analysis_and_state_persistence() -> None:
    sample_t1 = _sample_task1_report()

    with patch(
        "services.task1_analyzer.analyze_task1", return_value=sample_t1
    ) as mock_t1:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        # Navigate to Task 1
        at.sidebar.radio[0].set_value("Task 1 – E-commerce Automation").run()
        assert not at.exception

        # Empty submission should warn and NOT call Gemini
        at.button(key="task1_analyze_btn").click().run()
        assert mock_t1.call_count == 0
        assert len(at.warning) >= 1

        # Valid submission
        valid_prompt = "Automate customer support and standard refund processing with human review for high-value refunds."
        at.text_area(key="task1_description_input").set_value(valid_prompt).run()
        at.button(key="task1_analyze_btn").click().run()

        assert not at.exception
        assert mock_t1.call_count == 1
        assert at.session_state["task1_result"] == sample_t1
        assert at.session_state["task1_description"] == valid_prompt
        assert isinstance(at.session_state["task1_generated_at"], datetime)
        assert at.session_state["task1_pdf_bytes"].startswith(b"%PDF")
        assert "Task 1 (E-commerce)" in _saved_reports_text(at)
        t1_downloads = at.get("download_button")
        assert len(t1_downloads) == 1
        assert t1_downloads[0].label == "Download Task 1 PDF Report"

        # Verify automatic criticality detection and the exact 10-section order.
        subheaders = [s.value for s in at.subheader]
        expected_sections = [
            "Automatic Criticality Detection",
            "1. Task Summary",
            "2. Automation Feasibility",
            "3. Automation Decision",
            "4. Advantages",
            "5. Disadvantages",
            "6. Risks",
            "7. Mitigation Strategies",
            "8. Human Oversight",
            "9. Implementation Recommendations",
            "10. Final Conclusion",
        ]
        for expected in expected_sections:
            assert expected in subheaders

        assert (
            subheaders.index("4. Advantages")
            < subheaders.index("5. Disadvantages")
            < subheaders.index("6. Risks")
        )

        rendered_markdown = "\n".join(m.value for m in at.markdown)
        for item in sample_t1.disadvantages:
            assert item in rendered_markdown
        assert "1. Potential Harm" in rendered_markdown
        assert "6. Human Supervision Requirements" in rendered_markdown
        assert at.metric[0].value == "88%"

        # Switching pages must preserve state without calling Gemini again.
        at.sidebar.radio[0].set_value("About").run()
        at.sidebar.radio[0].set_value("Task 1 – E-commerce Automation").run()
        assert mock_t1.call_count == 1
        assert at.text_area(key="task1_description_input").value == valid_prompt
        assert at.session_state["task1_result"] == sample_t1
        assert at.session_state["task2_result"] is None
        assert at.session_state["task3_result"] is None


def test_apptest_task2_and_task3_and_error_handling() -> None:
    sample_t2 = _sample_task2_report()
    sample_t3 = _sample_task3_report("HIGH")

    with (
        patch(
            "services.task2_analyzer.analyze_task2", return_value=sample_t2
        ) as mock_t2,
        patch(
            "services.task3_analyzer.analyze_task3", return_value=sample_t3
        ) as mock_t3,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        # Task 2
        at.sidebar.radio[0].set_value("Task 2 – Medical Automation").run()
        assert any("advisory support tool only" in e.value.lower() for e in at.error)

        med_prompt = "Analyze patient symptoms and lab reports to suggest follow-up tests for physicians."
        at.text_area(key="task2_description_input").set_value(med_prompt).run()
        at.button(key="task2_analyze_btn").click().run()

        assert not at.exception
        assert mock_t2.call_count == 1
        assert at.session_state["task2_result"] == sample_t2
        assert isinstance(at.session_state["task2_generated_at"], datetime)
        assert at.session_state["task2_pdf_bytes"].startswith(b"%PDF")
        assert "Task 2 (Medical)" in _saved_reports_text(at)
        t2_downloads = at.get("download_button")
        assert len(t2_downloads) == 1
        assert t2_downloads[0].label == "Download Task 2 PDF Report"

        t2_subheaders = [s.value for s in at.subheader]
        for expected in [
            "Automatic Criticality Detection",
            "Application-Enforced Medical Safety Policy",
            "1. Task Summary",
            "2. Automation Feasibility",
            "3. Advantages",
            "4. Disadvantages",
            "5. Risks",
            "6. Mitigation Strategies",
            "7. AI-Assisted Activities",
            "8. Human-Controlled Decisions",
            "9. Human Oversight",
            "10. Final Conclusion",
        ]:
            assert expected in t2_subheaders
        assert any(
            "Do not automate consequential clinical decisions" in item.value
            for item in at.markdown
        )
        assert at.metric[0].value == "94%"

        # Task 3 (Scenario input + preset quick-fill + automatic criticality detection)
        at.sidebar.radio[0].set_value("Task 3 – AI vs Quantum Computing").run()

        # Empty scenario submission should warn and NOT call analyze_task3
        at.button(key="task3_compare_btn").click().run()
        assert mock_t3.call_count == 0

        # Quick-fill button populates scenario text without calling analyze_task3
        at.button(key="task3_preset_high").click().run()
        assert mock_t3.call_count == 0
        expected_preset = app_module.TASK3_PRESET_SCENARIOS["HIGH"]
        assert at.text_area(key="task3_scenario_input").value == expected_preset

        at.button(key="task3_compare_btn").click().run()

        assert not at.exception
        assert mock_t3.call_count == 1
        mock_t3.assert_called_with(expected_preset)
        assert at.session_state["task3_result"] == sample_t3
        assert isinstance(at.session_state["task3_generated_at"], datetime)
        assert at.session_state["task3_pdf_bytes"].startswith(b"%PDF")
        assert "Task 3 (AI vs Quantum)" in _saved_reports_text(at)
        t3_downloads = at.get("download_button")
        assert len(t3_downloads) == 1
        assert t3_downloads[0].label == "Download Task 3 PDF Report"
        assert at.session_state["task1_result"] is None

        t3_subheaders = [s.value for s in at.subheader]
        for expected in [
            "Automatic Criticality Detection",
            "1. Detected Criticality Level",
            "2. Technology Comparison",
            "3. AI Suitability",
            "4. Quantum Computing Suitability",
            "5. Limitations",
            "6. Safety Considerations",
            "7. Final Recommendation",
        ]:
            assert expected in t3_subheaders
        assert at.metric[0].value == "84%"

    # Test API 503 graceful error handling in AppTest
    with patch(
        "services.task1_analyzer.analyze_task1",
        side_effect=RuntimeError("503 Service Unavailable"),
    ):
        at_err = AppTest.from_file(APP_PATH, default_timeout=15)
        at_err.run()
        at_err.sidebar.radio[0].set_value("Task 1 – E-commerce Automation").run()
        at_err.text_area(key="task1_description_input").set_value(
            "Automate e-commerce order status lookup and FAQ chat responses."
        ).run()
        at_err.button(key="task1_analyze_btn").click().run()

        assert not at_err.exception
        assert any(
            "Gemini is temporarily unavailable. Please wait and try again." in e.value
            for e in at_err.error
        )


@pytest.mark.parametrize("level", ["LOW", "MEDIUM"])
def test_task3_quick_fill_presets_populate_scenario_without_analysis(
    level: str,
) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.sidebar.radio[0].set_value("Task 3 – AI vs Quantum Computing").run()

    at.button(key=f"task3_preset_{level.lower()}").click().run()

    assert not at.exception
    assert (
        at.text_area(key="task3_scenario_input").value
        == app_module.TASK3_PRESET_SCENARIOS[level]
    )
    assert at.session_state["task3_result"] is None


def _saved_reports_text(at: AppTest) -> str:
    """Collect sidebar text used to verify saved-report entries and empty states."""
    element_lists = (
        at.sidebar.markdown,
        at.sidebar.caption,
        at.sidebar.info,
        at.sidebar.warning,
    )
    return "\n".join(
        element.value for elements in element_lists for element in elements
    )


def _saved_report_button_keys(at: AppTest) -> set[str]:
    """Return keys for report navigation buttons currently rendered in the sidebar."""
    return {button.key for button in at.sidebar.button}


def test_saved_reports_empty_state_has_no_unavailable_tasks() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    text = _saved_reports_text(at)
    assert "No reports generated yet." in text
    assert "Run an analysis to view your saved reports here." in text
    assert "Not run" not in text
    assert _saved_report_button_keys(at).isdisjoint(
        {
            "view_saved_task1_result",
            "view_saved_task2_result",
            "view_saved_task3_result",
        }
    )


@pytest.mark.parametrize(
    ("result_key", "label", "report"),
    [
        ("task1_result", "Task 1 (E-commerce)", _sample_task1_report()),
        ("task2_result", "Task 2 (Medical)", _sample_task2_report()),
        ("task3_result", "Task 3 (AI vs Quantum)", _sample_task3_report("MEDIUM")),
    ],
)
def test_saved_reports_show_only_the_available_task(
    result_key: str,
    label: str,
    report: BaseModel,
) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.session_state[result_key] = report
    at.run()

    text = _saved_reports_text(at)
    assert label in text
    assert "Not run" not in text
    expected_button_key = f"view_saved_{result_key}"
    assert expected_button_key in _saved_report_button_keys(at)
    assert _saved_report_button_keys(at) == {expected_button_key}


def test_saved_reports_show_multiple_entries_once_and_include_available_times() -> None:
    generated_at = datetime(2025, 1, 2, 15, 4).astimezone()
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.session_state["task1_result"] = _sample_task1_report()
    at.session_state["task1_generated_at"] = generated_at
    at.session_state["task2_result"] = _sample_task2_report()
    at.session_state["task3_result"] = _sample_task3_report("HIGH")
    at.run()

    text = _saved_reports_text(at)
    for label in (
        "Task 1 (E-commerce)",
        "Task 2 (Medical)",
        "Task 3 (AI vs Quantum)",
    ):
        assert text.count(label) == 1
    expected_time = generated_at.astimezone().strftime("%b %d, %Y at %I:%M %p")
    assert f"Generated {expected_time}" in text
    for result_key in ("task1_result", "task2_result", "task3_result"):
        assert at.sidebar.button(key=f"view_saved_{result_key}").label == "View report"


def test_saved_reports_ignore_invalid_data_without_hiding_valid_reports() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.session_state["task1_result"] = {}
    at.session_state["task2_result"] = _sample_task2_report()
    at.session_state["task2_generated_at"] = "invalid timestamp"

    at.run()

    text = _saved_reports_text(at)
    assert "Task 2 (Medical)" in text
    assert "Generated" not in text
    assert "Task 1 (E-commerce)" not in text
    assert "Some saved reports could not be loaded." in text
    assert "view_saved_task1_result" not in _saved_report_button_keys(at)
    assert at.sidebar.button(key="view_saved_task2_result").label == "View report"


def test_view_saved_report_opens_workflow_with_existing_pdf_download() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.session_state["task3_result"] = _sample_task3_report("HIGH")
    at.run()

    at.sidebar.button(key="view_saved_task3_result").click().run()

    assert not at.exception
    assert at.sidebar.radio[0].value == "Task 3 – AI vs Quantum Computing"
    assert at.header[0].value == "Task 3 – Classical AI vs Quantum Computing"
    downloads = at.get("download_button")
    assert len(downloads) == 1
    assert downloads[0].label == "Download Task 3 PDF Report"
