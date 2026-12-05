import runpy
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("script_name", "analyzer"),
    [
        ("test_task1.py", "services.task1_analyzer.analyze_task1"),
        ("test_task2.py", "services.task2_analyzer.analyze_task2"),
        ("test_task3.py", "services.task3_analyzer.analyze_task3"),
        ("test_pdf.py", "services.task1_analyzer.analyze_task1"),
    ],
)
def test_demo_scripts_do_not_call_provider_workflows_on_import(
    script_name: str,
    analyzer: str,
) -> None:
    with patch(analyzer) as analyze:
        runpy.run_path(str(PROJECT_ROOT / script_name))

    analyze.assert_not_called()
