# SmartPrompt Guardian

SmartPrompt Guardian is an AI-assisted task assessment application built
with Python and Streamlit. It analyzes proposed automation tasks,
evaluates their criticality and risks, estimates automation readiness,
and recommends an appropriate level of human oversight.

The application uses Google Gemini through LangChain for AI-assisted
analysis and Pydantic schemas for structured outputs. Safety-related
decisions and automation controls are handled through application logic
rather than relying solely on generated text.

## Key Features

-   **Criticality assessment:** Classifies tasks as LOW, MEDIUM, or HIGH
    criticality.
-   **Risk assessment:** Evaluates six risk categories:
    -   Security
    -   Privacy
    -   Operational
    -   Financial
    -   Ethical
    -   Safety
-   **Automation readiness:** Calculates a weighted readiness score
    using:
    -   Technical Feasibility --- 20%
    -   Risk Management --- 25%
    -   Reliability --- 20%
    -   Human Supervision --- 20%
    -   Privacy and Security --- 15%
-   **Human-in-the-Loop controls:** Recommends fully automated,
    supervised, or human-controlled operation according to safety and
    risk rules.
-   **Task-specific analysis:** Provides dedicated analysis for
    e-commerce automation, medical automation, and classical AI versus
    quantum computing.
-   **Mitigation guidance:** Produces risks, safeguards, implementation
    recommendations, and human oversight checkpoints.
-   **PDF reports:** Generates downloadable analysis reports.
-   **Input and application safeguards:** Includes input validation,
    safer error messages, logging, API-client configuration, and
    security checks.

## Technology Stack

-   Python
-   Streamlit
-   LangChain
-   Google Gemini
-   Pydantic
-   ReportLab
-   Pytest

## Project Structure

``` text
Smartprompt_guardian/
├── app.py
├── config.py
├── core/
│   ├── llm.py
│   ├── prompts.py
│   └── schemas.py
├── security/
│   ├── input_validator.py
│   └── safety_guard.py
├── services/
│   ├── automation_engine.py
│   ├── classifier.py
│   ├── criticality_detector.py
│   ├── guardian.py
│   ├── mitigation_engine.py
│   ├── quantum_comparator.py
│   ├── risk_analyzer.py
│   ├── task1_analyzer.py
│   ├── task2_analyzer.py
│   └── task3_analyzer.py
├── tests/
├── utils/
│   ├── error_handler.py
│   ├── logger.py
│   └── pdf_report.py
├── .env.example
├── .gitignore
└── requirements.txt
```

The exact files in your local project may include additional modules and
tests.

## Getting Started

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR-USERNAME/SmartPrompt-Guardian.git
cd SmartPrompt-Guardian
```

Replace `YOUR-USERNAME` with the GitHub account that owns the
repository.

### 2. Create and activate a virtual environment

On Windows PowerShell:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` powershell
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root. Add your own Gemini API key
and the model configuration expected by `config.py`.

Example:

``` env
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
MAX_RETRIES=2
```

Use the exact environment-variable names read by your project's
`config.py` if they differ from this example.

**Security:** Never commit `.env`, API keys, passwords, or other
credentials to GitHub. Keep `.env` excluded through `.gitignore`. Commit
only a `.env.example` containing placeholder values.

### 5. Run the application

``` powershell
streamlit run app.py
```

Streamlit will display a local address in the terminal. Open that
address in your browser.

## Using the Application

1.  Start the Streamlit application.
2.  Select the required analysis task.
3.  Enter a clear description of the proposed task or scenario.
4.  Run the analysis.
5.  Review the criticality, risk categories, readiness score, automation
    recommendation, and human oversight requirements.
6.  Download the generated PDF report when available.

### Supported analysis scenarios

  -----------------------------------------------------------------------
  Task                                Purpose
  ----------------------------------- -----------------------------------
  Task 1 --- E-commerce Automation    Assesses automation of public
                                      product-description categorization
                                      and daily reporting.

  Task 2 --- Medical Automation       Assesses medical automation risks
                                      and enforces human control over
                                      consequential clinical decisions.

  Task 3 --- AI vs Quantum Computing  Compares classical AI and quantum
                                      computing for logistics-related
                                      optimization scenarios.
  -----------------------------------------------------------------------

## Running Tests

Run the complete test suite from the project root:

``` powershell
python -m pytest tests/ -v
```

To check Python compilation:

``` powershell
python -m compileall -q .
```

The latest verified regression run completed with **168 tests passed and
0 failures**, with **96% production-source coverage**. Ruff linting and
formatting, compilation, Bandit, and dependency auditing also passed for
this checkout. Run the commands above to verify its present state.

## Safety and Limitations

-   AI-generated assessments are decision-support outputs and should be
    reviewed before consequential use.
-   High-criticality medical decisions must remain under qualified
    healthcare professionals. The application must not be used to
    autonomously diagnose, prescribe, adjust medication, or select
    treatment.
-   Medium-criticality logistics recommendations require appropriate
    operational review before consequential changes.
-   Human approval interactions in the current application are
    demonstrative unless authenticated reviewer identity and
    authorization are implemented.
-   A readiness score is an application assessment, not a guarantee that
    a system is safe or suitable for deployment.
-   Prompt-injection defenses use input validation, data encoding, and
    explicit prompt boundaries, but prompt injection cannot be eliminated
    completely. Treat generated content as untrusted and retain deterministic
    application safety controls.
-   Live Gemini functionality requires a valid API key, network access,
    and an available supported model.
-   This project is an academic/prototype application, not a certified
    safety-critical or production clinical system.

## Security Notes

-   Do not upload secrets or `.env` files.
-   Keep dependencies updated and review security advisories.
-   Use least-privilege access for any connected services.
-   Review generated outputs and logs before using them in real
    operational environments.

## License

No license has been specified yet. Unless a license is added to this
repository, reuse and redistribution are subject to the applicable
default copyright rules.
