"""Generates a Word documentation file for the organon package modules."""
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "organon_modules_documentation.docx")

# ── colour palette ──────────────────────────────────────────────────────────
DARK_BLUE   = RGBColor(0x1F, 0x39, 0x64)   # h1 / title
MID_BLUE    = RGBColor(0x2E, 0x74, 0xB5)   # h2
STEEL_BLUE  = RGBColor(0x5B, 0x9B, 0xD5)   # h3
LIGHT_BLUE  = RGBColor(0xBD, 0xD7, 0xEE)   # table header fill
ACCENT      = RGBColor(0xC0, 0x04, 0x04)   # enum / class names
CODE_GREY   = RGBColor(0x59, 0x59, 0x59)   # code/mono text
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)


# ── low-level XML helpers ────────────────────────────────────────────────────
def set_cell_bg(cell, rgb: RGBColor):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    hex_color = f"{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)


def set_cell_border(cell, border_spec):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge, attrs in border_spec.items():
        el = OxmlElement(f"w:{edge}")
        for k, v in attrs.items():
            el.set(qn(f"w:{k}"), v)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def thin_border(cell):
    spec = {side: {"val": "single", "sz": "4", "space": "0", "color": "2E74B5"}
            for side in ("top", "left", "bottom", "right")}
    set_cell_border(cell, spec)


# ── paragraph / run helpers ──────────────────────────────────────────────────
def heading(doc, text, level, color=None):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for run in h.runs:
        run.font.color.rgb = color or [None, DARK_BLUE, MID_BLUE, STEEL_BLUE][min(level, 3)]
    return h


def para(doc, text="", bold=False, italic=False, size=10, color=None, mono=False, indent=0):
    p   = doc.add_paragraph()
    run = p.add_run(text)
    run.bold         = bold
    run.italic       = italic
    run.font.size    = Pt(size)
    if color:
        run.font.color.rgb = color
    if mono:
        run.font.name  = "Courier New"
        run.font.size  = Pt(9)
    if indent:
        p.paragraph_format.left_indent = Cm(indent)
    return p


def bullet(doc, text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.5 + level * 0.5)
    run = p.add_run(text)
    run.font.size = Pt(10)
    return p


def code_block(doc, lines):
    for line in lines:
        p   = doc.add_paragraph()
        p.paragraph_format.left_indent  = Cm(1.0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after  = Pt(0)
        run = p.add_run(line)
        run.font.name  = "Courier New"
        run.font.size  = Pt(9)
        run.font.color.rgb = CODE_GREY


def section_rule(doc):
    """Thin horizontal rule after a major section."""
    p  = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pb  = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"),   "single")
    bot.set(qn("w:sz"),    "6")
    bot.set(qn("w:space"), "1")
    bot.set(qn("w:color"), "2E74B5")
    pb.append(bot)
    pPr.append(pb)


# ── table helpers ────────────────────────────────────────────────────────────
def make_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT

    # header row
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = h
        set_cell_bg(cell, LIGHT_BLUE)
        thin_border(cell)
        run = cell.paragraphs[0].runs[0]
        run.bold            = True
        run.font.color.rgb  = DARK_BLUE
        run.font.size       = Pt(10)
        if col_widths:
            cell.width = Inches(col_widths[i])

    # data rows
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = val
            thin_border(cell)
            run = cell.paragraphs[0].runs[0]
            run.font.size = Pt(9.5)
            if col_widths:
                cell.width = Inches(col_widths[c_idx])

    return table


# ── document assembly ────────────────────────────────────────────────────────
def build():
    doc = Document()

    # page margins
    for section in doc.sections:
        section.top_margin    = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin   = Cm(2.5)
        section.right_margin  = Cm(2.5)

    # ── Title page ────────────────────────────────────────────────────────────
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Organon AutoML Library")
    r.bold            = True
    r.font.size       = Pt(28)
    r.font.color.rgb  = DARK_BLUE

    t2 = doc.add_paragraph()
    t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = t2.add_run("Module Reference Documentation")
    r2.font.size      = Pt(16)
    r2.font.color.rgb = MID_BLUE

    doc.add_paragraph()
    intro = doc.add_paragraph()
    intro.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ri = intro.add_run(
        "This document describes the architecture, key classes, enumerations, "
        "and configuration objects of each major module in the organon package."
    )
    ri.font.size  = Pt(11)
    ri.font.italic = True

    doc.add_page_break()

    # ── Overview ──────────────────────────────────────────────────────────────
    heading(doc, "Package Overview", 1)
    para(doc,
         "Organon is an enterprise-grade AutoML library designed for regulated financial services "
         "use cases including credit scoring, fraud detection, anti-money laundering, customer churn "
         "prediction, and insurance underwriting. The library is organised into five top-level modules:",
         size=10)
    doc.add_paragraph()

    make_table(doc,
        ["Module", "Full Name", "Primary Responsibility"],
        [
            ["FL",     "Foundational Library",          "Core utilities: DataFrames, logging, mathematics, serialisation, I/O"],
            ["AFE",    "Automated Feature Extraction",  "Temporal feature engineering over transactional / time-series data"],
            ["IDQ",    "Integrated Data Quality",       "Statistical data quality monitoring, PSI, distribution drift detection"],
            ["ML",     "Machine Learning",              "Tabular modelling, feature selection/reduction, text classification, image tasks"],
            ["Common", "Common Utilities",              "Development-mode helpers shared across modules"],
        ],
        col_widths=[0.7, 2.2, 3.8],
    )

    doc.add_paragraph()
    para(doc,
         "All modules are fully available as Python source (.py) files. The library is sklearn-compatible "
         "at the modelling layer — all classifiers and regressors implement the sklearn estimator interface "
         "(fit / predict / score / get_params / set_params) and can be used inside GridSearchCV or Pipeline.",
         size=10)

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════════
    # MODULE 1 — FL
    # ══════════════════════════════════════════════════════════════════════════
    heading(doc, "Module 1 — FL: Foundational Library", 1)
    para(doc,
         "The FL module provides the cross-cutting infrastructure that all other modules depend on. "
         "It is not used directly in application pipelines but defines the data abstractions, "
         "logging framework, mathematical utilities, and exception types that the rest of the library builds upon.",
         size=10)
    section_rule(doc)
    doc.add_paragraph()

    # 1.1 DataFrame abstraction
    heading(doc, "1.1  DataFrame Abstraction — IDataFrame", 2)
    para(doc,
         "IDataFrame is the central data abstraction. It decouples all domain logic from any specific "
         "DataFrame backend. Concrete implementations exist for pandas, Dask, NumPy 2-D arrays, and "
         "dict-based frames. Code operating on IDataFrame works identically across all backends.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Method / Property", "Description"],
        [
            ["set_value(value, column_name, row_index)", "Set a single cell value"],
            ["get_value(column_name, row_index)",        "Retrieve a single cell or full column as list"],
            ["contains_column(column_name) → bool",     "Check whether a column exists"],
            ["try_add(column_name, data, mark_gc)",      "Add a column; optionally mark it for garbage collection"],
            ["remove(column_names)",                     "Drop one or more columns"],
            ["collect_garbage_columns()",                "Remove all columns marked for garbage collection"],
            ["get_column_names() → List[str]",           "Return all column names"],
            ["get_subset_as_pandas_df(indices, columns)","Return a row/column subset as a pandas DataFrame"],
            ["copy_as_pandas_df()",                      "Return a full copy as a pandas DataFrame"],
            ["row_count",                                "Number of rows (property)"],
        ],
        col_widths=[3.0, 3.6],
    )
    doc.add_paragraph()

    para(doc, "DataFrameOperationsFactory selects the correct backend implementation at runtime:", size=10)
    bullet(doc, "DictDataFrameOperations  — for dict-based frames")
    bullet(doc, "PandasDataFrameOperations — for pandas DataFrames (default in most pipelines)")
    bullet(doc, "DaskDataFrameOperations   — for Dask DataFrames (distributed / large-scale data)")
    doc.add_paragraph()

    # 1.2 Logging
    heading(doc, "1.2  Logging — LogHelper", 2)
    para(doc,
         "LogHelper is a static utility class providing application-wide structured logging. "
         "It wraps Python's standard logging module with a custom formatter (OrganonFormatter) "
         "that applies level-specific format strings and supports global key-value extras "
         "appended to every log line.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Method", "Description"],
        [
            ["initialize(format, file_path, console, level, log_to_file)", "Bootstrap the logging system"],
            ["add_file_handler(file_path, logger_name)",                   "Attach a file output handler"],
            ["add_console_handler(logger_name)",                           "Attach a console output handler"],
            ["set_logger_level(level, logger_name)",                       "Change the active log level"],
            ["info(message)",                                              "Log at INFO level"],
            ["debug(message)",                                             "Log at DEBUG level"],
            ["warning(message)",                                           "Log at WARNING level"],
            ["error(message)",                                             "Log at ERROR level"],
            ["exception(message)",                                         "Log ERROR with stack trace"],
            ["critical(message)",                                          "Log at CRITICAL level"],
            ["add_global_extra(key, value)",                               "Append a key-value pair to all future log records"],
        ],
        col_widths=[3.3, 3.3],
    )
    doc.add_paragraph()

    # 1.3 Mathematics
    heading(doc, "1.3  Mathematics", 2)
    para(doc,
         "The fl.mathematics sub-package provides low-level numerical routines used internally by "
         "IDQ and AFE. Key capabilities include:", size=10)
    bullet(doc, "Balanced interval computation for PSI histogram bucketing (get_balanced_intervals_and_statistics)")
    bullet(doc, "Linear algebra and covariance matrix operations")
    bullet(doc, "Interval and SumTriple data structures for accumulating per-bucket statistics")
    bullet(doc, "Constants: NEGATIVE_INFINITY, POSITIVE_INFINITY, DOUBLE_MIN, DOUBLE_MAX")
    doc.add_paragraph()

    # 1.4 Exception handling
    heading(doc, "1.4  Exception Handling", 2)
    para(doc,
         "KnownException (fl.core.exceptionhandling) is the base exception type for all anticipated "
         "error conditions in the library. Catching KnownException distinguishes expected validation "
         "failures from unexpected runtime errors.",
         size=10)

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════════
    # MODULE 2 — AFE
    # ══════════════════════════════════════════════════════════════════════════
    heading(doc, "Module 2 — AFE: Automated Feature Extraction", 1)
    para(doc,
         "AFE transforms raw transactional or time-series event records into a flat, entity-level "
         "feature matrix suitable for supervised or unsupervised machine learning. For each entity "
         "(e.g., customer, account) it computes statistical aggregates over configurable time windows "
         "using a library of operators. The feature matrix produced by AFE is the primary input to the ML module.",
         size=10)
    section_rule(doc)
    doc.add_paragraph()

    # 2.1 Data model
    heading(doc, "2.1  Transaction Data Model", 2)
    para(doc,
         "Each event record is an instance of TransactionFileRecord and carries:", size=10)
    bullet(doc, "date  — event timestamp encoded as float")
    bullet(doc, "q_array  — array of numeric (quantity) values for the event")
    bullet(doc, "d_array  — array of categorical (dimension) values for the event")
    para(doc,
         "TransactionFileRecordCollection stores all events for all entities in contiguous NumPy arrays "
         "for memory efficiency, indexed by an entity_index_map that maps entity IDs to their row indices. "
         "Records can be sorted per entity by any date column.",
         size=10, indent=0)
    doc.add_paragraph()

    # 2.2 Operators
    heading(doc, "2.2  AfeOperator — Feature Extraction Operators", 2)
    para(doc,
         "Each operator defines how a numeric or categorical column is aggregated over a time window "
         "for a given entity. Operators are grouped into three sets based on their temporal semantics:",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Operator", "Value", "Set", "Description"],
        [
            ["Density",          "0",  "Set 1", "Event density (count / window length)"],
            ["Min",              "1",  "Set 1", "Minimum quantity value in window"],
            ["Max",              "2",  "Set 1", "Maximum quantity value in window"],
            ["Sum",              "3",  "Set 1", "Sum of quantity values in window"],
            ["Frequency",        "4",  "Set 1", "Raw event count in window"],
            ["CountDistinct",    "11", "Set 1", "Count of unique dimension values in window"],
            ["Mode",             "12", "Set 1", "Most frequent dimension value in window"],
            ["TimeSinceFirst",   "5",  "Set 2", "Time elapsed since first event in window"],
            ["TimeSinceLast",    "6",  "Set 2", "Time elapsed since most recent event in window"],
            ["Ratio",            "7",  "Set 2", "Ratio of quantity sums across two sub-windows"],
            ["SumTrend",         "8",  "Set 3", "Trend of Sum across consecutive sub-windows"],
            ["FrequencyTrend",   "9",  "Set 3", "Trend of Frequency across consecutive sub-windows"],
            ["DensityTrend",     "10", "Set 3", "Trend of Density across consecutive sub-windows"],
        ],
        col_widths=[1.4, 0.5, 0.6, 4.1],
    )
    doc.add_paragraph()

    # 2.3 Enums
    heading(doc, "2.3  Configuration Enumerations", 2)
    doc.add_paragraph()
    make_table(doc,
        ["Enum", "Values", "Purpose"],
        [
            ["AfeLearningType",      "Supervised (0), Unsupervised (1)",                         "Controls whether target labels guide feature selection"],
            ["AfeTargetColumnType",  "Binary (0), Scalar (1), MultiClass (3)",                   "Type of prediction target; affects scoring and feature ranking"],
            ["DateResolution",       "Year, Month, Day, Hour, Minute, Second",                   "Granularity of time-window boundaries"],
        ],
        col_widths=[1.7, 2.5, 2.4],
    )
    doc.add_paragraph()

    # 2.4 Main classes
    heading(doc, "2.4  Key Classes", 2)
    doc.add_paragraph()

    para(doc, "AFE  (afe.services.afe_executor)", bold=True, size=10)
    para(doc,
         "Top-level service class and the main entry point for users. Generic over the model output type.",
         size=10, indent=0.5)
    make_table(doc,
        ["Method", "Description"],
        [
            ["init_dev_mode(log_to_console, log_file)", "Initialise logging for development / debugging"],
            ["fit(settings: AfeModellingSettings)",     "Run supervised or unsupervised feature extraction and return the model output"],
            ["transform(trx_source, target_source, for_date, …)", "Score new data using a previously fitted AFE model"],
        ],
        col_widths=[3.0, 3.6],
    )
    doc.add_paragraph()

    para(doc, "BaseRecordReader  (afe.dataaccess.services.base_record_reader)", bold=True, size=10)
    para(doc,
         "Abstract base for all data access classes. Concrete subclasses implement read_text_source, "
         "read_dataframe_source, and read_db_source to support file-based, in-memory, and database-backed "
         "transaction sources respectively.",
         size=10, indent=0.5)
    doc.add_paragraph()

    para(doc, "AfeAlgorithmSettings  (afe.domain.settings.afe_algorithm_settings)", bold=True, size=10)
    make_table(doc,
        ["Parameter", "Type", "Description"],
        [
            ["dimension_compression_ratio", "float", "Controls how aggressively high-cardinality dimensions are compressed"],
            ["dimension_max_cardinality",   "int",   "Maximum number of distinct dimension values retained before compression"],
        ],
        col_widths=[2.2, 0.8, 3.6],
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════════
    # MODULE 3 — IDQ
    # ══════════════════════════════════════════════════════════════════════════
    heading(doc, "Module 3 — IDQ: Integrated Data Quality", 1)
    para(doc,
         "IDQ provides a comprehensive suite of statistical data quality controls for monitoring "
         "production machine learning models. It compares data distributions across time partitions, "
         "detects schema drift, and produces traffic-light (green / amber / red) reports aligned with "
         "bank model validation standards. The primary metric is PSI (Population Stability Index), "
         "the industry standard for detecting distributional shift in credit and fraud models.",
         size=10)
    section_rule(doc)
    doc.add_paragraph()

    # 3.1 Test types
    heading(doc, "3.1  DqTestType — Test Type Constants", 2)
    para(doc,
         "DqTestType defines all available test categories. Tests are grouped by the aspect of data "
         "quality they assess:", size=10)
    doc.add_paragraph()

    make_table(doc,
        ["Group", "Test Constants", "Description"],
        [
            ["Schema integrity",
             "TABLE_NEW_FIELD_CONTROL (1)\nTABLE_REMOVED_FILED_CONTROL (2)\nTABLE_FILED_TYPE_CONTROL (3)\nTABLE_FILED_LENGTH_CONTROL (4)",
             "Detect schema changes: new/removed columns, type changes, length changes"],
            ["Table size / count",
             "TABLE_EMPTY_TABLE_CONTROL (5)\nTABLE_SIZE_*_CONTROL (6–9, 14)\nTABLE_COUNT_*_CONTROL (10–13, 15)",
             "Monitor row counts with confidence interval (CI), traffic light (TL), and anomaly detection (AD) thresholds"],
            ["Distribution (PSI)",
             "PSI (16)\nPSI_NOMINAL_VALUES\nPSI_NUMERIC_VALUES",
             "Population Stability Index for numeric and nominal columns"],
            ["Traffic light & mean",
             "TRAFFIC_LIGHT (17)\nMEAN_TL (19)\nMEAN_CI (20)\nMEAN_AD (21)\nMODELLING_AND_TL/CI (22–23)",
             "Threshold-based green/amber/red reporting on column means and modelling metrics"],
            ["Column-level validity",
             "UNEXPECTED_VALUE_CONTROL (18)\nCOLUMN_RANGE_CONTROL (24)\nCOLUMN_POPULATION_PERCENT_CONTROL (25)\nCOLUMN_VALID_VALUE_CONTROL (26)\nCOLUMN_UNVALID_VALUE_CONTROL (27)\nCARDINALITY_CONTROL (28)\nALL_VALUES_ARE_ZERO_CONTROL (29)\nALL_VALUES_ARE_NULL_CONTROL (30)",
             "Value-level integrity: range checks, valid/invalid value sets, cardinality, all-zero and all-null columns"],
        ],
        col_widths=[1.5, 2.8, 2.3],
    )
    doc.add_paragraph()

    # 3.2 Control types
    heading(doc, "3.2  DqControlType — Control Categories", 2)
    doc.add_paragraph()
    make_table(doc,
        ["Control Type", "Description"],
        [
            ["EMPTY_TABLE",                        "Checks whether the data table contains any rows"],
            ["TABLE_COLUMNS",                      "Validates column presence, type, and length against a reference schema"],
            ["STABLE_COLUMN",                      "Monitors whether column distributions are stable over time"],
            ["UNEXPECTED_NUMERICAL_VALUES",        "Flags numeric values outside an expected range"],
            ["UNEXPECTED_NOMINAL_VALUES",          "Flags categorical values not in the approved set"],
            ["DUPLICATE_KEYS",                     "Detects duplicate primary key values"],
            ["COLUMN_MEAN",                        "Monitors column mean against CI / traffic-light thresholds"],
            ["DATA_SOURCE_STATS_TL_CONTROL",       "Traffic-light control on data source level statistics"],
            ["DATA_SOURCE_STATS_TIME_SERIES_CONTROL", "Time-series monitoring of data source statistics"],
            ["PSI_NOMINAL_VALUES",                 "PSI computation for categorical (nominal) columns"],
            ["PSI_NUMERIC_VALUES",                 "PSI computation for numeric columns using balanced histogram bucketing"],
        ],
        col_widths=[2.8, 3.8],
    )
    doc.add_paragraph()

    # 3.3 Statistical functions
    heading(doc, "3.3  DqStatisticalFunctions", 2)
    para(doc,
         "Core statistical routines used internally by IDQ controls:", size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Method", "Description"],
        [
            ["get_percentages_from_frequencies(frequencies)",
             "Convert a frequency dict to percentage dict (sums to 1)"],
            ["get_balanced_intervals_and_statistics(frequencies, max_intervals, min_bucket_size)",
             "Build balanced histogram buckets from value frequencies; returns SortedDict[Interval, SumTriple]"],
            ["population_stability_index(left_freq, right_freq, min_injection)",
             "Calculate PSI between two frequency distributions; returns (max_category, psi_value)"],
        ],
        col_widths=[3.2, 3.4],
    )
    para(doc,
         "PSI thresholds follow the industry standard: PSI < 0.1 = stable (green), "
         "0.1 ≤ PSI < 0.2 = minor shift (amber), PSI ≥ 0.2 = significant shift (red).",
         size=10, indent=0)
    doc.add_paragraph()

    # 3.4 IDQ executor
    heading(doc, "3.4  IDQ Executor", 2)
    para(doc,
         "IDQ (idq.services.idq_executor) is the top-level service class. It is generic over the "
         "user input service and settings type, enabling different IDQ configurations to be composed.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Method / Parameter", "Description"],
        [
            ["set_calculation_settings(input_source_settings, max_nominal_cardinality_count, outlier_parameter, name, partitions)",
             "Configure an IDQ calculation run. max_nominal_cardinality_count controls how many distinct values "
             "are treated as categorical before a column is treated as numeric."],
            ["_get_user_settings_instance()",
             "Abstract — returns the appropriate DqUserInput settings object"],
            ["_get_user_input_service()",
             "Abstract — returns the user input service for this IDQ variant"],
        ],
        col_widths=[2.8, 3.8],
    )

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════════
    # MODULE 4 — ML
    # ══════════════════════════════════════════════════════════════════════════
    heading(doc, "Module 4 — ML: Machine Learning", 1)
    para(doc,
         "The ML module is the largest in the library. It is subdivided into seven functional areas: "
         "tabular modelling, hyperparameter optimisation, feature selection, feature reduction, "
         "sampling, text classification, and image tasks (object detection and classification). "
         "All tabular estimators are sklearn-compatible.",
         size=10)
    section_rule(doc)
    doc.add_paragraph()

    # 4.1 Modelling
    heading(doc, "4.1  Tabular Modelling", 2)

    heading(doc, "4.1.1  BaseModeller and BaseClassifier", 3)
    para(doc,
         "BaseModeller is the root abstract class for all estimators. It implements the sklearn "
         "estimator protocol in one place so that concrete algorithm classes only need to implement "
         "four methods: _fit, _predict, _score, and _get_params_with_defaults. "
         "BaseClassifier extends BaseModeller with probability estimation (_predict_proba) and "
         "sets _estimator_type = 'classifier' for sklearn GridSearch compatibility.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Method", "Override in subclass?", "Description"],
        [
            ["fit(train_data, target_data)",            "No — call _fit",      "Public sklearn fit; stores train_data_columns_ and fitted_ flag"],
            ["predict(data)",                           "No — call _predict",  "Public sklearn predict; checks is_fitted first"],
            ["predict_proba(data)  [classifier only]",  "No — call _predict_proba", "Return class probability scores"],
            ["score(train_data, target_data)",          "No — call _score",    "Return float score (accuracy for classifiers)"],
            ["get_params(deep)",                        "Rarely",              "Return parameter dict; required for sklearn Pipeline / GridSearchCV"],
            ["set_params(**params)",                    "Rarely",              "Set parameters by name; required for sklearn clone / GridSearchCV"],
            ["clone()",                                 "No",                  "Return a new unfitted copy with the same hyperparameters"],
            ["_fit(train_data, target_data)",           "Yes",                 "Implement training logic here"],
            ["_predict(data)",                          "Yes",                 "Implement prediction logic here"],
            ["_score(train_data, target_data)",         "Yes",                 "Implement scoring logic here"],
            ["_get_params_with_defaults()",             "Yes",                 "Return dict of {param_name: default_value}"],
            ["modeller_type  (property)",               "Yes",                 "Return ModellerType.CLASSIFIER or ModellerType.REGRESSOR"],
        ],
        col_widths=[2.6, 1.5, 2.5],
    )
    doc.add_paragraph()

    heading(doc, "4.1.2  Available Algorithms", 3)
    doc.add_paragraph()
    make_table(doc,
        ["Modeller Enum Value", "Type", "Underlying Library"],
        [
            ["LOGISTIC_REGRESSION_CLASSIFIER", "Classifier", "scikit-learn LogisticRegression"],
            ["GAM_CLASSIFIER",                 "Classifier", "pyGAM / pygam LogisticGAM"],
            ["RF_CLASSIFIER",                  "Classifier", "scikit-learn RandomForestClassifier"],
            ["GBM_CLASSIFIER",                 "Classifier", "scikit-learn GradientBoostingClassifier"],
            ["LIGHTGBM_CLASSIFIER",            "Classifier", "LightGBM LGBMClassifier"],
            ["XGBOOST_CLASSIFIER",             "Classifier", "XGBoost XGBClassifier"],
            ["MULTI_LAYER_PERCEPTRON_CLASSIFIER", "Classifier", "scikit-learn MLPClassifier"],
            ["STACKING_ENSEMBLE_CLASSIFIER",   "Classifier", "scikit-learn StackingClassifier"],
            ["VOTING_ENSEMBLE_CLASSIFIER",     "Classifier", "scikit-learn VotingClassifier"],
            ["RIDGE",                          "Regressor",  "scikit-learn Ridge"],
            ["LASSO",                          "Regressor",  "scikit-learn Lasso"],
            ["GAM_REGRESSOR",                  "Regressor",  "pyGAM LinearGAM"],
            ["RANDOM_FOREST_REGRESSOR",        "Regressor",  "scikit-learn RandomForestRegressor"],
            ["GBM_REGRESSOR",                  "Regressor",  "scikit-learn GradientBoostingRegressor"],
            ["LIGHTGBM_REGRESSOR",             "Regressor",  "LightGBM LGBMRegressor"],
            ["XGBOOST_REGRESSOR",              "Regressor",  "XGBoost XGBRegressor"],
            ["MULTI_LAYER_PERCEPTRON_REGRESSOR", "Regressor", "scikit-learn MLPRegressor"],
        ],
        col_widths=[2.8, 1.0, 2.8],
    )
    doc.add_paragraph()

    heading(doc, "4.1.3  Hyperparameter Optimisation", 3)
    para(doc,
         "HPOService (ml.modelling.model_selection.domain.services.hpo_service) orchestrates "
         "hyperparameter search. It wraps multiple modellers in an sklearn Pipeline "
         "and runs the selected search strategy across all of them in one call.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["SearchType", "Backend", "Notes"],
        [
            ["GRID",         "sklearn GridSearchCV",      "Exhaustive grid; all combinations evaluated"],
            ["RANDOM",       "sklearn RandomizedSearchCV","Samples a fixed number of parameter combinations at random"],
            ["MODEL_BASED",  "skopt BayesSearchCV",       "Bayesian optimisation; single scoring metric only"],
        ],
        col_widths=[1.3, 2.2, 3.1],
    )
    doc.add_paragraph()

    # 4.2 Feature selection
    heading(doc, "4.2  Feature Selection", 2)
    para(doc,
         "Four supervised and unsupervised selection algorithms are available, "
         "all extending BaseSupervisedFeatureSelectionService or BaseUnsupervisedFeatureSelectionService:",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Algorithm", "Settings Class", "Method", "Target Support"],
        [
            ["Random Forest importance", "RFSelectionSettings",          "Supervised",   "BINARY, SCALAR, MULTICLASS"],
            ["LASSO regularisation",     "LassoSelectionSettings",       "Supervised",   "BINARY, SCALAR"],
            ["CFS (Correlation-based Feature Selection)", "CFSSelectionSettings", "Supervised", "BINARY, SCALAR"],
            ["Feature similarity / correlation", "FeatureSimilaritySelectionSettings", "Unsupervised", "Any"],
            ["Sweep selection",          "SweepSelectionSettings",       "Unsupervised", "Any"],
        ],
        col_widths=[1.9, 2.0, 1.2, 1.5],
    )
    doc.add_paragraph()
    para(doc, "CFSSelectionSettings key parameters:", bold=True, size=10)
    make_table(doc,
        ["Parameter", "Default", "Description"],
        [
            ["max_backtracks", "5",    "Maximum backtracking steps in the best-first search"],
            ["prioritize_performance", "False", "When True, favours predictive performance over subset size"],
        ],
        col_widths=[2.0, 0.8, 3.8],
    )
    doc.add_paragraph()

    # 4.3 Feature reduction
    heading(doc, "4.3  Feature Reduction", 2)
    para(doc,
         "Feature reduction removes columns that are uninformative or redundant, "
         "reducing dimensionality before modelling. Five strategies are available:",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["FeatureReductionType", "Value", "Description"],
        [
            ["NULL",                   "1", "Remove columns that exceed a configurable null-value percentage threshold"],
            ["STABILITY",              "2", "Remove columns whose distributions are unstable across time partitions"],
            ["UNIVARIATE_PERFORMANCE", "3", "Remove columns with insufficient univariate predictive power (AUC / correlation)"],
            ["SIMILAR_DISTRIBUTION",   "4", "Remove one of each pair of columns with near-identical distributions"],
            ["HIGH_CORRELATION",       "5", "Remove one of each pair of columns whose Pearson correlation exceeds a threshold"],
        ],
        col_widths=[2.2, 0.5, 3.9],
    )
    doc.add_paragraph()

    # 4.4 Sampling
    heading(doc, "4.4  Sampling", 2)
    para(doc,
         "SamplingService handles train/test splitting and class imbalance adjustment. "
         "Stratified splitting is supported via strata_columns.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["SamplingStrategy", "Value", "Description"],
        [
            ["OVERSAMPLING",    "1", "Duplicate minority class rows to reach the target sampling_ratio"],
            ["UNDERSAMPLING",   "2", "Remove majority class rows to reach the target sampling_ratio"],
            ["RANDOM_SAMPLING", "3", "Randomly sample a given proportion of the data (no class balancing)"],
        ],
        col_widths=[1.8, 0.5, 4.3],
    )
    doc.add_paragraph()

    # 4.5 Text classification
    heading(doc, "4.5  Text Classification", 2)
    para(doc,
         "TextClassifier wraps a BERT-based text classification pipeline with automatic "
         "grid search over hyperparameters. It supports binary and multi-class classification "
         "across multiple languages.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Constructor Parameter", "Default", "Description"],
        [
            ["mdl_run_type",         "—",              "Run mode: TRAIN, PREDICT, etc."],
            ["checkpoint",           "None",           "Pre-trained BERT checkpoint identifier"],
            ["text_column_name",     "None",           "Name of the input text feature column"],
            ["target_column_name",   "None",           "Name of the target label column"],
            ["language",             "ENGLISH",        "Language for the BERT tokeniser"],
        ],
        col_widths=[2.0, 1.0, 3.6],
    )
    doc.add_paragraph()
    make_table(doc,
        ["Method", "Description"],
        [
            ["fit(data, validation_data, validation_data_ratio, random_seed, add_sample_weights)",
             "Fine-tune the BERT model. data can be a file path, (path, label_path) tuple, or DataFrame."],
            ["predict(test_data)",       "Return predicted class labels"],
            ["predict_proba(test_data)", "Return class probability scores"],
        ],
        col_widths=[3.0, 3.6],
    )
    doc.add_paragraph()

    # 4.6 Object detection
    heading(doc, "4.6  Object Detection", 2)
    para(doc,
         "ObjectDetector wraps YOLOv8 (Ultralytics) for bounding-box object detection in images. "
         "Training is handled by ObjectDetectionTrainer.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Component", "Description"],
        [
            ["ObjectDetector(pretrained_model_path)",
             "Load a trained YOLO model from disk"],
            ["detect(input_image_path, output_folder, objects_to_detect, save, save_txt) → List[DetectionInfo]",
             "Run detection on a single image; optionally filter by class name and save annotated output"],
            ["ObjectDetectionTrainer",
             "Trains a YOLO model from labelled image datasets"],
        ],
        col_widths=[2.8, 3.8],
    )
    doc.add_paragraph()

    # 4.7 Object classification
    heading(doc, "4.7  Object Classification", 2)
    para(doc,
         "ObjectClassifier performs image classification using transfer learning from a "
         "pre-trained backbone. Binary and multi-class variants are selected automatically "
         "based on the number of classes in the training directory.",
         size=10)
    doc.add_paragraph()
    make_table(doc,
        ["Constructor Parameter", "Default", "Description"],
        [
            ["train_data_dir",         "—",          "Root directory of training images (one sub-folder per class)"],
            ["validation_data_dir",    "None",       "Validation image directory; if None, split from train_data_dir"],
            ["validation_data_ratio",  "0.2",        "Fraction of training data used for validation when no separate dir is given"],
            ["image_size",             "(150, 150)", "Input image dimensions fed to the model"],
            ["batch_size",             "50",         "Training mini-batch size"],
            ["color_mode",             "RGB",        "Color mode: RGB, GRAYSCALE, etc. (ColorType enum)"],
            ["random_seed",            "42",         "Seed for reproducible train/validation splits"],
        ],
        col_widths=[2.0, 1.0, 3.6],
    )
    doc.add_paragraph()
    para(doc, "Related enumerations:", bold=True, size=10)
    bullet(doc, "PretrainedModelType  — selects the backbone (e.g., VGG, ResNet, EfficientNet)")
    bullet(doc, "OptimizerType        — optimisation algorithm (Adam, SGD, etc.)")
    bullet(doc, "RandomFlipType       — data augmentation flip directions")

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════════
    heading(doc, "Summary — Module Capabilities at a Glance", 1)
    doc.add_paragraph()
    make_table(doc,
        ["Module", "Sub-area", "Key Classes / Entry Points", "Primary Use"],
        [
            ["FL", "DataFrame",       "IDataFrame, DataFrameOperationsFactory",      "Backend-agnostic data access"],
            ["FL", "Logging",         "LogHelper, OrganonFormatter",                 "Structured application logging"],
            ["FL", "Mathematics",     "DqStatisticalFunctions, Interval, SumTriple", "Histogram bucketing, PSI maths"],
            ["FL", "Exceptions",      "KnownException",                              "Typed error handling"],
            ["AFE", "Extraction",     "AFE, BaseRecordReader",                       "Temporal feature engineering"],
            ["AFE", "Operators",      "AfeOperator (13 operators)",                  "Configurable aggregation logic"],
            ["AFE", "Settings",       "AfeAlgorithmSettings, AfeModellingSettings",  "Pipeline configuration"],
            ["IDQ", "Quality tests",  "DqTestType (30 test types)",                  "Data quality monitoring"],
            ["IDQ", "PSI",            "BasePsiSignalControl, DqStatisticalFunctions","Distribution drift detection"],
            ["IDQ", "Executor",       "IDQ",                                         "Top-level monitoring service"],
            ["ML",  "Modelling",      "BaseModeller, BaseClassifier (9 clf, 8 reg)",  "Sklearn-compatible ML estimators"],
            ["ML",  "HPO",            "HPOService (GRID / RANDOM / MODEL_BASED)",    "Hyperparameter optimisation"],
            ["ML",  "Feature select", "RFSelection, LASSO, CFS, Similarity, Sweep",  "Supervised & unsupervised selection"],
            ["ML",  "Feature reduce", "5 reduction strategies",                      "Dimensionality reduction"],
            ["ML",  "Sampling",       "SamplingService",                             "Class balancing & train/test split"],
            ["ML",  "Text",           "TextClassifier (BERT)",                       "Text classification with grid search"],
            ["ML",  "Detection",      "ObjectDetector, ObjectDetectionTrainer",      "YOLO-based object detection"],
            ["ML",  "Classification", "ObjectClassifier",                            "Transfer-learning image classifier"],
        ],
        col_widths=[0.7, 1.3, 2.5, 2.1],
    )

    doc.save(OUTPUT_PATH)
    print(f"Document saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    build()
