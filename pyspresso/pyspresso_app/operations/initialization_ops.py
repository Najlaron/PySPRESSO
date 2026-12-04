from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pandas as pd

from pyspresso_app.config import UPLOADS_BASE_DIR
from pyspresso_app.core.registry import register_operation
from pyspresso_app.core.operation_models import OperationTag, ParameterDef
from pyspresso_app.core.workflow_models import WorkflowState
from pyspresso_app.core.html_reporter import (
    add_text,
    add_table,
    add_figure,
)


@register_operation(
    id="initializer_compound_discoverer",
    label="Initialize Compound Discoverer Dataset",
    description=(
        "Load Compound Discoverer data and batch info, create cpdID, "
        "extract variable metadata and intensity matrix, reorder samples, "
        "and create metadata."
    ),
    citation="",
    category_tags=[OperationTag.IO, OperationTag.INITIALIZATION],
    parameter_schema=[
        ParameterDef(
            name="metadata_group_columns_to_keep",
            type="list_or_str",
            required=True,
            default="Coffee Type",
            label="Metadata group columns",
            help="Metadata columns to keep from batch info, or 'all'.",
            example="e.g.: Diagnosis, Tumour Type",
        ),
        ParameterDef(
            name="data_prefix",
            type="str",
            required=False,
            default="Area:",
            label="Intensity column prefix",
            help="Prefix used to identify intensity columns.",
            example="e.g.: Area:",
        ),
        ParameterDef(
            name="cpdID_from_column",
            type="bool",
            required=False,
            default=False,
            label="Use existing column as cpdID",
            help="If False, cpdID is created from m/z and RT. If True, one existing column is used.",
            example="e.g.: False",
        ),
        ParameterDef(
            name="cpdID_columns",
            type="list",
            required=False,
            default=["m/z", "RT [min]"],
            label="cpdID columns",
            help="Use two columns for m/z+RT mode, or one column if cpdID_from_column=True.",
            example="e.g.: m/z, RT [min]",
        ),
        ParameterDef(
                    name="batch_source",
                    type="str",
                    required=False,
                    default="None",
                    label="Batch source",
                    help=(
                        "None treats all samples as one batch. Enter a column name "
                        "from the batch-information table, for example Batch. "
                        "To extract batch labels from filenames, enter a dictionary "
                        "such as {'column': 'File Name', 'regex': '_Batch_([^_]+)'}. "
                        "The regex must contain exactly one capture group."
                    ),
                    example="Batch",
        ),
        ParameterDef(
            name="datetime_format",
            type="str",
            required=False,
            default="%d/%m/%Y %H:%M:%S",
            label="Datetime format",
            help="Format used to parse Creation Date in batch info. %d = number representing day, %m = number representing month, ... Y= year, H = hour, M = minute, S = second",
            example="e.g.: %d/%m/%Y %H:%M:%S",
        ),
        ParameterDef(
            name="qc_samples_distinguisher",
            type="str",
            required=False,
            default="Quality Control",
            label="Quality Control Samples Name",
            help="Name of the Quality Control samples (in Sample Type column)",
            example="e.g.: Quality Control, QC, ...",
        ),
        ParameterDef(
            name="blank_samples_distinguisher",
            type="str",
            required=False,
            default="Blank",
            label="Blank Samples Name",
            help="Name of the Blank samples (in Sample Type column)",
            example="e.g.: Blank, Blanks, Blank Samples, ...",
        ),
        ParameterDef(
            name="standard_samples_distinguisher",
            type="str",
            required=False,
            default="Standard",
            label="Standard Samples Name",
            help="Name of the Standard samples (in Sample Type column)",
            example="e.g.: Standards, ...",
        ),
        ParameterDef(
            name="dil_distinguisher",
            type="str",
            required=False,
            default="dilQC",
            label="dilution series distinguisher Name",
            help="How the dilution QCs are distinguished in the file names",
            example="e.g.: dilQC, dilutionQC, ...",
        ),
        ParameterDef(
            name="conc_distinguisher",
            type="str",
            required=False,
            default="dilQC_",
            label="dilution series concentration prefix",
            help=(
                "Optional prefix used for automatic concentration extraction from "
                "sample names. Manual dilution_concentrations overrides this."
            ),
            example="e.g.: dilQC_ if you have dilQC_50, etc...",
        ),
        ParameterDef(
            name="dilution_concentrations",
            type="list_or_str",
            required=False,
            default="",
            label="Dilution concentrations",
            help=(
                "Optional manual dilution concentrations. Recommended when file-name "
                "parsing is ambiguous. Use dot decimals with comma separation "
                "(6.25, 12.5, 25) or semicolons with decimal commas "
                "(6,25; 12,5; 25). If empty, concentrations are extracted "
                "automatically from sample names."
            ),
            example="6.25, 12.5, 25, 50, 100",
        ),
    ],
    requires=["files"],
    produces=[
        "data",
        "variable_metadata",
        "batch_info",
        "metadata",
        "batch",
        "QC_samples",
        "blank_samples",
        "dilution_series_samples",
        "dil_concentrations",
        "standard_samples",
        "main_folder",
    ],
)
def initializer_compound_discoverer(
    state: WorkflowState,
    metadata_group_columns_to_keep,
    data_prefix="Area:",
    cpdID_from_column=False,
    cpdID_columns=None,
    batch_source=None,
    datetime_format="%d.%m.%Y %H:%M",
    qc_samples_distinguisher="Quality Control",
    blank_samples_distinguisher="Blank",
    standard_samples_distinguisher="Standard",
    dil_distinguisher="dilQC",
    conc_distinguisher="dilQC_",
    dilution_concentrations="",
):
    if cpdID_columns is None:
        cpdID_columns = ["m/z", "RT [min]"]

    if not hasattr(state, "files") or state.files is None:
        raise ValueError(
            "state.files is missing. Expected {'data': path, 'batch_info': path}."
        )

    data_input_file_name = state.files.get("data")

    if not data_input_file_name:
        raise ValueError("No data file found in state.files['data'].")

    data_input_file_name = UPLOADS_BASE_DIR / data_input_file_name

    batch_info_input_file_name = state.files.get("batch_info")

    if not batch_info_input_file_name:
        raise ValueError("No batch info file found in state.files['batch_info'].")

    batch_info_input_file_name = UPLOADS_BASE_DIR / batch_info_input_file_name

    # Initialize folders first, then report.
    _initializer_folders(state)

    # Load raw Compound Discoverer table.
    _, data_load_info = _loader_data(
        state,
        data_input_file_name=data_input_file_name,
    )

    # Create cpdID.
    if cpdID_from_column:
        if isinstance(cpdID_columns, str):
            cpdID_col = cpdID_columns
        else:
            cpdID_col = cpdID_columns[0]

        _add_cpdID_from_column(
            state,
            cpdID_col=cpdID_col,
        )

    else:
        if isinstance(cpdID_columns, str) or len(cpdID_columns) < 2:
            raise ValueError(
                "When cpdID_from_column=False, cpdID_columns must contain two columns: "
                "[mz_col, rt_col]."
            )

        _add_cpdID(
            state,
            mz_col=cpdID_columns[0],
            rt_col=cpdID_columns[1],
        )

    # Extract variable metadata before reducing data to intensity matrix.
    _extracter_variable_metadata(
        state,
        column_index_ranges=[[10, 15], [18, 23]],
    )

    # Extract intensity matrix.
    _extracter_data(
        state,
        prefix=data_prefix,
    )

    # Load batch info.
    _, batch_info_load_info = _loader_batch_info(
        state,
        batch_info_input_file_name=batch_info_input_file_name,
    )

    # Resolve batch assignments before reordering samples.
    source = batch_source

    if isinstance(source, str):
        source = source.strip()

        if source.lower() in {"", "none"}:
            source = None
        elif source.startswith("{"):
            try:
                source = ast.literal_eval(source)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(
                    "Invalid batch_source dictionary. Example: "
                    "{'column': 'File Name', 'regex': '_Batch_([^_]+)'}"
                ) from exc

    if source is None:
        # Preserve the existing single-batch behavior.
        _batch_by_name_reorder(
            state,
            distinguisher=None,
            datetime_format=datetime_format,
        )

    else:
        pattern = None

        if isinstance(source, str):
            column = source

        elif isinstance(source, dict):
            if set(source) != {"column", "regex"}:
                raise ValueError(
                    "batch_source must contain exactly 'column' and 'regex'."
                )

            column = source["column"]
            expression = source["regex"]

            if not isinstance(expression, str) or not expression.strip():
                raise ValueError("The batch regex must be a nonempty string.")

            try:
                pattern = re.compile(expression)
            except re.error as exc:
                raise ValueError(f"Invalid batch regex: {exc}") from exc

            if pattern.groups != 1:
                raise ValueError(
                    "The batch regex must contain exactly one capture group "
                    "for the batch label."
                )

        else:
            raise ValueError(
                "batch_source must be None, a column name, or a dictionary "
                "containing 'column' and 'regex'."
            )

        if not isinstance(column, str) or not column.strip():
            raise ValueError("The batch source column must be a nonempty string.")

        batch_info = state.batch_info.copy()

        if column not in batch_info.columns:
            raise ValueError(
                f"Batch source column {column!r} was not found. "
                f"Available columns: {batch_info.columns.tolist()!r}"
            )

        values = batch_info[column].astype("string")

        if pattern is None:
            labels = values.str.strip()
        else:
            labels = values.str.extract(pattern, expand=False).str.strip()

        invalid = labels.isna() | labels.eq("").fillna(False)

        if invalid.any():
            examples = batch_info.loc[
                invalid, ["Study File ID", column]
            ].head(5).to_dict("records")

            raise ValueError(
                f"Could not assign a nonempty batch label to "
                f"{int(invalid.sum())} rows using column {column!r}. "
                f"Check missing values"
                f"{' and the regex' if pattern is not None else ''}. "
                f"Example rows: {examples!r}"
            )

        batch_info["Batch"] = labels.astype(str)
        state.batch_info = batch_info

        # An empty distinguisher tells the existing helper to read
        # labels directly from the specified column.
        _batch_by_name_reorder(
            state,
            distinguisher="",
            distinguisher_col="Batch",
            datetime_format=datetime_format,
        )

    # Extract metadata.
    _extracter_metadata(
        state,
        group_columns_to_keep=metadata_group_columns_to_keep,
    )

    # Initialize sample lists for later filters/corrections.
    _initialize_sample_type_lists(
        state,
        qc_samples_distinguisher=qc_samples_distinguisher,
        blank_samples_distinguisher=blank_samples_distinguisher,
        standard_samples_distinguisher=standard_samples_distinguisher,
        dil_distinguisher=dil_distinguisher,
        conc_distinguisher=conc_distinguisher,
        dilution_concentrations=dilution_concentrations,
    )

    # REPORTING ---------------------------------------------------------
    add_text(
        state,
        "Compound Discoverer dataset initialization completed.",
        title="Dataset initialization",
    )

    add_text(state, f"Number of features: {state.data.shape[0]}")

    add_text(state, f"Number of samples: {state.data.shape[1] - 1}")

    return {
        "initialized": True,
        "format": "compound_discoverer",
        "n_features": int(state.data.shape[0]),
        "n_samples": int(state.data.shape[1] - 1),
        "data_load_info": data_load_info,
        "batch_info_load_info": batch_info_load_info,
        "metadata_columns": (
            list(state.metadata.columns) if state.metadata is not None else []
        ),
        "variable_metadata_columns": (
            list(state.variable_metadata.columns)
            if state.variable_metadata is not None
            else []
        ),
        "n_qc_samples": len(state.QC_samples) if state.QC_samples is not None else 0,
        "n_blank_samples": (
            len(state.blank_samples) if state.blank_samples is not None else 0
        ),
        "n_dilution_series_samples": (
            len(state.dilution_series_samples)
            if state.dilution_series_samples is not None
            else 0
        ),
        "dil_concentrations": state.dil_concentrations,
        "n_dil_concentrations": (
            len(state.dil_concentrations) if state.dil_concentrations is not None else 0
        ),
        "n_standard_samples": (
            len(state.standard_samples) if state.standard_samples is not None else 0
        ),
        "report_html_path": getattr(state, "report_html_path", None),
        "report_html_url": getattr(state, "report_html_url", None),
        "report": {
            "title": "Compound Discoverer dataset initialization",
            "summary": [
                "Compound Discoverer dataset initialization completed.",
                f"Number of features: {int(state.data.shape[0])}",
                f"Number of samples: {int(state.data.shape[1] - 1)}",
                f"QC samples detected: {len(state.QC_samples) if state.QC_samples is not None else 0}",
                f"Blank samples detected: {len(state.blank_samples) if state.blank_samples is not None else 0}",
                f"Dilution series samples detected: {len(state.dilution_series_samples) if state.dilution_series_samples is not None else 0}",
                f"Dilution concentrations set: {state.dil_concentrations if state.dil_concentrations is not None else []}",
                f"Standard samples detected: {len(state.standard_samples) if state.standard_samples is not None else 0}",
            ],
            "metrics": {
                "n_features": int(state.data.shape[0]),
                "n_samples": int(state.data.shape[1] - 1),
                "n_qc_samples": (
                    len(state.QC_samples) if state.QC_samples is not None else 0
                ),
                "n_blank_samples": (
                    len(state.blank_samples) if state.blank_samples is not None else 0
                ),
                "n_dilution_series_samples": (
                    len(state.dilution_series_samples)
                    if state.dilution_series_samples is not None
                    else 0
                ),
                "n_dil_concentrations": (
                    len(state.dil_concentrations)
                    if state.dil_concentrations is not None
                    else 0
                ),
                "n_standard_samples": (
                    len(state.standard_samples)
                    if state.standard_samples is not None
                    else 0
                ),
            },
            "artifacts": [
                {
                    "type": "html",
                    "label": "Live HTML report",
                    "path": getattr(state, "report_html_path", None),
                }
            ],
        },
    }



# Initialization helpers

def _initializer_folders(state: WorkflowState):
    """
    Initialize output folders.
    """
    main_folder = getattr(state, "main_folder", None)

    if not main_folder:
        workflow_id = getattr(
            state,
            "workflow_id",
            "workflow",
        )
        main_folder = str(workflow_id)

    main_folder = os.path.normpath(str(main_folder))

    # Add "outputs" only if it is not already present.
    path_parts = os.path.normpath(main_folder).split(os.sep)

    if not os.path.isabs(main_folder) and (not path_parts or path_parts[0] != "outputs"):
        main_folder = os.path.join(
            "outputs",
            main_folder,
        )

    state.main_folder = main_folder

    folders = [
        main_folder,
        os.path.join(
            main_folder,
            "figures",
        ),
        os.path.join(
            main_folder,
            "statistics",
        ),
        os.path.join(
            main_folder,
            "dropped_features",
        ),
        os.path.join(
            main_folder,
            "data_checkpoints",
        ),
        os.path.join(
            main_folder,
            "data_checkpoints",
        ),
        os.path.join(
            main_folder,
            "models",
        ),
    ]

    for folder in folders:
        os.makedirs(
            folder,
            exist_ok=True,
        )

    print(f"Folders initialized in: {main_folder}")

    return main_folder


def _add_cpdID(
    state: WorkflowState,
    mz_col="m/z",
    rt_col="RT [min]",
    round_mz_col=5,
    round_rt_col=3,
):
    data = state.data

    if data is None:
        raise ValueError("No data loaded in state.data.")

    if mz_col not in data.columns:
        raise ValueError(f"Column not found: {mz_col}")

    if rt_col not in data.columns:
        raise ValueError(f"Column not found: {rt_col}")

    mz = pd.to_numeric(data[mz_col], errors="coerce")
    rt = pd.to_numeric(data[rt_col], errors="coerce")

    if mz.isna().any():
        raise ValueError(f"Column {mz_col} contains non-numeric values.")

    if rt.isna().any():
        raise ValueError(f"Column {rt_col} contains non-numeric values.")

    data["cpdID"] = (
        "M"
        + mz.round(round_mz_col).astype(float).astype(str)
        + "-T"
        + rt.round(round_rt_col).astype(float).astype(str)
    )

    duplicate_count = data.groupby("cpdID").cumcount()
    is_duplicate = duplicate_count > 0

    data.loc[is_duplicate, "cpdID"] = (
        data.loc[is_duplicate, "cpdID"]
        + "_"
        + duplicate_count.loc[is_duplicate].astype(str)
    )

    state.data = data

    # REPORTING ---------------------------------------------------------
    print("Compound ID was added to the data.")
    add_text(
        state,
        (
            f"Compound IDs were generated from '{mz_col}' and '{rt_col}'. "
            f"m/z was rounded to {round_mz_col} decimals and retention time "
            f"to {round_rt_col} decimals. "
            f"Duplicate IDs requiring an additional suffix: {int(is_duplicate.sum())}."
        ),
        title="Compound ID generation",
    )

    return state.data


def _add_cpdID_from_column(
    state: WorkflowState,
    cpdID_col,
):
    data = state.data

    if data is None:
        raise ValueError("No data loaded in state.data.")

    if cpdID_col not in data.columns:
        raise ValueError(f"Column not found: {cpdID_col}")

    data["cpdID"] = data[cpdID_col].astype(str).str.replace(";", ",,", regex=False)

    duplicate_count = data.groupby("cpdID").cumcount()
    is_duplicate = duplicate_count > 0

    data.loc[is_duplicate, "cpdID"] = (
        data.loc[is_duplicate, "cpdID"]
        + "_"
        + duplicate_count.loc[is_duplicate].astype(str)
    )

    state.data = data
    # REPORTING ---------------------------------------------------------
    add_text(
        state,
        (
            f"Compound IDs were taken directly from column '{cpdID_col}'. "
            f"Duplicate IDs requiring an additional suffix: {int(is_duplicate.sum())}."
        ),
        title="Compound ID generation",
    )

    return state.data


def _extracter_variable_metadata(
    state: WorkflowState,
    columns_by_name=None,
    column_index_ranges=None,
):
    """
    Extract variable metadata from state.data.
    """
    data = state.data

    if data is None:
        raise ValueError("No data loaded in state.data.")

    if columns_by_name is None:
        columns_by_name = ["cpdID", "Name", "Formula"]

    if column_index_ranges is None:
        column_index_ranges = [[10, 15], [18, 23]]

    missing_columns = [col for col in columns_by_name if col not in data.columns]

    if missing_columns:
        raise ValueError(
            "These variable metadata columns were not found in data: "
            + str(missing_columns)
        )

    variable_metadata = data[columns_by_name].copy()

    for column_index_range in column_index_ranges:
        if isinstance(column_index_range, (list, tuple)):
            if len(column_index_range) != 2:
                raise ValueError(
                    "Column index range must contain exactly two values: "
                    + str(column_index_range)
                )

            start = int(column_index_range[0])
            end = int(column_index_range[1])

            if start < 0 or end > data.shape[1] or start >= end:
                raise ValueError(
                    "Column index range "
                    + str(column_index_range)
                    + " is out of bounds."
                )

            cols_to_add = [
                col
                for col in data.columns[start:end]
                if col not in variable_metadata.columns
            ]

            if cols_to_add:
                variable_metadata = variable_metadata.join(data[cols_to_add])

        else:
            column_index = int(column_index_range)

            if column_index < 0 or column_index >= data.shape[1]:
                raise ValueError(
                    "Column index " + str(column_index) + " is out of bounds."
                )

            col = data.columns[column_index]

            if col not in variable_metadata.columns:
                variable_metadata = variable_metadata.join(data.iloc[:, column_index])

    state.variable_metadata = variable_metadata.reset_index(drop=True)

    # REPORTING ---------------------------------------------------------
    print("Variable metadata was extracted from the data.")
    add_text(
        state,
        (
            f"Variable metadata were extracted for "
            f"{state.variable_metadata.shape[0]} features. "
            f"Columns retained: {state.variable_metadata.columns.tolist()}."
        ),
        title="Variable metadata",
    )
    return state.variable_metadata


def _extracter_data(
    state: WorkflowState,
    prefix="Area:",
):
    """
    Extract intensity matrix from the full loaded data.
    """
    data = state.data

    if data is None:
        raise ValueError("No data loaded in state.data.")

    if "cpdID" not in data.columns:
        raise ValueError("No cpdID column found in state.data.")

    temp_data = data.copy()

    area_columns = [col for col in temp_data.columns if str(col).startswith(prefix)]

    if len(area_columns) == 0:
        raise ValueError("No intensity columns found with prefix: " + str(prefix))

    extracted_data = temp_data[["cpdID"]].join(temp_data[area_columns])
    extracted_data.iloc[:, 1:] = extracted_data.iloc[:, 1:].apply(
        pd.to_numeric,
        errors="coerce",
    )

    extracted_data.fillna(0, inplace=True)

    state.data = extracted_data

    # REPORTING ---------------------------------------------------------
    print(
        "Important columns were kept in the data and rest filtered out. Data matrix was created."
    )
    add_text(
        state,
        (
            f"Intensity columns beginning with '{prefix}' were extracted. "
            f"The resulting data matrix contains {state.data.shape[0]} features "
            f"and {state.data.shape[1] - 1} sample columns. "
            f"Non-numeric or missing intensity values were converted to zero."
        ),
        title="Intensity matrix",
    )

    return state.data


def _batch_by_name_reorder(
    state: WorkflowState,
    distinguisher="Batch",
    distinguisher_col="File Name",
    datetime_col="Creation Date",
    datetime_format="%d.%m.%Y %H:%M",
    sample_id_col="Study File ID",
    sample_type_col="Sample Type",
):
    """
    Reorder data based on batch_info and creation date.
    Also creates batch_info['Batch'] and state.batch.
    """
    data = state.data
    batch_info = state.batch_info

    if data is None:
        raise ValueError("No data loaded in state.data.")

    if batch_info is None:
        raise ValueError("No batch info loaded in state.batch_info.")

    if "cpdID" not in data.columns:
        raise ValueError("Expected cpdID column in state.data.")

    if sample_id_col not in batch_info.columns:
        raise ValueError(f"{sample_id_col} not found in batch_info.")

    if sample_type_col not in batch_info.columns:
        raise ValueError(f"{sample_type_col} not found in batch_info.")

    batch_info = batch_info.copy()
    names = data.columns[1:].to_list()

    if datetime_col is None:
        print(
            "Assuming batch_info has samples in the correct order already, "
            "since no datetime_col is provided."
        )
    else:
        if datetime_col not in batch_info.columns:
            raise ValueError(f"{datetime_col} not found in batch_info.")

        if datetime_format == "order":
            batch_info[datetime_col] = pd.to_numeric(
                batch_info[datetime_col],
                errors="coerce",
            )
        else:
            batch_info[datetime_col] = pd.to_datetime(
                batch_info[datetime_col],
                format=datetime_format,
                errors="raise",
            )

        batch_info = batch_info.sort_values(datetime_col)
        batch_info = batch_info.reset_index(drop=True)

    if distinguisher is None:
        batch_info["Batch"] = ["all_one_batch" for _ in range(len(batch_info.index))]

    else:
        if distinguisher_col not in batch_info.columns:
            raise ValueError(f"{distinguisher_col} not found in batch_info.")

        if distinguisher == "":
            batch_info["Batch"] = batch_info[distinguisher_col].astype(str)
            print("Batch names taken directly from column: " + distinguisher_col)

        else:
            batches_column = []

            for file_name in batch_info[distinguisher_col].tolist():
                split_name = re.split(r"[_|\\]", str(file_name))

                found_batch = None

                for i, part in enumerate(split_name):
                    if part == distinguisher and i + 1 < len(split_name):
                        found_batch = split_name[i + 1]
                        break

                if found_batch is None:
                    found_batch = "unknown_batch"

                batches_column.append(found_batch)

            if len(batches_column) == 0:
                raise ValueError(
                    "No matches found for distinguisher: " + str(distinguisher)
                )

            batch_info["Batch"] = batches_column

    not_found = []
    not_found_indexes = []
    new_data_order = []
    remaining_names = names.copy()

    for i, sample_id in enumerate(batch_info[sample_id_col].tolist()):
        found = False
        sample_id_str = str(sample_id)

        for name in remaining_names:
            name_str = str(name)

            if re.search(rf"\({re.escape(sample_id_str)}\)", name_str):
                found = True
                new_data_order.append(name)
                remaining_names.remove(name)
                break

            if name_str == sample_id_str:
                found = True
                new_data_order.append(name)
                remaining_names.remove(name)
                break

        if not found:
            not_found_indexes.append(i)
            not_found.append([sample_id, batch_info[sample_type_col].tolist()[i]])

    if len(new_data_order) == 0:
        raise ValueError(
            "No sample columns could be matched between data and batch_info. "
            "Check Study File ID and data column names."
        )

    # REPORTING ---------------------------------------------------------
    print("New data order based on batch info:")
    print(new_data_order)
    print("Data reordered based on creation date from batch info.")
    print("Not found: " + str(len(not_found)) + " ; being: " + str(not_found))
    print(
        "Names not identified: "
        + str(len(remaining_names))
        + " ; being: "
        + str(remaining_names)
    )

    data = data[["cpdID"] + new_data_order].copy()

    batch_info = batch_info.drop(batch_info.index[not_found_indexes])
    batch_info = batch_info.reset_index(drop=True)

    state.batch_info = batch_info
    state.data = data
    state.batch = batch_info["Batch"].tolist()

    add_text(
        state,
        (
            f"Samples were matched to the batch information and reordered. "
            f"Successfully matched samples: {len(new_data_order)}. "
            f"Batch-info entries not found in the data: {len(not_found)}. "
            f"Data columns not identified in the batch-info file: {len(remaining_names)}."
        ),
        title="Sample matching and reordering",
    )
    if not_found:
        add_text(
            state,
            f"Batch-info entries not found in the data: {not_found}",
            title="Unmatched batch-info samples",
        )

    if remaining_names:
        add_text(
            state,
            f"Data columns not identified in the batch-info file: {remaining_names}",
            title="Unmatched data columns",
        )
    if distinguisher is None:
        add_text(
            state,
            'All samples were assigned to one batch named "all_one_batch".',
            title="Batch assignment",
        )
    else:
        add_text(
            state,
            (
                f"Batches were identified using '{distinguisher}' "
                f"from column '{distinguisher_col}'. "
                f"Number of batches detected: {len(set(state.batch))}."
            ),
            title="Batch assignment",
        )

    return state.data, state.batch_info


def _extracter_metadata(
    state: WorkflowState,
    group_columns_to_keep,
    always_keep_columns=None,
):
    """
    Extract metadata from batch_info.
    """
    data = state.data
    batch_info = state.batch_info

    if data is None:
        raise ValueError("No data loaded in state.data.")

    if batch_info is None:
        raise ValueError("No batch_info loaded in state.batch_info.")

    if always_keep_columns is None:
        always_keep_columns = [
            "Study File ID",
            "File Name",
            "Creation Date",
            "Sample Type",
            "Polarity",
            "Batch",
        ]

    if isinstance(group_columns_to_keep, str):
        if group_columns_to_keep.strip().lower() == "all":
            columns_to_keep = batch_info.columns.tolist()
        else:
            columns_to_keep = [
                col.strip() for col in group_columns_to_keep.split(",") if col.strip()
            ]
            columns_to_keep = always_keep_columns + columns_to_keep

    else:
        columns_to_keep = always_keep_columns + list(group_columns_to_keep)

    columns_to_keep = list(dict.fromkeys(columns_to_keep))

    missing_columns = [col for col in columns_to_keep if col not in batch_info.columns]

    if missing_columns:
        raise ValueError(
            f"Requested metadata columns not found: {missing_columns!r}. "
            f"Available batch-info columns: {batch_info.columns.tolist()!r}"
        )

    sample_columns = data.drop(columns=["cpdID"]).columns.tolist()

    if len(sample_columns) != len(batch_info):
        raise ValueError(
            "Number of sample columns in data does not match rows in batch_info "
            "after reordering."
        )

    metadata = batch_info[columns_to_keep].copy()
    metadata["Sample File"] = sample_columns

    state.metadata = metadata

    # REPORTING ---------------------------------------------------------
    print(
        f"Metadata matrix was created from batch_info by choosing columns: {str(columns_to_keep)}."
    )
    add_text(
        state,
        (
            f"Sample metadata matrix created for {state.metadata.shape[0]} samples. "
            f"Metadata columns retained: {state.metadata.columns.tolist()}."
        ),
        title="Sample metadata",
    )

    return state.metadata


def _clean_loaded_table(df):
    """
    Basic cleanup after loading a table.
    """
    df = df.copy()

    # Drop fully empty rows and columns.
    df = df.dropna(axis=0, how="all")
    df = df.dropna(axis=1, how="all")

    # Remove unnamed all-empty columns if they sneak in.
    df.columns = [str(col).strip() for col in df.columns]

    return df.reset_index(drop=True)


def _looks_like_valid_table(df, min_columns=2, min_rows=1):
    """
    Very simple sanity check to avoid accepting wrongly parsed CSV files.
    """
    if df is None:
        return False

    if df.shape[0] < min_rows:
        return False

    if df.shape[1] < min_columns:
        return False

    return True


def _read_excel_auto(path, min_columns=2):
    """
    Read an Excel file.

    If there are multiple sheets, choose the first sheet that looks like a real table.
    """
    try:
        excel_file = pd.ExcelFile(path)
    except Exception as exc:
        raise ValueError(f"Could not open Excel file: {path}. Error: {exc}")

    errors = []

    for sheet_name in excel_file.sheet_names:
        try:
            df = pd.read_excel(path, sheet_name=sheet_name)
            df = _clean_loaded_table(df)

            if _looks_like_valid_table(df, min_columns=min_columns):
                info = {
                    "file_type": "excel",
                    "sheet_name": sheet_name,
                    "separator": None,
                    "encoding": None,
                }

                return df, info

            errors.append(
                f"Sheet {sheet_name!r} did not look like a valid table: shape={df.shape}"
            )

        except Exception as exc:
            errors.append(f"Sheet {sheet_name!r} failed: {exc}")

    raise ValueError(
        "Could not find a usable sheet in Excel file: "
        + str(path)
        + ". Attempts: "
        + str(errors)
    )


def _read_text_table_auto(path, min_columns=2):
    """
    Read CSV/TXT/TSV-like files by trying common encodings and separators.

    First tries pandas automatic separator inference.
    Then falls back to common separators.
    """
    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp1250",
        "cp1252",
        "latin1",
    ]

    separators = [
        None,  # pandas tries to infer separator with engine="python"
        ";",
        ",",
        "\t",
        "|",
    ]

    errors = []

    for encoding in encodings:
        for separator in separators:
            try:
                if separator is None:
                    df = pd.read_csv(
                        path,
                        sep=None,
                        engine="python",
                        encoding=encoding,
                    )
                else:
                    df = pd.read_csv(
                        path,
                        sep=separator,
                        encoding=encoding,
                    )

                df = _clean_loaded_table(df)

                if _looks_like_valid_table(df, min_columns=min_columns):
                    info = {
                        "file_type": "text",
                        "sheet_name": None,
                        "separator": "auto" if separator is None else separator,
                        "encoding": encoding,
                    }

                    return df, info

                errors.append(
                    f"encoding={encoding}, separator={separator!r} produced shape={df.shape}"
                )

            except Exception as exc:
                errors.append(
                    f"encoding={encoding}, separator={separator!r} failed: {exc}"
                )

    raise ValueError(
        "Could not load text table: "
        + str(path)
        + ". Tried common encodings and separators. First errors: "
        + str(errors[:10])
    )


def _load_table_auto(file_path, min_columns=2):
    """
    Load CSV/TXT/TSV/XLSX/XLSM/XLS table automatically.

    Returns
    -------
    df : pandas.DataFrame
    info : dict
        Information about detected file type, sheet, separator, and encoding.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    excel_suffixes = {
        ".xlsx",
        ".xlsm",
        ".xltx",
        ".xltm",
        ".xls",
    }

    text_suffixes = {
        ".csv",
        ".txt",
        ".tsv",
    }

    if suffix in excel_suffixes:
        return _read_excel_auto(path, min_columns=min_columns)

    if suffix in text_suffixes:
        return _read_text_table_auto(path, min_columns=min_columns)

    # Unknown extension: try text first, then Excel.
    try:
        return _read_text_table_auto(path, min_columns=min_columns)
    except Exception:
        return _read_excel_auto(path, min_columns=min_columns)


def _loader_data(state: WorkflowState, data_input_file_name):

    data, load_info = _load_table_auto(
        data_input_file_name,
        min_columns=2,
    )

    state.data = data

    # REPORTING ---------------------------------------------------------
    print("(Compound Discoverer) Data loaded.")
    print("Load info:", load_info)

    add_text(
        state,
        (
            f"Raw data table loaded successfully. "
            f"Rows: {state.data.shape[0]}. "
            f"Columns: {state.data.shape[1]}. "
            f"Detected file type: {load_info.get('file_type')}. "
            f"Sheet: {load_info.get('sheet_name')}. "
            f"Separator: {load_info.get('separator')}. "
            f"Encoding: {load_info.get('encoding')}."
        ),
        title="Data loading",
    )

    return state.data, load_info


def _loader_batch_info(state: WorkflowState, batch_info_input_file_name):

    batch_info, load_info = _load_table_auto(
        batch_info_input_file_name,
        min_columns=2,
    )

    state.batch_info = batch_info

    # REPORTING ---------------------------------------------------------
    print("Batch info loaded.")
    print("Load info:", load_info)
    add_text(
        state,
        (
            f"Batch information loaded successfully. "
            f"Rows: {state.batch_info.shape[0]}. "
            f"Columns: {state.batch_info.shape[1]}. "
            f"Detected file type: {load_info.get('file_type')}. "
            f"Sheet: {load_info.get('sheet_name')}. "
            f"Separator: {load_info.get('separator')}. "
            f"Encoding: {load_info.get('encoding')}."
        ),
        title="Batch information loading",
    )

    return state.batch_info, load_info


def _is_empty_dilution_concentrations(value):
    if value is None:
        return True

    if value is False:
        return True

    if isinstance(value, str) and value.strip() == "":
        return True

    if isinstance(value, (list, tuple)) and len(value) == 0:
        return True

    return False


def _parse_dilution_concentrations(value):
    """
    Parse manual dilution concentrations from GUI/backend input.

    Accepted examples:
        [6.25, 12.5, 25, 50, 100]
        "6.25, 12.5, 25, 50, 100"
        "6,25; 12,5; 25; 50; 100"
        "6,25 12,5 25 50 100"

    Decimal-comma values should be separated by semicolons or spaces. A string
    like "6,25,12,5" is ambiguous and is rejected with a helpful message.
    """
    if _is_empty_dilution_concentrations(value):
        return None

    raw = value

    if isinstance(value, str):
        text = value.strip()

        if text.startswith("[") and text.endswith("]"):
            try:
                raw = ast.literal_eval(text)
            except Exception as exc:
                raise ValueError(
                    "Could not parse dilution_concentrations. Use for example: "
                    "6.25, 12.5, 25 or [6.25, 12.5, 25]."
                ) from exc
        elif ";" in text:
            raw = [part.strip() for part in text.split(";") if part.strip()]
        elif re.search(r"\d,\d", text) and "," in text and "." not in text:
            # Decimal-comma values may be separated by whitespace, e.g.
            # "6,25 12,5 25". If there is no whitespace, the input is
            # ambiguous and should be fixed by the user.
            parts = [part.strip() for part in re.split(r"\s+", text) if part.strip()]
            if len(parts) <= 1:
                raise ValueError(
                    "Ambiguous dilution_concentrations with decimal commas. "
                    "Use semicolons as separators, e.g. 6,25; 12,5; 25, "
                    "or use dot decimals, e.g. 6.25, 12.5, 25."
                )
            raw = parts
        else:
            raw = [part.strip() for part in text.split(",") if part.strip()]

    if not isinstance(raw, (list, tuple)):
        raw = [raw]

    concentrations = []

    for item in raw:
        if item is None or item == "":
            continue

        try:
            concentrations.append(float(str(item).strip().replace(",", ".")))
        except ValueError as exc:
            raise ValueError(
                "All dilution_concentrations values must be numeric. "
                f"Could not parse value: {item!r}."
            ) from exc

    if len(concentrations) == 0:
        return None

    return concentrations


def _initialize_sample_type_lists(
    state: WorkflowState,
    qc_samples_distinguisher="Quality Control",
    blank_samples_distinguisher="Blank",
    standard_samples_distinguisher="Standard",
    dil_distinguisher="dilQC",
    conc_distinguisher="dilQC_",
    dilution_concentrations=None,
):
    """
    Initialize sample lists used by filters and corrections.

    QC, blank, and standard samples are identified from metadata['Sample Type'].
    Dilution-series samples are identified from metadata['Sample File'] names.
    Dilution concentrations can be supplied manually. Otherwise, they are extracted from sample names using conc_distinguisher.
    """
    metadata = state.metadata

    if metadata is None:
        raise ValueError("No metadata found in state.metadata.")

    if "Sample Type" not in metadata.columns:
        raise ValueError("metadata must contain 'Sample Type' column.")

    if "Sample File" not in metadata.columns:
        raise ValueError("metadata must contain 'Sample File' column.")

    sample_type = metadata["Sample Type"].astype(str)
    sample_file = metadata["Sample File"].astype(str)

    # QC samples
    state.QC_samples = metadata.loc[
        sample_type == qc_samples_distinguisher,
        "Sample File",
    ].tolist()

    # Blank samples
    state.blank_samples = metadata.loc[
        sample_type == blank_samples_distinguisher,
        "Sample File",
    ].tolist()

    # Standard samples
    state.standard_samples = metadata.loc[
        sample_type == standard_samples_distinguisher,
        "Sample File",
    ].tolist()

    # Dilution-series samples by name
    concentration_source = (
        "manual"
        if not _is_empty_dilution_concentrations(dilution_concentrations)
        else "auto_from_sample_names"
    )
    manual_dil_concentrations = _parse_dilution_concentrations(dilution_concentrations)

    if dil_distinguisher is None or dil_distinguisher == "":
        state.dilution_series_samples = []
        state.dil_concentrations = manual_dil_concentrations or []
    else:
        dilution_mask = sample_file.str.contains(
            str(dil_distinguisher),
            case=False,
            na=False,
            regex=False,
        )

        state.dilution_series_samples = metadata.loc[
            dilution_mask,
            "Sample File",
        ].tolist()

        if manual_dil_concentrations is not None:
            state.dil_concentrations = manual_dil_concentrations
            concentration_source = "manual"
        else:
            # Extract the concentration/order value following conc_distinguisher.
            # Example: "sample_dilQC_0.25" with conc_distinguisher="dilQC_".
            # Use manual concentrations when sample names are ambiguous.
            auto_dil_concentrations = []

            for name in state.dilution_series_samples:
                match = re.search(
                    re.escape(str(conc_distinguisher)) + r"([0-9]+(?:[.,][0-9]+)?)",
                    str(name),
                )

                if match:
                    value = match.group(1).replace(",", ".")

                    try:
                        auto_dil_concentrations.append(float(value))
                    except ValueError:
                        auto_dil_concentrations.append(None)
                else:
                    auto_dil_concentrations.append(None)

            state.dil_concentrations = auto_dil_concentrations
            concentration_source = "auto_from_sample_names"

    if len(state.dilution_series_samples) > 0 and state.dil_concentrations is None:
        state.dil_concentrations = []

    # REPORTING ---------------------------------------------------------
    add_text(
        state,
        (
            f"QC samples detected: {len(state.QC_samples)}. "
            f"Blank samples detected: {len(state.blank_samples)}. "
            f"Dilution-series samples detected: {len(state.dilution_series_samples)}. "
            f"Standard samples detected: {len(state.standard_samples)}."
        ),
        title="Detected sample types",
    )
    add_text(
        state,
        (
            f"Dilution-series identifier: '{dil_distinguisher}'. "
            f"Dilution concentration source: {concentration_source}. "
            f"Dilution concentrations: {state.dil_concentrations}."
        ),
        title="Dilution series",
    )
    add_text(
        state,
        (
            f"QC samples: {state.QC_samples}\n"
            f"Blank samples: {state.blank_samples}\n"
            f"Dilution-series samples: {state.dilution_series_samples}\n"
            f"Standard samples: {state.standard_samples}"
        ),
        title="Detected sample lists",
        preformatted=True,
    )
    if len(state.dilution_series_samples) > 0 and state.dil_concentrations:
        n_dil = len(state.dilution_series_samples)
        n_conc = len(state.dil_concentrations)

        if n_conc != n_dil and n_dil % n_conc != 0:
            add_text(
                state,
                (
                    f"Warning: {n_conc} dilution concentration values were found for "
                    f"{n_dil} dilution-series samples. The concentration count is neither "
                    f"equal to the sample count nor an even divisor of it. "
                    f"Check the dilution-series definition and number_of_series setting."
                ),
                title="Dilution-series warning",
            )
    print("Sample type lists initialized.")
    print(f"QC samples: {len(state.QC_samples)}")
    print(f"Blank samples: {len(state.blank_samples)}")
    print(f"Dilution-series samples: {len(state.dilution_series_samples)}")
    print(f"Dilution concentrations: {state.dil_concentrations}")
    print(f"Dilution concentrations source: {concentration_source}")
    print(f"Standard samples: {len(state.standard_samples)}")

    return {
        "QC_samples": state.QC_samples,
        "blank_samples": state.blank_samples,
        "dilution_series_samples": state.dilution_series_samples,
        "dil_concentrations": state.dil_concentrations,
        "dil_concentrations_source": concentration_source,
        "standard_samples": state.standard_samples,
    }

### -------------------------------------------------------------------------
### SciexOS initializer and helpers

def _sciexos_dqc_column(
    samples,
    selector,
    label,
    source_data=None,
    sample_codes=None,
    sample_mask=None,
):
    """Read a selected export column, aligned by sample group code."""
    table = samples if source_data is None else source_data
    columns = _resolve_sciexos_columns(table, selector)

    if len(columns) != 1:
        raise ValueError(f"Select exactly one column for {label}.")

    column = columns[0]

    if source_data is None:
        return samples[column]

    if sample_codes is None:
        raise ValueError("Source sample group codes are required.")

    selected = (
        samples.index
        if sample_mask is None
        else samples.index[sample_mask]
    )

    rows = sample_codes.isin(selected)

    values = _aggregate_sciexos_metadata(
        source_data.loc[rows],
        sample_codes.loc[rows],
        [column],
        aggregation="strict",
    )

    return values[column].reindex(samples.index)

def _sciexos_dqc_sample_id(samples, value):
    """Resolve a matrix ID or an unambiguous displayed sample name."""
    value = str(value)

    ids = samples["Study File ID"].astype(str)

    if ids.eq(value).any():
        return value

    matches = samples.loc[
        samples["Sample Name"].astype(str).eq(value),
        "Study File ID",
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Sample {value!r} matches {len(matches)} samples. "
            "Use its Study File ID when names repeat."
        )

    return str(matches.iloc[0])

def _sciexos_dqc_level(value, sample):
    """Validate a level without imposing units or positivity."""
    try:
        number = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid dQC level for {sample}: {value!r}."
        ) from exc

    if not float("-inf") < number < float("inf"):
        raise ValueError(
            f"dQC level for {sample} must be finite: {value!r}."
        )

    return number

def _resolve_sciexos_columns(data, columns=None, index_ranges=None):
    """Resolve source names, zero-based indexes, and [start, stop) ranges."""

    def as_list(value):
        if value is None or (
            isinstance(value, str) and not value.strip()
        ):
            return []

        if isinstance(value, str):
            if value in data.columns:
                return [value]

            value = value.strip()

            if value.startswith("["):
                value = ast.literal_eval(value)
            else:
                value = [
                    part.strip()
                    for part in value.split(",")
                ]

        return (
            list(value)
            if isinstance(value, (list, tuple))
            else [value]
        )

    if (
        isinstance(columns, str)
        and columns.strip().lower() == "all"
    ):
        selected = list(data.columns)

    else:
        selected = []

        for item in as_list(columns):
            if isinstance(item, str) and item in data.columns:
                selected.append(item)
                continue

            if (
                isinstance(item, str)
                and re.fullmatch(r"-?\d+", item)
            ):
                item = int(item)

            if isinstance(item, int) and not isinstance(item, bool):
                if not -len(data.columns) <= item < len(data.columns):
                    raise ValueError(
                        f"Column index out of bounds: {item}"
                    )

                selected.append(data.columns[item])

            else:
                raise ValueError(
                    f"Selected column not found: {item!r}"
                )

    for bounds in as_list(index_ranges):
        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
        ):
            raise ValueError(
                "Column ranges must be [start, stop] pairs."
            )

        start, stop = bounds

        if (
            not isinstance(start, int)
            or not isinstance(stop, int)
            or not 0 <= start <= stop <= len(data.columns)
        ):
            raise ValueError(
                f"Invalid column range: {bounds!r}"
            )

        selected.extend(data.columns[start:stop])

    return list(dict.fromkeys(selected))

def _load_sciexos_table(
    path,
    sheet_name=0,
    separator="",
    encoding="utf-8-sig",
):
    """Read without dropping empty columns, preserving source indexes."""
    path = Path(path)

    if path.suffix.lower() in {
        ".xlsx", ".xls", ".xlsm", ".xltx", ".xltm"
    }:
        if (
            isinstance(sheet_name, str)
            and sheet_name.isdigit()
        ):
            sheet_name = int(sheet_name)

        data = pd.read_excel(
            path,
            sheet_name=sheet_name,
            keep_default_na=False,
        )

        info = {
            "file_type": "excel",
            "sheet": sheet_name,
        }

    else:
        sep = (
            None
            if separator in {None, "", "auto"}
            else separator
        )

        data = pd.read_csv(
            path,
            sep=sep,
            engine="python",
            encoding=encoding or "utf-8-sig",
            keep_default_na=False,
        )

        info = {
            "file_type": "text",
            "separator": sep,
            "encoding": encoding,
        }

    if data.empty:
        raise ValueError(
            "The selected table contains no records."
        )

    return data.reset_index(drop=True), info

def _sciexos_numeric(series, label):
    """Validate a selected numeric field; its name is unrestricted."""
    missing = (
        series.isna()
        | series.astype(str).str.fullmatch(
            r"\s*(?:N/A|NA|nan)?\s*",
            na=False,
        )
    )

    cleaned = series.mask(missing)
    numeric = pd.to_numeric(cleaned, errors="coerce")

    bad = cleaned.notna() & numeric.isna()

    if bad.any():
        examples = (
            cleaned.loc[bad]
            .astype(str)
            .unique()[:5]
            .tolist()
        )

        raise ValueError(
            f"Selected numeric column {label!r} "
            f"contains nonnumeric values: {examples}"
        )

    if numeric.isin(
        [float("inf"), -float("inf")]
    ).any():
        raise ValueError(
            f"Selected numeric column {label!r} "
            "contains infinite values."
        )

    return numeric

def _prepare_sciexos_table(
    raw,
    sample_id_columns,
    feature_id_columns,
    measurement_column,
    invalid_feature_policy="drop",
):
    """Validate chosen identities and retain sample-only records."""
    sample_ids = _resolve_sciexos_columns(
        raw,
        sample_id_columns,
    )

    feature_ids = _resolve_sciexos_columns(
        raw,
        feature_id_columns,
    )

    measurements = _resolve_sciexos_columns(
        raw,
        measurement_column,
    )

    if (
        not sample_ids
        or not feature_ids
        or len(measurements) != 1
    ):
        raise ValueError(
            "Select sample identity columns, feature identity "
            "columns, and one measurement column."
        )

    data = raw.copy()

    def missing(frame):
        return (
            frame.isna()
            | frame.apply(
                lambda series: (
                    series.astype(str)
                    .str.strip()
                    .eq("")
                )
            )
        )

    if missing(data[sample_ids]).any(axis=1).any():
        raise ValueError(
            "Some records lack values in the selected "
            "sample identity columns."
        )

    valid = ~missing(data[feature_ids]).any(axis=1)

    if invalid_feature_policy not in {"drop", "error"}:
        raise ValueError(
            "invalid_feature_policy must be 'drop' or 'error'."
        )

    if (
        not valid.all()
        and invalid_feature_policy == "error"
    ):
        raise ValueError(
            f"{int((~valid).sum())} records lack "
            "selected feature identity values."
        )

    if not valid.any():
        raise ValueError(
            "No records have a complete selected feature identity."
        )

    measurement = measurements[0]

    data[measurement] = _sciexos_numeric(
        data[measurement],
        measurement,
    )

    return data, valid, {
        "excluded_feature_records": int((~valid).sum()),
        "negative_measurements": int(
            data.loc[valid, measurement].lt(0).sum()
        ),
    }

def _aggregate_sciexos_metadata(
    data,
    codes,
    columns,
    aggregation="unique",
):
    """Reduce selected annotations using an explicit aggregation rule."""
    if (
        isinstance(aggregation, str)
        and aggregation.strip().startswith("{")
    ):
        aggregation = ast.literal_eval(aggregation)

    result = pd.DataFrame(
        index=pd.Index(pd.unique(codes))
    )

    for col in columns:
        rule = (
            aggregation.get(col, "unique")
            if isinstance(aggregation, dict)
            else aggregation
        )

        series = data[col].where(
            data[col].notna()
            & ~data[col].astype(str).str.strip().eq(""),
            None,
        )

        groups = series.groupby(codes, sort=False)

        if rule in {"strict", "unique"}:
            values = groups.agg(
                lambda series: list(
                    pd.unique(series.dropna())
                )
            )

            if (
                rule == "strict"
                and values.map(len).gt(1).any()
            ):
                raise ValueError(
                    f"Selected metadata column {col!r} "
                    "varies within one identity; choose "
                    "another column or aggregation."
                )

            result[col] = values.map(
                lambda values: (
                    values[0]
                    if len(values) == 1
                    else (values if values else None)
                )
            )

        elif rule in {"mean", "median"}:
            numeric = _sciexos_numeric(series, col)

            result[col] = getattr(
                numeric.groupby(codes, sort=False),
                rule,
            )()

        else:
            result[col] = groups.agg(rule)

    return result

def _build_sciexos_sample_map(
    data,
    sample_id_columns,
    metadata_columns=None,
    metadata_index_ranges=None,
    sample_name_column="",
    sample_type_column="",
    order_columns=None,
    order_type="numeric",
    datetime_format="",
    ascending=True,
    batch_column="",
    aggregation="strict",
):
    """Select sample fields and sort by arbitrary source columns."""
    ids = _resolve_sciexos_columns(
        data,
        sample_id_columns,
    )

    selected = _resolve_sciexos_columns(
        data,
        metadata_columns,
        metadata_index_ranges,
    )

    order = _resolve_sciexos_columns(
        data,
        order_columns,
    )

    def one(selector):
        cols = _resolve_sciexos_columns(data, selector)

        if len(cols) > 1:
            raise ValueError(
                f"Select one column for {selector!r}."
            )

        return cols[0] if cols else None

    name, kind, batch = map(
        one,
        [
            sample_name_column,
            sample_type_column,
            batch_column,
        ],
    )

    keep = list(dict.fromkeys(
        ids
        + selected
        + order
        + [
            col for col in [name, kind, batch]
            if col is not None
        ]
    ))

    codes = data.groupby(
        ids,
        sort=False,
        dropna=False,
    ).ngroup()

    samples = _aggregate_sciexos_metadata(
        data,
        codes,
        ids,
        "strict",
    ).join(
        _aggregate_sciexos_metadata(
            data,
            codes,
            [col for col in keep if col not in ids],
            aggregation,
        )
    )

    if order:
        sort_values = samples[order].copy()

        for col in order:
            if order_type == "numeric":
                sort_values[col] = _sciexos_numeric(
                    sort_values[col],
                    col,
                )

            elif order_type == "datetime":
                sort_values[col] = pd.to_datetime(
                    sort_values[col],
                    format=datetime_format or "mixed",
                    errors="raise",
                )

            elif order_type == "text":
                sort_values[col] = (
                    sort_values[col].astype("string")
                )

            else:
                raise ValueError(
                    "order_type must be 'numeric', "
                    "'datetime', or 'text'."
                )

        samples = samples.loc[
            sort_values.sort_values(
                order,
                ascending=ascending,
                kind="stable",
            ).index
        ]

    aliases = {
        "Study File ID": [
            f"SCX_SAMPLE_{int(i) + 1:04d}"
            for i in samples.index
        ],
        "Sample Name": (
            samples[name].tolist()
            if name is not None
            else [str(i) for i in samples.index]
        ),
        "Sample Type": (
            samples[kind].fillna("Unknown").tolist()
            if kind is not None
            else ["Unknown"] * len(samples)
        ),
        "Batch": (
            samples[batch].tolist()
            if batch is not None
            else ["all_one_batch"] * len(samples)
        ),
        "Injection Order": list(
            range(1, len(samples) + 1)
        ),
        "Original Sample Type": (
            samples[kind].fillna("Unknown").tolist()
            if kind is not None
            else ["Unknown"] * len(samples)
        ),
        "Sample File": [
            f"SCX_SAMPLE_{int(i) + 1:04d}"
            for i in samples.index
        ],
    }

    for col, values in aliases.items():
        if col in samples:
            original = samples.pop(col)
            preserved = f"Source: {col}"

            while preserved in samples:
                preserved = "Source: " + preserved

            samples[preserved] = original

        samples[col] = values

    return samples, codes

def _build_sciexos_feature_map(
    data,
    feature_id_columns,
    metadata_columns=None,
    metadata_index_ranges=None,
    feature_name_column="",
    mz_column="",
    rt_column="",
    aggregation="unique",
):
    """Build feature identities and selected annotations."""
    ids = _resolve_sciexos_columns(
        data,
        feature_id_columns,
    )

    selected = _resolve_sciexos_columns(
        data,
        metadata_columns,
        metadata_index_ranges,
    )

    def one(selector):
        cols = _resolve_sciexos_columns(data, selector)

        if len(cols) > 1:
            raise ValueError(
                f"Select one column for {selector!r}."
            )

        return cols[0] if cols else None

    name, mz, rt = map(
        one,
        [
            feature_name_column,
            mz_column,
            rt_column,
        ],
    )

    keep = list(dict.fromkeys(
        ids
        + selected
        + [
            col for col in [name, mz, rt]
            if col is not None
        ]
    ))

    codes = data.groupby(
        ids,
        sort=False,
        dropna=False,
    ).ngroup()

    features = _aggregate_sciexos_metadata(
        data,
        codes,
        ids,
        "strict",
    ).join(
        _aggregate_sciexos_metadata(
            data,
            codes,
            [col for col in keep if col not in ids],
            aggregation,
        )
    )

    aliases = {
        "cpdID": [
            f"SCX_FEATURE_{int(i) + 1:05d}"
            for i in features.index
        ],
    }

    if name is not None:
        aliases["Name"] = features[name].tolist()

    summaries = {}

    for source, target in [
        (mz, "m/z"),
        (rt, "RT [min]"),
    ]:
        if source is None:
            continue

        numeric = _sciexos_numeric(
            data[source],
            source,
        )

        groups = numeric.groupby(codes, sort=False)

        aliases[target] = (
            groups.median()
            .reindex(features.index)
            .tolist()
        )

        summaries[target] = {
            "source_column": source,
            "aggregation": "median",
            "varying_features": int(
                groups.nunique().gt(1).sum()
            ),
        }

    for col, values in aliases.items():
        if col in features:
            original = features.pop(col)
            preserved = f"Source: {col}"

            while preserved in features:
                preserved = "Source: " + preserved

            features[preserved] = original

        features[col] = values

    features = features[
        ["cpdID"]
        + [col for col in features if col != "cpdID"]
    ]

    return features, codes, summaries

def _pivot_sciexos_data(
    data,
    sample_codes,
    feature_codes,
    samples,
    features,
    measurement_column,
    missing_value_policy="zero",
):
    """Build the matrix from identity maps and a selected value column."""
    measurement = _resolve_sciexos_columns(
        data,
        measurement_column,
    )

    if len(measurement) != 1:
        raise ValueError(
            "Select exactly one measurement column."
        )

    long = pd.DataFrame({
        "sample": (
            sample_codes.loc[data.index]
            .map(samples["Study File ID"])
        ),
        "feature": feature_codes.map(
            features["cpdID"]
        ),
        "value": data[measurement[0]],
    })

    if long[["sample", "feature"]].isna().any().any():
        raise ValueError(
            "Identity maps do not cover all selected "
            "measurement records."
        )

    if long.duplicated(["sample", "feature"]).any():
        raise ValueError(
            "Selected identity columns produce multiple records "
            "for one sample-feature pair. Choose identity "
            "columns that distinguish them."
        )

    matrix = long.pivot(
        index="feature",
        columns="sample",
        values="value",
    )

    matrix = matrix.reindex(
        index=features["cpdID"],
        columns=samples["Study File ID"],
    )

    info = {
        "absent_pairs": int(matrix.size - len(long)),
        "missing_values": int(
            matrix.isna().sum().sum()
        ),
    }

    if missing_value_policy == "zero":
        matrix = matrix.fillna(0.0)

    elif missing_value_policy != "nan":
        raise ValueError(
            "missing_value_policy must be 'zero' or 'nan'."
        )

    matrix = (
        matrix.astype(float)
        .rename_axis(index="cpdID", columns=None)
        .reset_index()
    )

    return matrix, info

def _sciexos_setting(value):
    """Parse structured settings typed into the existing parameter form."""
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "none", "null"}:
            return None
        if text.startswith(("{", "[")):
            try:
                return ast.literal_eval(text)
            except (SyntaxError, ValueError) as exc:
                if text.startswith("["):
                    return value
                raise ValueError(
                    "Invalid setting: use a Python dictionary/list literal "
                    "with quoted column names."
                ) from exc
    return value


def _sciexos_options(value, defaults, label):
    """Merge a small group of related settings with its defaults."""
    value = _sciexos_setting(value)
    if value is None:
        return dict(defaults)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a dictionary or None.")
    unknown = set(value) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown {label} options: {sorted(unknown)}.")
    return {**defaults, **value}


def _sciexos_metadata_selection(data, selection, aggregation):
    """Accept names/indexes directly, or columns/ranges/aggregation together."""
    selection = _sciexos_setting(selection)
    if isinstance(selection, dict):
        options = _sciexos_options(
            selection,
            {"columns": [], "ranges": [], "aggregation": aggregation},
            "metadata selection",
        )
        columns = _resolve_sciexos_columns(
            data, options["columns"], options["ranges"],
        )
        return columns, options["aggregation"]
    return _resolve_sciexos_columns(data, selection), aggregation


def _sciexos_order_options(data, sample_codes, order_by):
    """Use a column/list directly, with optional explicit sorting settings."""
    order_by = _sciexos_setting(order_by)
    options = {"columns": order_by, "type": "auto", "format": "", "ascending": True}
    if isinstance(order_by, dict):
        options = _sciexos_options(
            order_by,
            {"columns": [], "type": "auto", "format": "", "ascending": True},
            "ordering",
        )
    columns = _resolve_sciexos_columns(data, options["columns"])
    kind = options["type"]
    if kind not in {"auto", "numeric", "datetime", "text"}:
        raise ValueError("Ordering type must be auto, numeric, datetime, or text.")
    if not isinstance(options["ascending"], bool):
        raise ValueError("Ordering ascending must be True or False.")
    if kind == "auto":
        values = _aggregate_sciexos_metadata(
            data, sample_codes, columns, "strict",
        )
        populated = [
            values[column].dropna().loc[
                lambda series: ~series.astype(str).str.strip().eq("")
            ]
            for column in columns
        ]
        if populated and all(
            len(series) and pd.to_numeric(series, errors="coerce").notna().all()
            for series in populated
        ):
            kind = "numeric"
        elif populated and all(
            len(series) and pd.to_datetime(
                series, format=options["format"] or "mixed", errors="coerce",
            ).notna().all()
            for series in populated
        ):
            kind = "datetime"
        else:
            kind = "text"
    return columns, kind, options["format"], options["ascending"]


def _sciexos_sample_selection(samples, selection, source_data, sample_codes):
    """Select by name regex, explicit names/IDs, or a source column rule."""
    selection = _sciexos_setting(selection)
    if selection is None:
        return pd.Series(False, index=samples.index)
    if isinstance(selection, str):
        pattern = re.compile(selection, re.I)
        return samples["Sample Name"].fillna("").astype(str).map(
            lambda value: bool(pattern.search(value))
        )
    if isinstance(selection, (list, tuple)):
        selected = {_sciexos_dqc_sample_id(samples, value) for value in selection}
        return samples["Study File ID"].astype(str).isin(selected)
    if isinstance(selection, dict):
        if "column" not in selection:
            raise ValueError("A column-based sample rule needs a column selector.")
        has_values = "values" in selection
        has_regex = "regex" in selection
        if has_values == has_regex:
            raise ValueError("A column-based sample rule needs values or regex.")
        unknown = set(selection) - {"column", "values", "regex"}
        if unknown:
            raise ValueError(f"Unknown sample-rule options: {sorted(unknown)}.")
        values = _sciexos_dqc_column(
            samples, selection["column"], "sample selection", source_data,
            sample_codes,
        )
        if has_regex:
            pattern = re.compile(selection["regex"], re.I)
            return values.fillna("").astype(str).map(
                lambda value: bool(pattern.search(value))
            )
        allowed = _sciexos_setting(selection["values"])
        allowed = allowed if isinstance(allowed, (list, tuple)) else [allowed]
        normalized = {str(value).strip().casefold() for value in allowed}
        return values.map(
            lambda value: str(value).strip().casefold() if pd.notna(value) else None
        ).isin(normalized)
    raise ValueError("Sample selection must be a regex, sample list, column rule, or None.")


def _sciexos_series_levels(samples, mask, specification, source_data, sample_codes):
    """Read dQC levels from a column, captured name text, list, or ID mapping."""
    specification = _sciexos_setting(specification)
    indices = samples.index[mask]
    if not len(indices):
        if isinstance(specification, (list, tuple)) and len(specification):
            raise ValueError("Manual dQC levels were supplied but no dQCs were selected.")
        if isinstance(specification, dict) and "regex" not in specification and specification:
            raise ValueError("Manual dQC levels were supplied but no dQCs were selected.")
        return pd.Series(float("nan"), index=samples.index)
    if specification is None:
        raise ValueError("Selected dQCs need a level column, extraction rule, or manual levels.")
    if isinstance(specification, (str, int)) and not isinstance(specification, bool):
        levels = _sciexos_dqc_column(
            samples, specification, "dQC levels", source_data, sample_codes,
            sample_mask=mask,
        ).loc[indices].tolist()
    elif isinstance(specification, (list, tuple)):
        levels = list(specification)
    elif isinstance(specification, dict) and "regex" in specification:
        unknown = set(specification) - {"regex", "group", "column"}
        if unknown:
            raise ValueError(f"Unknown dQC extraction options: {sorted(unknown)}.")
        names = samples["Sample Name"]
        if "column" in specification:
            names = _sciexos_dqc_column(
                samples, specification["column"], "dQC names", source_data,
                sample_codes, sample_mask=mask,
            )
        pattern = re.compile(specification["regex"])
        group = specification.get("group")
        if group is None:
            if "level" in pattern.groupindex:
                group = "level"
            elif pattern.groups == 1:
                group = 1
            else:
                raise ValueError("Use one capture group, a named level group, or specify group.")
        if isinstance(group, str) and group.isdigit():
            group = int(group)
        levels = []
        for index in indices:
            name = names.loc[index]
            sample = f"{samples.at[index, 'Sample Name']!r} ({samples.at[index, 'Study File ID']})"
            match = pattern.search(str(name)) if pd.notna(name) else None
            if match is None:
                raise ValueError(f"Cannot extract a dQC level from {sample}.")
            try:
                levels.append(match.group(group))
            except (IndexError, KeyError) as exc:
                raise ValueError(f"Capture group {group!r} does not exist.") from exc
    elif isinstance(specification, dict):
        by_id = {}
        for key, value in specification.items():
            sample_id = _sciexos_dqc_sample_id(samples, key)
            if sample_id in by_id:
                raise ValueError(f"Repeated manual dQC level for {sample_id}.")
            by_id[sample_id] = value
        expected = set(samples.loc[indices, "Study File ID"].astype(str))
        if set(by_id) != expected:
            raise ValueError(
                "Manual levels must cover exactly the selected dQCs. "
                f"Missing: {sorted(expected - set(by_id))}; "
                f"extra: {sorted(set(by_id) - expected)}."
            )
        levels = [by_id[str(samples.at[index, "Study File ID"])] for index in indices]
    else:
        raise ValueError("dQC levels must be a column, regex dictionary, list, or sample mapping.")
    if len(levels) != len(indices):
        raise ValueError(f"Expected {len(indices)} dQC levels, got {len(levels)}.")
    result = pd.Series(float("nan"), index=samples.index)
    for index, value in zip(indices, levels):
        sample = f"{samples.at[index, 'Sample Name']!r} ({samples.at[index, 'Study File ID']})"
        result.loc[index] = _sciexos_dqc_level(value, sample)
    return result


def _classify_sciexos_samples(
    samples, sample_types, dqc_samples, dqc_levels, source_data, sample_codes,
):
    """Apply ordinary sample rules, giving selected dQCs precedence."""
    result = samples.copy()
    result["Sample Type"] = result["Sample Type"].astype(object)
    rules = _sciexos_options(
        sample_types, {"QC": r"^QC\d+$", "Blank": r"^Blank", "Standard": None},
        "sample type rules",
    )
    labels = {"QC": "Quality Control", "Blank": "Blank", "Standard": "Standard"}
    canonical = {
        "qc": "Quality Control", "quality control": "Quality Control",
        "blank": "Blank", "standard": "Standard",
    }
    result["Sample Type"] = result["Sample Type"].map(
        lambda value: canonical.get(str(value).strip().casefold(), value)
    )
    dqc = _sciexos_sample_selection(result, dqc_samples, source_data, sample_codes)
    matches = pd.DataFrame({
        label: _sciexos_sample_selection(result, rules[key], source_data, sample_codes)
        for key, label in labels.items()
    }, index=result.index)
    conflicts = matches.sum(axis=1).gt(1) & ~dqc
    if conflicts.any():
        names = result.loc[conflicts, "Sample Name"].tolist()
        raise ValueError(f"Overlapping ordinary sample-type rules for: {names}.")
    # dQC membership always follows the configured selection.
    result.loc[result["Sample Type"].eq("Dilution QC") & ~dqc, "Sample Type"] = "Unknown"
    for label in labels.values():
        result.loc[matches[label] & ~dqc, "Sample Type"] = label
    result.loc[dqc, "Sample Type"] = "Dilution QC"
    levels = _sciexos_series_levels(result, dqc, dqc_levels, source_data, sample_codes)
    if "dQC Level" in result.columns:
        preserved = "Source: dQC Level"
        while preserved in result.columns:
            preserved = "Source: " + preserved
        result = result.rename(columns={"dQC Level": preserved})
    result["dQC Level"] = levels
    return result

def _validate_sciexos_state(state):
    """Validate PySPRESSO output alignment."""
    feature_ids = state.data["cpdID"].tolist()
    sample_ids = state.data.columns[1:].tolist()

    if (
        len(feature_ids) != len(set(feature_ids))
        or len(sample_ids) != len(set(sample_ids))
    ):
        raise ValueError(
            "Output identifiers are not unique."
        )

    if (
        feature_ids
        != state.variable_metadata["cpdID"].tolist()
    ):
        raise ValueError(
            "Data and variable metadata are misaligned."
        )

    if sample_ids != state.metadata["Sample File"].tolist():
        raise ValueError(
            "Data and sample metadata are misaligned."
        )

    if (
        sample_ids
        != state.batch_info["Study File ID"].tolist()
    ):
        raise ValueError(
            "Batch information is misaligned."
        )

    if state.batch != state.metadata["Batch"].tolist():
        raise ValueError(
            "Batch assignments are misaligned."
        )

    for name in [
        "QC_samples",
        "blank_samples",
        "standard_samples",
        "dilution_series_samples",
    ]:
        if not set(
            getattr(state, name)
        ).issubset(sample_ids):
            raise ValueError(
                f"{name} contains unknown sample identifiers."
            )

    if (
        state.dil_concentrations
        and len(state.dil_concentrations)
        != len(state.dilution_series_samples)
    ):
        raise ValueError(
            "Series values are misaligned with series injections."
        )


    dqc_rows = state.metadata.loc[
        state.metadata["Sample Type"].eq("Dilution QC"),
        ["Sample File", "dQC Level"],
    ]
    if state.dilution_series_samples != dqc_rows["Sample File"].tolist():
        raise ValueError("Dilution samples do not match the final metadata order.")
    expected_levels = [
        _sciexos_dqc_level(value, sample)
        for sample, value in dqc_rows.itertuples(index=False, name=None)
    ]
    if list(state.dil_concentrations) != expected_levels:
        raise ValueError("Dilution levels do not match their samples in metadata.")

@register_operation(
    id="initializer_sciexos",
    label="Initialize SciexOS Dataset",
    description="Convert a SciexOS long-format export; no batch-info upload required.",
    category_tags=[OperationTag.IO, OperationTag.INITIALIZATION],
    parameter_schema=[
        ParameterDef(
            name="measurement_column",
            type="str",
            default="Area",
            label="Intensity column",
            help="Source column name or zero-based index.",
        ),
        ParameterDef(
            name="sample_id_columns",
            type="list_or_str",
            default=["Original Filename", "Sample Index"],
            label="Sample identity",
            help="Columns whose combined values identify an injection.",
        ),
        ParameterDef(
            name="feature_id_columns",
            type="list_or_str",
            default=[
                "Component Name",
                "Precursor Mass",
                "Fragment Mass",
                "Polarity",
            ],
            label="Feature identity",
            help="Columns whose combined values identify a feature.",
        ),
        ParameterDef(
            name="sample_columns",
            type="str",
            default=(
                "{'name': 'Sample Name', "
                "'type': 'Sample Type', 'batch': None}"
            ),
            label="Sample columns",
            help=(
                "Dictionary of name/type/batch source names or indexes; "
                "None disables a role."
            ),
        ),
        ParameterDef(
            name="feature_columns",
            type="str",
            default=(
                "{'name': 'Component Name', "
                "'mz': 'Precursor Mass', 'rt': 'Expected RT'}"
            ),
            label="Feature columns",
            help=(
                "Dictionary of name/mz/rt source names or indexes; "
                "None disables a role. RT is in minutes."
            ),
        ),
        ParameterDef(
            name="sample_metadata_columns",
            type="str",
            default=(
                "['Acquisition Date & Time', "
                "'Injection Volume', 'Dilution Factor']"
            ),
            label="Sample metadata",
            help=(
                "Names/indexes, all, None, or "
                "{'columns': [...], 'ranges': [[start, stop]], "
                "'aggregation': 'strict'}."
            ),
        ),
        ParameterDef(
            name="feature_metadata_columns",
            type="str",
            default=(
                "['Component Index', 'Component Type', "
                "'IS', 'IS Name', 'Mass Info', 'Polarity']"
            ),
            label="Feature metadata",
            help=(
                "Names/indexes, all, None, or columns/ranges/aggregation "
                "dictionary. Default aggregation: unique."
            ),
        ),
        ParameterDef(
            name="order_by",
            type="str",
            default="Acquisition Date & Time",
            label="Sample ordering",
            help=(
                "Column/index, list, None, or "
                "{'columns': ..., 'type': 'datetime', "
                "'format': '', 'ascending': True}. "
                "Plain columns infer their type."
            ),
        ),
        ParameterDef(
            name="sample_types",
            type="str",
            default=(
                r"{'QC': r'^QC\d+$', "
                r"'Blank': r'^Blank', 'Standard': None}"
            ),
            label="Sample type rules",
            help=(
                "QC/Blank/Standard rules: name regex, sample list, None, "
                "or {'column': ..., 'values': [...]}. "
                "Exported types are preserved unless a rule overrides them."
            ),
        ),
        ParameterDef(
            name="dqc_samples",
            type="str",
            default=r"^QC\d+_\d+(?:[.,]\d+)?$",
            label="dQC samples",
            help=(
                "Name regex, explicit sample names/IDs, None, "
                "or {'column': ..., 'values': [...]}; "
                "a column rule can also use regex."
            ),
        ),
        ParameterDef(
            name="dqc_levels",
            type="str",
            default="Injection Volume",
            label="dQC levels",
            help=(
                "Column/index, manual list in final sample order, "
                "sample-to-level dictionary, or "
                r"{'regex': r'_(\d+(?:\.\d+)?)$'}. "
                "Optional group/column in regex rules."
            ),
        ),
        ParameterDef(
            name="read_options",
            type="str",
            default="{}",
            label="File reading options",
            help=(
                "Optional {'sheet': 0, 'separator': None, "
                "'encoding': 'utf-8-sig'}. "
                "Defaults read the first sheet or detect the text delimiter."
            ),
        ),
        ParameterDef(
            name="missing_value_policy",
            type="str",
            default="zero",
            label="Missing intensities",
            help="zero or nan.",
        ),
    ],
    requires=["files"],
    produces=[
        "data", "variable_metadata", "metadata", "batch_info", "batch",
        "QC_samples", "blank_samples", "standard_samples",
        "dilution_series_samples", "dil_concentrations", "main_folder",
    ],
)
def initializer_sciexos(
    state: WorkflowState,
    measurement_column="Area",
    sample_id_columns=("Original Filename", "Sample Index"),
    feature_id_columns=("Component Name", "Precursor Mass", "Fragment Mass", "Polarity"),
    sample_columns=None,
    feature_columns=None,
    sample_metadata_columns=("Acquisition Date & Time", "Injection Volume", "Dilution Factor"),
    feature_metadata_columns=("Component Index", "Component Type", "IS", "IS Name", "Mass Info", "Polarity"),
    order_by="Acquisition Date & Time",
    sample_types=None,
    dqc_samples=r"^QC\d+_\d+(?:[.,]\d+)?$",
    dqc_levels="Injection Volume",
    read_options=None,
    missing_value_policy="zero",
):
    """Convert a SciexOS long-format export into aligned workflow tables."""
    if not getattr(state, "files", None) or not state.files.get("data"):
        raise ValueError("No data file found in state.files['data'].")
    read = _sciexos_options(
        read_options, {"sheet": 0, "separator": None, "encoding": "utf-8-sig"},
        "file reading",
    )
    sample_roles = _sciexos_options(
        sample_columns, {"name": "Sample Name", "type": "Sample Type", "batch": None},
        "sample columns",
    )
    feature_roles = _sciexos_options(
        feature_columns, {"name": "Component Name", "mz": "Precursor Mass", "rt": "Expected RT"},
        "feature columns",
    )
    raw, load_info = _load_sciexos_table(
        UPLOADS_BASE_DIR / state.files["data"], read["sheet"], read["separator"], read["encoding"],
    )
    data, valid, cleanup_info = _prepare_sciexos_table(
        raw, sample_id_columns, feature_id_columns, measurement_column,
        invalid_feature_policy="drop",
    )
    sample_metadata, sample_aggregation = _sciexos_metadata_selection(
        data, sample_metadata_columns, "strict",
    )
    feature_metadata, feature_aggregation = _sciexos_metadata_selection(
        data, feature_metadata_columns, "unique",
    )
    ids = _resolve_sciexos_columns(data, sample_id_columns)
    group_codes = data.groupby(ids, sort=False, dropna=False).ngroup()
    order_columns, order_type, datetime_format, ascending = _sciexos_order_options(
        data, group_codes, order_by,
    )
    samples, sample_codes = _build_sciexos_sample_map(
        data=data, sample_id_columns=sample_id_columns, metadata_columns=sample_metadata,
        sample_name_column=sample_roles["name"], sample_type_column=sample_roles["type"],
        order_columns=order_columns, order_type=order_type, datetime_format=datetime_format,
        ascending=ascending, batch_column=sample_roles["batch"], aggregation=sample_aggregation,
    )
    samples = _classify_sciexos_samples(
        samples, sample_types, dqc_samples, dqc_levels, data, sample_codes,
    )
    features, feature_codes, summaries = _build_sciexos_feature_map(
        data=data.loc[valid], feature_id_columns=feature_id_columns,
        metadata_columns=feature_metadata, feature_name_column=feature_roles["name"],
        mz_column=feature_roles["mz"], rt_column=feature_roles["rt"],
        aggregation=feature_aggregation,
    )
    matrix, matrix_info = _pivot_sciexos_data(
        data.loc[valid], sample_codes, feature_codes, samples, features,
        measurement_column, missing_value_policy,
    )
    _initializer_folders(state)
    state.data = matrix
    state.variable_metadata = features.reset_index(drop=True)
    state.batch_info = samples.reset_index(drop=True)
    state.metadata = state.batch_info.copy()
    state.batch = state.metadata["Batch"].tolist()
    _initialize_sample_type_lists(state, dil_distinguisher="", dilution_concentrations="")
    dqc_rows = state.metadata.loc[
        state.metadata["Sample Type"].eq("Dilution QC"), ["Sample File", "dQC Level"],
    ]
    state.dilution_series_samples = dqc_rows["Sample File"].tolist()
    state.dil_concentrations = dqc_rows["dQC Level"].tolist()
    _validate_sciexos_state(state)
    summary = [
        f"Initialized {len(features)} features and {len(samples)} injections.",
        f"Intensity source: {_resolve_sciexos_columns(raw, measurement_column)}.",
        f"Ordering columns: {order_columns}; type: {order_type}; ascending: {ascending}.",
        f"Excluded feature records: {cleanup_info['excluded_feature_records']}; "
        f"preserved negative intensities: {cleanup_info['negative_measurements']}.",
        f"Missing intensity cells: {matrix_info['missing_values']}; "
        f"absent sample-feature pairs: {matrix_info['absent_pairs']}.",
        f"QC samples: {len(state.QC_samples)}; blanks: {len(state.blank_samples)}; "
        f"standards: {len(state.standard_samples)}; dQCs: {len(state.dilution_series_samples)}.",
        f"dQC levels in final sample order: {state.dil_concentrations}.",
        f"Numeric feature summaries: {summaries}.",
    ]
    add_text(state, "\n".join(summary), title="SciexOS initialization")
    return {
        "initialized": True, "format": "sciexos", "n_features": len(features),
        "n_samples": len(samples), "data_load_info": load_info, "cleanup_info": cleanup_info,
        "matrix_info": matrix_info, "feature_summaries": summaries,
        "metadata_columns": state.metadata.columns.tolist(),
        "variable_metadata_columns": state.variable_metadata.columns.tolist(),
        "report": {"title": "SciexOS initialization", "summary": summary,
                   "metrics": {"n_features": len(features), "n_samples": len(samples)},
                   "artifacts": []},
    }

### -------------------------------------------------------------------------
### Native PySPRESSO format initializer and helpers

def _native_read_table(state, key, separator):
    name = (state.files or {}).get(key)
    if not name:
        raise ValueError(f"Missing uploaded file: {key}.")

    root = Path(UPLOADS_BASE_DIR).resolve()
    path = (root / name).resolve()

    if not path.is_relative_to(root):
        raise ValueError(f"Invalid upload path for {key}.")

    if not path.is_file():
        raise ValueError(
            f"{key}: uploaded file was not found: {path.name}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"{key}: uploaded file is empty: {path.name}"
        )

    # Read the header as a row so duplicate column names are detected
    # before pandas can automatically rename them.
    options = dict(
        header=None,
        dtype=str,
        keep_default_na=False,
    )

    try:
        if path.suffix.lower() in {".xlsx", ".xls"}:
            raw = pd.read_excel(path, sheet_name=0, **options)
        else:
            sep = "\t" if path.suffix.lower() == ".tsv" else separator
            raw = pd.read_csv(
                path,
                sep=sep,
                encoding="utf-8-sig",
                **options,
            )

    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            f"{key}: file contains no readable columns: {path.name}. "
            "Check that the export contains a header and data rows."
        ) from exc

    except Exception as exc:
        raise ValueError(
            f"Could not read {key} ({path.name}): {exc}"
        ) from exc

    if raw.shape[0] < 2:
        raise ValueError(
            f"{key}: table must contain a header and at least one row."
        )

    headers = raw.iloc[0].tolist()

    if (
        any(not str(value).strip() for value in headers)
        or len(headers) != len(set(headers))
    ):
        raise ValueError(f"{key}: empty or duplicate column names.")

    table = raw.iloc[1:].copy().reset_index(drop=True)
    table.columns = headers

    # Do not drop all-missing sample columns or interpret literal IDs
    # such as "NA" and "001" as missing/numeric values.
    return table


def _native_ids(table, column, label):
    if column not in table:
        raise ValueError(
            f"{label}: required column {column!r} is missing."
        )

    ids = table[column].astype(str)

    if ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError(
            f"{label}: {column!r} contains empty or duplicate IDs."
        )

    table[column] = ids
    return ids.tolist()


def _native_align(table, column, expected, label):
    actual = _native_ids(table, column, label)

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))

    if missing or extra:
        raise ValueError(
            f"{label}: IDs do not match data. "
            f"Missing ({len(missing)}): {missing[:8]}; "
            f"extra ({len(extra)}): {extra[:8]}."
        )

    return (
        table.set_index(column, drop=False)
        .loc[expected]
        .reset_index(drop=True)
    )


@register_operation(
    id="initializer_pyspresso",
    label="Initialize PySPRESSO Dataset",
    description=(
        "Import data, metadata, variable metadata "
        "and batch information."
    ),
    category_tags=[
        OperationTag.IO,
        OperationTag.INITIALIZATION,
    ],
    parameter_schema=[
        ParameterDef(
            name="separator",
            type="str",
            default=";",
            label="CSV separator",
            help=(
                "Checkpoint CSVs use ;. Use , for comma-separated "
                "CSVs. TSV files use tabs."
            ),
        ),
        ParameterDef(
            name="processing_state",
            type="str",
            default="{}",
            label="Previous processing state",
            help=(
                "Python dictionary describing previous preprocessing. Supported keys: "
                "was_log_transformed, log_base, was_centered, was_scaled, and was_normalized. "
                "Use True/False for log transformation and centering; use False or a method "
                "name for scaling and normalization. Example for unscaled log2 data: "
                "{'was_log_transformed': True, 'log_base': 2}. "
                "Omitted keys use the unprocessed defaults."
            ),
        ),
    ],
    requires=["files"],
    produces=[
        "data",
        "metadata",
        "variable_metadata",
        "batch_info",
        "batch",
        "QC_samples",
        "blank_samples",
        "standard_samples",
        "dilution_series_samples",
        "dil_concentrations",
        "main_folder",
        "was_log_transformed",
        "log_base",
        "was_centered",
        "was_scaled",
        "was_normalized",
    ],
)
def initializer_pyspresso(
    state: WorkflowState,
    separator=";",
    processing_state="{}",
):
    if not isinstance(separator, str) or len(separator) != 1:
        raise ValueError("CSV separator must be one character.")

    frames = {
        key: _native_read_table(state, key, separator)
        for key in (
            "data",
            "metadata",
            "variable_metadata",
            "batch_info",
        )
    }

    data = frames["data"]
    md = frames["metadata"]
    vm = frames["variable_metadata"]
    bi = frames["batch_info"]

    feature_ids = _native_ids(data, "cpdID", "Data")
    samples = [column for column in data.columns if column != "cpdID"]

    if not samples:
        raise ValueError("Data must contain at least one sample column.")

    data = data[["cpdID"] + samples].copy()
    md = _native_align(md, "Sample File", samples, "Metadata")
    vm = _native_align(vm, "cpdID", feature_ids, "Variable metadata")

    # Older Compound Discoverer exports may identify batch-info rows
    # through Study File ID rather than the actual data-column name.
    if "Sample File" not in bi:
        _native_ids(md, "Study File ID", "Metadata")
        batch_ids = _native_ids(bi, "Study File ID", "Batch info")

        lookup = md.set_index("Study File ID")["Sample File"]

        if set(batch_ids) != set(lookup.index):
            raise ValueError(
                "Batch info Study File IDs do not match metadata."
            )

        bi["Sample File"] = bi["Study File ID"].map(lookup)

    # Validate the complete sample set without changing acquisition order.
    _native_align(bi, "Sample File", samples, "Batch info")

    if "Batch" not in bi or bi["Batch"].str.strip().eq("").any():
        raise ValueError(
            "Batch info requires a nonempty Batch value for every sample."
        )

    if "Injection Order" in bi:
        order = pd.to_numeric(
            bi["Injection Order"],
            errors="raise",
        )

        if (
            order.isna().any()
            or order.isin([float("inf"), -float("inf")]).any()
            or order.duplicated().any()
        ):
            raise ValueError(
                "Injection Order must be finite and globally unique."
            )

        bi = (
            bi.assign(**{"Injection Order": order})
            .sort_values("Injection Order", kind="stable")
        )

    # Without global Injection Order, batch_info row order is the
    # acquisition order. Do not sort samples alphabetically.
    samples = bi["Sample File"].tolist()
    bi = bi.reset_index(drop=True)

    md = _native_align(md, "Sample File", samples, "Metadata")
    data = data[["cpdID"] + samples]

    # Shared fields must agree. Do not silently overwrite conflicts.
    shared_columns = [
        "Batch",
        "Injection Order",
        "Creation Date",
        "Sample Type",
        "Study File ID",
    ]

    for column in shared_columns:
        if column not in bi:
            continue

        if column in md:
            left = md[column].astype(str)
            right = bi[column].astype(str)

            if column == "Injection Order":
                agree = pd.to_numeric(
                    left, errors="coerce"
                ).eq(
                    pd.to_numeric(right, errors="coerce")
                )
            else:
                agree = left.eq(right)

            if not agree.all():
                raise ValueError(
                    f"Metadata and batch info disagree in {column!r}."
                )

        md[column] = bi[column].to_numpy()

    if (
        "Sample Type" not in md
        or md["Sample Type"].str.strip().eq("").any()
    ):
        raise ValueError(
            "Metadata requires Sample Type for every sample."
        )

    # Convert intensities explicitly. Invalid text raises an error.
    # Empty cells remain missing; zeros remain zeros.
    numeric = data[samples].replace({
        "": float("nan"),
        "NaN": float("nan"),
        "nan": float("nan"),
    })
    numeric = numeric.apply(pd.to_numeric, errors="raise")

    if numeric.isin([float("inf"), -float("inf")]).any().any():
        raise ValueError("Data contain infinite intensities.")

    data = pd.concat([data[["cpdID"]], numeric], axis=1)

    for column in ("m/z", "RT [min]"):
        if column in vm:
            vm[column] = pd.to_numeric(
                vm[column].replace("", float("nan")),
                errors="raise",
            )

    # These properties cannot be inferred reliably from four tables.
    flags = {
        "was_log_transformed": False,
        "log_base": None,
        "was_centered": False,
        "was_scaled": False,
        "was_normalized": False,
    }

    supplied = (
        ast.literal_eval(processing_state)
        if isinstance(processing_state, str)
        else processing_state
    )

    if not isinstance(supplied, dict) or set(supplied) - set(flags):
        raise ValueError(
            "processing_state must contain only the five "
            "preprocessing flags."
        )

    flags.update(supplied)

    for name in ("was_log_transformed", "was_centered"):
        if not isinstance(flags[name], bool):
            raise ValueError(f"{name} must be True or False.")

    for name in ("was_scaled", "was_normalized"):
        value = flags[name]
        if value is not False and (
            not isinstance(value, str) or not value.strip()
        ):
            raise ValueError(
                f"{name} must be False or the method name."
            )

    if flags["was_log_transformed"]:
        base = float(flags["log_base"])

        if not (0 < base < float("inf")) or base == 1:
            raise ValueError(
                "A valid log_base is required for log-transformed data."
            )

        flags["log_base"] = base

    elif flags["log_base"] is not None:
        raise ValueError(
            "log_base must be None when was_log_transformed=False."
        )

    # Exact native labels. Reference injections are not fitting QCs.
    lists = {
        name: md.loc[
            md["Sample Type"].eq(sample_type),
            "Sample File",
        ].tolist()
        for name, sample_type in [
            ("QC_samples", "Quality Control"),
            ("blank_samples", "Blank"),
            ("standard_samples", "Standard"),
            ("dilution_series_samples", "Dilution QC"),
        ]
    }

    dilution_mask = md["Sample Type"].eq("Dilution QC")
    levels = []

    if dilution_mask.any():
        if "dQC Level" not in md:
            raise ValueError(
                "Dilution QC samples require dQC Level in metadata."
            )

        levels = pd.to_numeric(
            md.loc[dilution_mask, "dQC Level"],
            errors="raise",
        ).astype(float).tolist()

        if any(not (0 < value < float("inf")) for value in levels):
            raise ValueError(
                "dQC Level values must be positive and finite."
            )

        md.loc[dilution_mask, "dQC Level"] = levels

    # All validation above completes before replacing the active tables.
    _initializer_folders(state)

    state.data = data.reset_index(drop=True)
    state.metadata = md
    state.variable_metadata = vm
    state.batch_info = bi
    state.batch = bi["Batch"].tolist()

    for name, value in {
        **flags,
        **lists,
        "dil_concentrations": levels,
    }.items():
        setattr(state, name, value)

    add_text(
        state,
        (
            f"Imported {len(data)} features, {len(samples)} samples, "
            f"{bi['Batch'].nunique()} batches; "
            f"{len(state.QC_samples)} fitting QCs. "
            f"Missing intensities preserved: "
            f"{int(numeric.isna().sum().sum())}."
        ),
        title="PySPRESSO dataset initialization",
    )

    add_text(
        state,
        str(flags),
        title="Imported processing state",
        preformatted=True,
    )

    return {
        "features": int(len(data)),
        "samples": int(len(samples)),
        "batches": int(bi["Batch"].nunique()),
        "fitting_qcs": int(len(state.QC_samples)),
        "missing_intensities": int(numeric.isna().sum().sum()),
    }