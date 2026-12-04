import shutil
import uuid
from pathlib import Path
import json
import math
import copy
from datetime import datetime, timezone
from io import BytesIO
from stat import S_ISDIR

from flask import request, jsonify, send_from_directory, send_file, abort
from werkzeug.utils import secure_filename
from pyspresso_app.config import app, db, APP_BASE_DIR, UPLOADS_BASE_DIR
from pyspresso_app.core.workflow_models import (
    WorkflowORM,
    Workflow,
    WorkflowState,
    WorkflowDefinition,
    WorkflowStep,
)
from pyspresso_app.core.registry import get_operation, list_operations
from pyspresso_app.project_controls import (
    controls,
    project_payload,
    shutdown,
)
from pyspresso_app.project_storage import (
    storage,
    project_directory,
    parent_directory,
    reserve_project,
)
from pyspresso_app.core.json_utils import (
    json_safe as _json_safe_for_database,
)
from pyspresso_app.bootstrap import initialize
from pyspresso_app.core.html_reporter import (
    configure_report,
    get_report_path,
    get_workflow_report_file_name,
)

# místo, kam se ukládáají data
UPLOAD_FOLDER = UPLOADS_BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
# povolené formáty dat
ALLOWED_EXTENSIONS = {"csv", "txt", "xlsx", "xls", "tsv"}

INITIALIZER_BY_DATA_FORMAT = {
    "cd": "initializer_compound_discoverer",
    "sciexos": "initializer_sciexos",
    "pyspresso": "initializer_pyspresso",
}

# místo, kde jsou obrázky a další vytvořené soubory
OUTPUT_FOLDER = APP_BASE_DIR / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)


# vytvoří databázovou tabulku, pokud ještě nění vytvořena
def ensure_database_tables() -> None:
    with app.app_context():
        db.create_all()


initialize()
ensure_database_tables()
app.register_blueprint(controls)
app.register_blueprint(storage)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(file, subfolder="workflows"):
    if not file or file.filename == "":
        return None

    # vytvoří soubor pouze pokud jsou data v povoleném formátu
    if not allowed_file(file.filename):
        return None

    # Never allow a client-provided folder name to escape the uploads directory.
    subfolder = _validate_folder_name(subfolder)
    folder_path = UPLOAD_FOLDER / subfolder
    folder_path.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    filepath = folder_path / filename

    # Rewind in case the upload stream was previously read or saved.
    file.stream.seek(0)
    file.save(str(filepath))
    return str(filepath.relative_to(UPLOAD_FOLDER.parent))


def _validate_folder_name(folder_name: str) -> str:
    folder_name = str(folder_name or "").strip()
    candidate = Path(folder_name)
    if (
        not folder_name
        or candidate.is_absolute()
        or candidate.name != folder_name
        or folder_name in {".", ".."}
        or "/" in folder_name
        or "\\" in folder_name
    ):
        raise ValueError(
            "folderName must be a single folder name without path separators."
        )
    return folder_name


# aktualizuje záznam v databázi z instance třídy workflow
def save_workflow(workflow_id: str, workflow: Workflow):
    workflow_row = WorkflowORM.query.filter_by(id=workflow_id).first()

    if not workflow_row:
        return False

    workflow_row.definition = _json_safe_for_database(workflow.definition.to_dict())
    workflow_row.state = _json_safe_for_database(workflow.state.to_dict())

    db.session.commit()

    return True


# vytvoří instanci workflow ze záznamu z databáze
def load_workflow(workflow_id: str):
    workflow_row = db.session.get(WorkflowORM, workflow_id)
    if not workflow_row:
        return None

    workflow = Workflow(workflow_id=workflow_id, name=workflow_row.workflow_name)
    workflow.definition = WorkflowDefinition.from_dict(workflow_row.definition)
    workflow.state = WorkflowState.from_dict(workflow_row.state)
    return workflow


def load_workflow_definition(workflow_id: str):
    """Load only the small workflow definition, leaving analytical state deferred."""
    result = (
        db.session.query(WorkflowORM.definition)
        .filter(WorkflowORM.id == workflow_id)
        .first()
    )
    if result is None:
        return None
    return WorkflowDefinition.from_dict(result[0])


def save_workflow_definition(workflow_id: str, definition: WorkflowDefinition):
    """Persist an editor-only change without reading or rewriting full table state."""

    definition_payload = _json_safe_for_database(definition.to_dict())
    updated_rows = WorkflowORM.query.filter_by(id=workflow_id).update(
        {"definition": definition_payload},
        synchronize_session=False,
    )
    if updated_rows == 0:
        return None

    db.session.commit()

    return definition_payload


def _get_default_operation_params(operation_id: str) -> dict:
    """
    Build the complete default parameter dictionary for an operation.

    A deep copy is used so mutable defaults such as lists are not shared
    between workflow steps.
    """
    operation = get_operation(operation_id)

    return {
        parameter.name: copy.deepcopy(parameter.default)
        for parameter in operation.parameter_schema
    }


# přidá inicialiační metodu podle zvoleného formátu dat do nově vytvořeného workflow
def add_init_step(wf, data_format: str):
    selected_format = (data_format or "").strip().lower()
    operation_id = INITIALIZER_BY_DATA_FORMAT.get(selected_format)
    if not operation_id:
        supported_formats = ", ".join(sorted(INITIALIZER_BY_DATA_FORMAT.keys()))
        raise ValueError(
            f"Unsupported dataFormat '{data_format}'. "
            f"Supported values: {supported_formats}"
        )

    try:
        default_params = _get_default_operation_params(operation_id)

    except KeyError as ex:
        raise KeyError(f"Operation '{operation_id}' not found") from ex

    # Preserve parameters from a matching imported initializer, if present.
    new_step = next(
        (step for step in wf.definition.steps if step.operation_id == operation_id),
        None,
    )
    if new_step is None:
        new_step = WorkflowStep(
            step_id=str(uuid.uuid4()),
            operation_id=operation_id,
            params=default_params,
        )

    initializer_ids = set(INITIALIZER_BY_DATA_FORMAT.values())
    other_steps = [
        step for step in wf.definition.steps if step.operation_id not in initializer_ids
    ]
    wf.definition.steps = [new_step] + other_steps


# vrátí konkrétní metodu
def get_operation_func(operation_id: str):
    try:
        operation = get_operation(operation_id)
        return operation.func
    except KeyError:
        return None


########################################
# API Endpoints
########################################


# vytvoří nové workflow a uloží ho do databáze
@app.route("/new_workflow", methods=["POST"])
def create_new_workflow():
    workflow_name = request.form.get("workflowName", "").strip()
    folder_name = request.form.get("folderName", "").strip()
    data_format = request.form.get("dataFormat", "").strip().lower()

    if not workflow_name or not folder_name:
        return jsonify(
            message="Project name and folder name are required."
        ), 400

    uploads_by_format = {
        "cd": [
            ("data", "data"),
            ("batchInfo", "batch_info"),
        ],
        "sciexos": [
            ("data", "data"),
        ],
        "pyspresso": [
            ("data", "data"),
            ("metadata", "metadata"),
            ("variableMetadata", "variable_metadata"),
            ("batchInfo", "batch_info"),
        ],
    }

    if data_format not in uploads_by_format:
        return jsonify(message="Unsupported data format."), 400

    # Validate uploads before creating any directories.
    for field, _ in uploads_by_format[data_format]:
        file = request.files.get(field)

        if (
            not file
            or not file.filename
            or not allowed_file(file.filename)
        ):
            return jsonify(
                message=f"A supported file is required for {field}."
            ), 400

    workflow_id = str(uuid.uuid4())
    workflow = Workflow(
        workflow_id=workflow_id,
        name=workflow_name,
    )

    output = None
    committed = False

    try:
        import_file = request.files.get("importFile")

        if import_file and import_file.filename:
            import_methods_from_file(workflow, import_file)

        add_init_step(workflow, data_format)

        output = reserve_project(
            request.form.get("parentFolder"),
            folder_name,
            workflow_id,
        )

        # Different parent folders may contain projects with the same name.
        # Upload directories therefore use the unique workflow ID.
        workflow.state.files = {
            key: save_uploaded_file(request.files[field], workflow_id)
            for field, key in uploads_by_format[data_format]
        }

        workflow.state.main_folder = str(output)
        workflow.state.report_file_name = (
            get_workflow_report_file_name(workflow_name)
        )
        workflow.state.report_html_url = (
            f"/workflow/{workflow_id}/report"
        )

        configure_report(
            workflow.state,
            workflow_name=workflow_name,
        )

        row = WorkflowORM(
            id=workflow_id,
            workflow_name=workflow_name,
            pyspresso_version=workflow.pyspresso_version,
            definition=_json_safe_for_database(
                workflow.definition.to_dict()
            ),
            state=_json_safe_for_database(
                workflow.state.to_dict()
            ),
            folder_name=str(output),
            report_file_name=workflow.state.report_file_name,
        )

        db.session.add(row)
        db.session.commit()
        committed = True

        return jsonify(
            message="Workflow was created",
            workflowId=workflow_id,
        ), 201

    except FileExistsError:
        db.session.rollback()

        return jsonify(
            message=(
                "That folder already exists. Choose a new folder name, "
                "or open the existing project and use Restart."
            )
        ), 409

    except Exception as exc:
        db.session.rollback()

        return jsonify(
            message=f"Could not create project: {exc}"
        ), 400

    finally:
        if not committed:
            # Remove only directories allocated for this failed creation.
            if output is not None:
                shutil.rmtree(output, ignore_errors=True)

            shutil.rmtree(
                UPLOAD_FOLDER / workflow_id,
                ignore_errors=True,
            )


# vrátí workflow z databáze podle ID
@app.route("/workflow/id/<workflow_id>", methods=["GET"])
def get_workflow(workflow_id: str):
    payload = project_payload(workflow_id)

    if payload is None:
        return jsonify(message="Project not found."), 404

    return jsonify(payload), 200


# aktualizuje popis u workflow
@app.route("/workflow/<workflow_id>/description", methods=["POST"])
def update_description(workflow_id: str):
    workflow_row = db.session.get(WorkflowORM, workflow_id)

    if not workflow_row:
        return (
            jsonify({"message": f"Workflow with ID:'{workflow_id}' does not exist."}),
            404,
        )

    payload = request.get_json(silent=True) or {}

    if "description" not in payload:
        return jsonify({"message": "Description is required."}), 400

    description = payload.get("description")

    if description is not None and not isinstance(description, str):
        return jsonify({"message": "Description must be a string."}), 400

    description = description.strip()
    workflow_row.description = description

    try:
        db.session.commit()
    except Exception as ex:
        db.session.rollback()
        return jsonify({"message": str(ex)}), 400

    return (
        jsonify(
            {
                "message": "Workflow description updated.",
                "workflowId": workflow_row.id,
                "description": workflow_row.description,
            }
        ),
        200,
    )


# přidání kroku do workflow
@app.route("/workflow/<workflow_id>/step", methods=["POST"])
def add_workflow_step(workflow_id: str):
    definition = load_workflow_definition(workflow_id)

    if not definition:
        return (
            jsonify({"message": f"Workflow with ID:'{workflow_id}' does not exist."}),
            404,
        )

    payload = request.get_json(silent=True) or {}

    operation_id = payload.get("operationId", "").strip()
    submitted_params = payload.get("params", {})

    if not operation_id:
        return jsonify({"message": "operationId is required"}), 400

    if not isinstance(submitted_params, dict):
        return jsonify({"message": "params must be a dictionary"}), 400

    # Check that the operation exists and obtain its defaults.
    try:
        default_params = _get_default_operation_params(operation_id)
    except KeyError:
        return jsonify({"message": f"Operation '{operation_id}' not found"}), 404

    # Start with all defaults.
    # Any values explicitly supplied by the frontend override them.
    params = default_params.copy()
    params.update(submitted_params)

    step_id = str(uuid.uuid4())

    new_step = WorkflowStep(
        step_id=step_id,
        operation_id=operation_id,
        params=params,
    )

    definition.steps.append(new_step)

    definition_payload = save_workflow_definition(
        workflow_id,
        definition,
    )

    return (
        jsonify(
            {
                "message": "Step added",
                "stepId": step_id,
                "definition": definition_payload,
            }
        ),
        201,
    )


# @app.route("/workflow/<workflow_id>/folder", methods=["GET"])
# def open_workflow_folder(workflow_id: str):
#     workflow_row = load_workflow(workflow_id)

#     if not workflow_row:
#         return (
#             jsonify({"message": f"Workflow with ID:'{workflow_id}' does not exist."}),
#             404,
#         )

#     workflow_folder = Path(workflow_row.state.main_folder)

#     if workflow_folder.exists():
#         os.startfile(workflow_folder)
#         return (
#             jsonify({"message": "Workflow folder was opened."}),
#             200,
#         )
#     else:
#         return (
#             jsonify({"message": "Workflow folder does not exist"}),
#             400,
#         )


# smazání kroku
@app.route("/workflow/<workflow_id>/delete_step/<step_id>", methods=["DELETE"])
def delete_step(workflow_id: str, step_id: str):
    definition = load_workflow_definition(workflow_id)
    if not definition:
        return (
            jsonify({"message": f"Workflow with ID:'{workflow_id}' does not exist."}),
            404,
        )

    # najde konrétní krok podle jeho ID
    step = None
    for s in definition.steps:
        if s.step_id == step_id:
            step = s
            break

    if not step:
        return jsonify({"message": f"Step '{step_id}' not found"}), 404

    definition.steps.remove(step)
    definition_payload = save_workflow_definition(workflow_id, definition)

    return jsonify({"message": "Step deleted", "definition": definition_payload}), 200


# nastavení parametrů metody
@app.route("/workflow/<workflow_id>/step/<step_id>/parameters", methods=["PUT"])
def update_step_parameters(workflow_id: str, step_id: str):
    definition = load_workflow_definition(workflow_id)
    if not definition:
        return (
            jsonify({"message": f"Workflow with ID:'{workflow_id}' does not exist."}),
            404,
        )

    step = None
    for s in definition.steps:
        if s.step_id == step_id:
            step = s
            break

    if not step:
        return jsonify({"message": f"Step '{step_id}' not found"}), 404

    payload = request.get_json(silent=True) or {}
    parameters = payload.get("parameters", {})

    if not isinstance(parameters, dict):
        return jsonify({"message": "Parameters must be a dictionary"}), 400

    default_params = _get_default_operation_params(step.operation_id)

    updated_params = default_params.copy()

    # Preserve previously stored values.
    updated_params.update(step.params or {})

    # Apply the newly submitted values.
    updated_params.update(parameters)

    step.params = updated_params

    definition_payload = save_workflow_definition(workflow_id, definition)

    return (
        jsonify(
            {
                "message": "Step parameters updated",
                "definition": definition_payload,
            }
        ),
        200,
    )


# přeuspořádání kroků
@app.route("/workflow/<workflow_id>/reorder", methods=["PUT"])
def reorder_workflow_steps(workflow_id: str):
    definition = load_workflow_definition(workflow_id)

    if not definition:
        return jsonify(
            message=f"Workflow with ID '{workflow_id}' does not exist."
        ), 404

    payload = request.get_json(silent=True) or {}
    step_ids = payload.get("stepIds", [])

    if (
        not isinstance(step_ids, list)
        or not step_ids
        or not all(isinstance(item, str) for item in step_ids)
    ):
        return jsonify(
            message="stepIds must be a non-empty array of strings."
        ), 400

    step_map = {
        step.step_id: step
        for step in definition.steps
    }

    missing_ids = [
        step_id
        for step_id in step_ids
        if step_id not in step_map
    ]

    if missing_ids:
        return jsonify(
            message=f"Unknown step ids: {missing_ids}"
        ), 400

    if (
        len(step_ids) != len(step_map)
        or len(set(step_ids)) != len(step_ids)
    ):
        return jsonify(
            message=(
                "Reordering must include every operation exactly once."
            )
        ), 400

    definition.steps = [
        step_map[step_id]
        for step_id in step_ids
    ]

    definition_payload = save_workflow_definition(
        workflow_id,
        definition,
    )

    return jsonify(
        message="Workflow steps reordered",
        definition=definition_payload,
    ), 200


# returns all workflows from the database
@app.route("/workflows", methods=["GET"])
def get_workflows():
    try:
        parent = parent_directory(request.args.get("parent"))
    except (OSError, ValueError) as exc:
        return jsonify(message=str(exc)), 400

    # Do not retrieve state or definition here.
    rows = db.session.query(
        WorkflowORM.id,
        WorkflowORM.workflow_name,
        WorkflowORM.pyspresso_version,
        WorkflowORM.folder_name,
        WorkflowORM.report_file_name,
        WorkflowORM.description,
        WorkflowORM.created_at,
        WorkflowORM.updated_at,
    ).all()

    result = []

    for row in rows:
        if not row.folder_name:
            continue

        directory = project_directory(row.folder_name)

        # Only projects directly inside the selected parent folder.
        if directory.parent != parent:
            continue

        try:
            folder_status = (
                "available"
                if S_ISDIR(directory.stat().st_mode)
                else "unavailable"
            )
        except FileNotFoundError:
            folder_status = "missing"
        except OSError:
            folder_status = "unavailable"

        result.append({
            "output_folder_status": folder_status,
            "id": row.id,
            "workflow_name": row.workflow_name,
            "pyspresso_version": row.pyspresso_version,
            "folder_name": str(directory),
            "report_file_name": row.report_file_name,
            "description": row.description,
            "created_at": (
                row.created_at.isoformat()
                if row.created_at else None
            ),
            "updated_at": (
                row.updated_at.isoformat()
                if row.updated_at else None
            ),
        })

    return jsonify(result)

# vrátí všechny operace
@app.route("/operations", methods=["GET"])
def get_available_operations():
    operations = list_operations()

    operations_data = []
    for op in operations:
        operations_data.append(
            {
                "id": op.id,
                "label": op.label,
                "description": op.description,
                "categoryTags": [tag.value for tag in op.category_tags],
                "parameterSchema": [
                    {
                        "name": param.name,
                        "type": param.type,
                        "required": param.required,
                        "default": param.default,
                        "label": param.label,
                        "help": param.help,
                        "example": param.example,
                    }
                    for param in op.parameter_schema
                ],
                "requires": op.requires,
                "produces": op.produces,
            }
        )

    return jsonify(operations_data), 200


def _resolve_report_html_path(workflow: Workflow) -> Path:
    report_path = Path(get_report_path(workflow.state)).resolve()

    row = (
        db.session.query(WorkflowORM.folder_name)
        .filter_by(id=workflow.workflow_id)
        .one()
    )

    # The report must belong to this particular project.
    report_path.relative_to(project_directory(row.folder_name))

    return report_path


# vrátí informaci o live HTML reportu workflow
@app.route(
    "/workflow/<workflow_id>/report",
    methods=["GET"],
)
def get_workflow_report(workflow_id: str):

    workflow = load_workflow(workflow_id)

    if not workflow:
        return (
            jsonify(
                {"message": f"Workflow with ID:'{workflow_id}' " "does not exist."}
            ),
            404,
        )

    try:
        report_path = _resolve_report_html_path(workflow)
    except Exception as exc:
        return (
            jsonify({"message": f"Could not resolve workflow report: {exc}"}),
            500,
        )

    if not report_path.is_file():
        return (
            jsonify(
                {
                    "message": "HTML report has not been created yet.",
                    "expectedPath": str(report_path),
                }
            ),
            404,
        )

    # Read and close the disk file before sending the response.
    report_content = report_path.read_bytes()

    response = send_file(
        BytesIO(report_content),
        mimetype="text/html",
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route(
    "/workflow/<workflow_id>/report/freshness",
    methods=["GET"],
)
def get_workflow_report_freshness(workflow_id: str):

    workflow = load_workflow(workflow_id)

    if not workflow:
        return (
            jsonify(
                {"message": f"Workflow with ID:'{workflow_id}' " "does not exist."}
            ),
            404,
        )

    try:
        report_path = _resolve_report_html_path(workflow)
    except Exception as exc:
        return (
            jsonify({"message": f"Could not resolve workflow report: {exc}"}),
            500,
        )

    if not report_path.is_file():
        return (
            jsonify(
                {
                    "exists": False,
                    "message": "HTML report has not been created yet.",
                    "expectedPath": str(report_path),
                }
            ),
            404,
        )

    stat = report_path.stat()
    modified_utc = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

    return (
        jsonify(
            {
                "exists": True,
                "mtimeNs": stat.st_mtime_ns,
                "updatedAt": modified_utc,
            }
        ),
        200,
    )


# vrátí obrázek podle cesty
@app.route("/outputs/<path:filename>", methods=["GET"])
def serve_output_file(filename):
    output_root = OUTPUT_FOLDER.resolve()
    requested_path = (output_root / filename).resolve()

    try:
        requested_path.relative_to(output_root)
    except ValueError:
        abort(403)

    if not requested_path.is_file():
        return jsonify({"message": "Output file not found"}), 404

    return send_from_directory(output_root, filename)


# export metod i s jejich aktuálně nastavenými parametry
@app.route("/workflow/<workflow_id>/export", methods=["GET"])
def export_workflow(workflow_id: str):
    workflow = load_workflow(workflow_id)

    if not workflow:
        return (
            jsonify({"message": f"Workflow with ID:'{workflow_id}' does not exist."}),
            404,
        )

    # ops = [{"operation_id": step.operation_id} for step in workflow.definition.steps]
    ops = []
    for step in workflow.definition.steps:
        # if step.operation_id == "initializer_compound_discoverer":
        #     continue
        # else:
        #     ops.append({"operation_id": step.operation_id, "params": step.params})
        ops.append({"operation_id": step.operation_id, "params": step.params})

    payload = {"operations": ops}
    resp = jsonify(payload)
    resp.headers["Content-Disposition"] = (
        f"attachment; filename=workflow_{workflow_id}.json"
    )
    return resp, 200


# pomocná metoda pro import kroků, přidá kroky i s paramatry do workflow
def import_methods_from_file(workflow: Workflow, import_file):
    if not import_file or getattr(import_file, "filename", "") == "":
        raise ValueError("Uploaded import file is empty.")

    try:
        data = json.loads(import_file.read())
    except Exception as ex:
        raise ValueError(f"Invalid import JSON file: {ex}")

    ops = data.get("operations") or []
    if not isinstance(ops, list):
        raise ValueError("Invalid format: 'operations' must be a list.")

    created_steps = []

    for item in ops:
        if isinstance(item, dict):
            op_id = item.get("operation_id")
            op_params = item.get("params")
        else:
            raise ValueError("Invalid format: one operation must be a dictionary.")

        if not op_id:
            continue
        try:
            default_params = _get_default_operation_params(op_id)
        except KeyError:
            raise KeyError(f"Operation {op_id} does not exist.")

        if op_params is None:
            op_params = {}

        if not isinstance(op_params, dict):
            raise ValueError(
                f"Parameters for operation '{op_id}' must be a dictionary."
            )

        merged_params = default_params.copy()
        merged_params.update(op_params)

        step_id = str(uuid.uuid4())

        new_step = WorkflowStep(
            step_id=step_id,
            operation_id=op_id,
            params=merged_params,
        )

        workflow.definition.steps.append(new_step)
        created_steps.append({"step_id": step_id, "operation_id": op_id})

    return {"created_steps": created_steps}


if __name__ == "__main__":
    with app.app_context():
        db.create_all()

    try:
        app.run(
            debug=True,
            use_reloader=False,
            threaded=True,
        )
    finally:
        shutdown()
