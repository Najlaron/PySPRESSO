import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import uuid

from flask import Blueprint, g, jsonify, request

from pyspresso_app.config import (
    APP_BASE_DIR,
    UPLOADS_BASE_DIR,
    db,
)
from pyspresso_app.core.workflow_models import (
    Workflow,
    WorkflowORM,
    WorkflowStep,
)
from pyspresso_app.project_storage import (
    project_directory,
    write_project_marker,
    MARKER,
)
from pyspresso_app.core.html_reporter import (
    configure_report,
    get_workflow_report_file_name,
)
from pyspresso_app.core.json_utils import json_safe


controls = Blueprint("controls", __name__)

_lock = threading.RLock()
_active = None
_tokens = {}

OUTPUTS = APP_BASE_DIR / "outputs"
UPLOADS = UPLOADS_BASE_DIR / "uploads"

def execution_payload(workflow_id):
    with _lock:
        run = (
            _active
            if _active and _active["workflow_id"] == workflow_id
            else None
        )

        return {
            "run_token": _tokens.setdefault(
                workflow_id, uuid.uuid4().hex
            ),
            "execution": None if run is None else {
                "id": run["id"],
                "mode": run["mode"],
                "step_id": run["step_id"],
                "completed": run["completed"],
            },
        }

def project_payload(workflow_id):
    with _lock:
        db.session.remove()
        row = db.session.get(WorkflowORM, workflow_id)

        return None if row is None else {
            **row.to_dict(),
            **execution_payload(workflow_id),
        }

@controls.before_app_request
def guard_changes():
    if request.endpoint == "storage.choose_native_path":
        return

    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return

    _lock.acquire()
    g.project_lock = True

    if _active is None:
        return

    args = request.view_args or {}
    same_project = (
        args.get("workflow_id") == _active["workflow_id"]
    )
    endpoint = request.endpoint

    if same_project and endpoint == "controls.restart_workflow":
        return

    if same_project and _active["mode"] == "single":
        # Adding appends a new pending operation.
        if endpoint in {"add_workflow_step", "update_description"}:
            return

        if endpoint in {"delete_step", "update_step_parameters"}:
            row = db.session.get(
                WorkflowORM, _active["workflow_id"]
            )

            step = next(
                (
                    item
                    for item in row.definition["steps"]
                    if item["step_id"] == args.get("step_id")
                ),
                None,
            )

            if step and step["step_id"] not in _active["protected"]:
                return

        if endpoint == "reorder_workflow_steps":
            row = db.session.get(
                WorkflowORM, _active["workflow_id"]
            )

            current = [
                item["step_id"]
                for item in row.definition["steps"]
            ]
            proposed = (
                request.get_json(silent=True) or {}
            ).get("stepIds")

            if (
                isinstance(proposed, list)
                and all(isinstance(item, str) for item in proposed)
                and len(proposed) == len(current)
                and set(proposed) == set(current)
                and all(
                    proposed[index] == step_id
                    for index, step_id in enumerate(current)
                    if step_id in _active["protected"]
                )
            ):
                return

    return jsonify(
        message=(
            "This change is locked during execution. "
            "You can use Restart to stop and reset the analysis."
        )
    ), 409

@controls.teardown_app_request
def release_lock(error=None):
    if g.pop("project_lock", False):
        _lock.release()

@controls.get("/workflow/<workflow_id>/execution")
def get_execution(workflow_id):
    return jsonify(execution_payload(workflow_id))

def _directories(row):
    name = row.folder_name or ""

    if not name:
        raise ValueError("Missing project folder.")

    external = Path(name).is_absolute()

    raw_output = Path(name) if external else OUTPUTS / name
    raw_uploads = UPLOADS / (row.id if external else name)

    if not external and (
        name in {".", ".."}
        or "/" in name
        or "\\" in name
    ):
        raise ValueError("Invalid legacy project folder.")

    for path in (raw_output, raw_uploads):
        if (
            path.is_symlink()
            or getattr(path, "is_junction", lambda: False)()
        ):
            raise ValueError(
                "Linked project directories cannot be removed."
            )

    output = raw_output.resolve()
    uploads = raw_uploads.resolve()

    if output == output.parent or output == OUTPUTS.resolve():
        raise ValueError(
            "Cannot delete a root or shared outputs directory."
        )

    if uploads.parent != UPLOADS.resolve():
        raise ValueError("Invalid uploads directory.")

    if external and output.exists():
        marker = json.loads(
            (output / MARKER).read_text(encoding="utf-8")
        )

        if (
            marker.get("format") != "PySPRESSO-project"
            or marker.get("id") != row.id
        ):
            raise ValueError(
                "This directory does not belong to this project."
            )

    for other in WorkflowORM.query.filter(
        WorkflowORM.id != row.id
    ).all():
        if other.folder_name:
            other_output = project_directory(other.folder_name)

            if (
                output.is_relative_to(other_output)
                or other_output.is_relative_to(output)
            ):
                raise ValueError(
                    "Another project overlaps this directory."
                )

        for value in (other.state or {}).get("files", {}).values():
            path = (UPLOADS_BASE_DIR / value).resolve()

            if (
                path.is_relative_to(uploads)
                or path.is_relative_to(output)
            ):
                raise ValueError(
                    "Another project uses files in this directory."
                )

    for value in (row.state or {}).get("files", {}).values():
        if (UPLOADS_BASE_DIR / value).resolve().is_relative_to(output):
            raise ValueError(
                "An input file is inside the output directory."
            )

    return output, uploads

def _stop(run):
    """Caller holds _lock. Remove outputs only after this returns."""
    process = run.get("process")

    if process is not None:
        if os.name == "nt" and process.poll() is None:
            command = (
                Path(os.environ["SystemRoot"])
                / "System32"
                / "taskkill.exe"
            )

            result = subprocess.run(
                [
                    str(command),
                    "/PID", str(process.pid),
                    "/T", "/F",
                ],
                capture_output=True,
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )

            if result.returncode and process.poll() is None:
                raise RuntimeError(
                    "Windows could not stop the operation; "
                    "outputs were not deleted."
                )

        elif os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        process.wait(timeout=10)


def shutdown():
    global _active

    with _lock:
        if _active:
            _stop(_active)
            _active = None

@controls.delete("/workflow/<workflow_id>/delete")
def delete_workflow(workflow_id):
    if (request.get_json(silent=True) or {}).get("confirm") is not True:
        return jsonify(message="Confirm deletion first."), 400

    row = db.session.get(WorkflowORM, workflow_id)

    if row is None:
        return jsonify(message="Project not found."), 404

    try:
        output, uploads = _directories(row)

        for folder in (output, uploads):
            if folder.exists():
                shutil.rmtree(folder)

        db.session.delete(row)
        db.session.commit()

        _tokens.pop(workflow_id, None)

        return jsonify(message="Project deleted.")

    except Exception as exc:
        db.session.rollback()

        return jsonify(
            message=(
                "Deletion was not completed; "
                f"some files may already be removed. {exc}"
            )
        ), 409

@controls.post("/workflow/<workflow_id>/restart")
def restart_workflow(workflow_id):
    global _active

    if (request.get_json(silent=True) or {}).get("confirm") is not True:
        return jsonify(message="Confirm restarting first."), 400

    row = db.session.get(WorkflowORM, workflow_id)

    if row is None:
        return jsonify(message="Project not found."), 404

    try:
        output, _ = _directories(row)

        fresh = Workflow(
            workflow_id=row.id,
            name=row.workflow_name,
            pyspresso_version=row.pyspresso_version,
        )

        # Use the CURRENT saved definition, including concurrent edits.
        fresh.definition.steps = [
            WorkflowStep(
                step_id=step["step_id"],
                operation_id=step["operation_id"],
                params=copy.deepcopy(step.get("params", {})),
                enabled=step.get("enabled", True),
            )
            for step in row.definition["steps"]
        ]

        fresh.state.files = copy.deepcopy(
            (row.state or {}).get("files", {})
        )

        fresh.state.main_folder = str(output)

        fresh.state.report_file_name = (
            row.report_file_name
            or get_workflow_report_file_name(row.workflow_name)
        )
        fresh.state.report_html_url = (
            f"/workflow/{workflow_id}/report"
        )

        # Stop writing before clearing generated files.
        if _active:
            _stop(_active)
            _active = None

        # Invalidate execution requests from before this restart.
        _tokens[workflow_id] = uuid.uuid4().hex

        if output.exists():
            shutil.rmtree(output)

        output.mkdir(parents=True, exist_ok=True)

        if Path(row.folder_name).is_absolute():
            write_project_marker(output, row.id)

        configure_report(
            fresh.state,
            workflow_name=row.workflow_name,
        )

        row.definition = json_safe(fresh.definition.to_dict())
        row.state = json_safe(fresh.state.to_dict())

        db.session.commit()

        return jsonify(
            message="Analysis restarted.",
            workflow={
                **row.to_dict(),
                **execution_payload(workflow_id),
            },
        )

    except Exception as exc:
        db.session.rollback()

        return jsonify(
            message=(
                "Restart was not completed. Some files may already "
                "be removed; resolve the error and retry Restart "
                f"before continuing. {exc}"
            )
        ), 409

class Cancelled(Exception):
    pass

def _run_step(run, step_id):
    directory = None
    process = None

    try:
        with _lock:
            if _active is not run:
                raise Cancelled()

            db.session.remove()
            row = db.session.get(
                WorkflowORM, run["workflow_id"]
            )

            run["step_id"] = step_id

            payload = {
                "workflow_id": row.id,
                "name": row.workflow_name,
                "definition": row.definition,
                "state": row.state,
                "step_id": step_id,
            }

            root = APP_BASE_DIR / "instance" / "operation_jobs"
            root.mkdir(parents=True, exist_ok=True)

            directory = Path(
                tempfile.mkdtemp(prefix="run-", dir=root)
            )

            (directory / "input.json").write_text(
                json.dumps(payload, allow_nan=False),
                encoding="utf-8",
            )

            if getattr(sys, "frozen", False):
                command = [
                    sys.executable,
                    "--operation-worker",
                    str(directory),
                ]
            else:
                command = [
                    sys.executable,
                    "-m",
                    "pyspresso_app.operation_worker",
                    str(directory),
                ]

            env = os.environ.copy()
            env["PYTHONPATH"] = (
                str(Path(__file__).resolve().parent.parent)
                + os.pathsep
                + env.get("PYTHONPATH", "")
            )

            with (directory / "worker.log").open(
                "w", encoding="utf-8"
            ) as log:
                process = subprocess.Popen(
                    command,
                    cwd=APP_BASE_DIR,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name != "nt"),
                    creationflags=(
                        subprocess.CREATE_NO_WINDOW
                        if os.name == "nt"
                        else 0
                    ),
                )

            run["process"] = process
            db.session.remove()

        # No control lock is held during the calculation.
        process.wait()

        with _lock:
            if _active is not run:
                raise Cancelled()

            result_file = directory / "result.json"

            if process.returncode != 0 or not result_file.exists():
                log = (directory / "worker.log").read_text(
                    encoding="utf-8",
                    errors="replace",
                )
                raise RuntimeError(
                    "Operation worker failed. " + log[-2000:]
                )

            result = json.loads(
                result_file.read_text(encoding="utf-8")
            )

            if "error" in result:
                raise RuntimeError(result["error"])

            # Reload the definition after concurrent editor changes.
            db.session.remove()
            row = db.session.get(
                WorkflowORM, run["workflow_id"]
            )

            definition = copy.deepcopy(row.definition)

            current = next(
                step
                for step in definition["steps"]
                if step["step_id"] == step_id
            )

            completed = result["step"]

            # Merge only this operation's execution information.
            for key in (
                "status",
                "valid",
                "messages",
                "warnings",
                "output_summary",
            ):
                current[key] = completed[key]

            row.definition = definition
            row.state = result["state"]

            db.session.commit()

            run["completed"] += 1

            return completed

    finally:
        with _lock:
            if run.get("process") is process:
                run["process"] = None

        if directory and (
            process is None or process.poll() is not None
        ):
            shutil.rmtree(directory, ignore_errors=True)


def _execute(workflow_id, step_id=None):
    global _active

    row = db.session.get(WorkflowORM, workflow_id)

    if row is None:
        return jsonify(message="Project not found."), 404

    submitted_token = (
        request.get_json(silent=True) or {}
    ).get("runToken")

    if submitted_token != execution_payload(workflow_id)["run_token"]:
        return jsonify(
            message=(
                "This request belongs to an older analysis. "
                "Reload the project."
            )
        ), 409

    steps = row.definition["steps"]

    if step_id is not None:
        index = next(
            (
                index
                for index, step in enumerate(steps)
                if step["step_id"] == step_id
            ),
            None,
        )

        if index is None:
            return jsonify(message="Operation not found."), 404

        ids = [step_id]

        protected = {
            step["step_id"]
            for position, step in enumerate(steps)
            if position <= index or step["status"] == "done"
        }

    else:
        ids = [
            step["step_id"]
            for step in steps
            if step["status"] != "done"
            and step.get("enabled", True)
        ]

        protected = {
            step["step_id"]
            for step in steps
        }

    if not ids:
        return jsonify(
            message="No pending enabled operations."
        ), 400

    run = {
        "id": uuid.uuid4().hex,
        "workflow_id": workflow_id,
        "mode": "single" if step_id is not None else "all",
        "step_id": ids[0],
        "completed": 0,
        "protected": protected,
        "process": None,
    }

    _active = run

    db.session.remove()
    release_lock()

    try:
        last = None

        for current_id in ids:
            last = _run_step(run, current_id)

            if last["status"] != "done":
                break

        return jsonify(
            message="Execution finished.",
            stepMessage=last["messages"],
            stepOperationId=last["operation_id"],
            stepStatus=last["status"],
        )

    except Cancelled:
        return jsonify(
            message="Execution cancelled by Restart.",
            cancelled=True,
        ), 409

    except Exception as exc:
        db.session.rollback()
        return jsonify(message=str(exc)), 500

    finally:
        with _lock:
            if _active is run:
                _active = None


@controls.post("/workflow/<workflow_id>/step/<step_id>/run")
def execute_step(workflow_id, step_id):
    return _execute(workflow_id, step_id)


@controls.post("/workflow/<workflow_id>/run_all")
def execute_all(workflow_id):
    return _execute(workflow_id)
