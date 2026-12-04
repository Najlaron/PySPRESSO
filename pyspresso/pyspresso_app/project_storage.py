"""Project locations; analytical state remains in the application database."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import urlsplit

from flask import Blueprint, jsonify, request, send_file, abort

from pyspresso_app.config import APP_BASE_DIR, db


storage = Blueprint("storage", __name__)

DEFAULT_ROOT = (APP_BASE_DIR / "outputs").resolve()
MARKER = ".pyspresso-project.json"


def project_directory(folder_name):
    """Support both existing relative names and new absolute paths."""
    path = Path(folder_name).expanduser()

    return (
        path if path.is_absolute() else DEFAULT_ROOT / path
    ).resolve()


def parent_directory(value):
    path = Path(value or DEFAULT_ROOT).expanduser()

    if not path.is_absolute():
        raise ValueError("Please select an absolute parent-folder path.")

    path = path.resolve(strict=True)

    if not path.is_dir():
        raise ValueError("The selected path is not a folder.")

    return path


def write_project_marker(directory, workflow_id):
    (directory / MARKER).write_text(
        json.dumps({
            "format": "PySPRESSO-project",
            "version": 1,
            "id": workflow_id,
        }),
        encoding="utf-8",
    )


def reserve_project(parent, name, workflow_id):
    from pyspresso_app.core.workflow_models import WorkflowORM

    reserved_names = {
        "CON", "PRN", "AUX", "NUL",
        *[f"COM{i}" for i in range(1, 10)],
        *[f"LPT{i}" for i in range(1, 10)],
    }

    if (
        not name
        or name in {".", ".."}
        or name != name.strip()
        or name.endswith(".")
        or any(c in name for c in '<>:"/\\|?*')
        or any(ord(c) < 32 for c in name)
        or name.split(".")[0].upper() in reserved_names
    ):
        raise ValueError(
            "Please use a valid folder name without path separators."
        )

    target = parent_directory(parent) / name

    # Restart deletes the entire project directory.
    # Therefore, projects must not contain other projects.
    for (saved_name,) in db.session.query(WorkflowORM.folder_name).all():
        if not saved_name:
            continue

        other = project_directory(saved_name)

        if target.is_relative_to(other) or other.is_relative_to(target):
            raise ValueError(
                "This location overlaps an existing project. "
                "Choose another folder name or parent folder."
            )

    # Never silently reuse an existing directory.
    target.mkdir(exist_ok=False)

    try:
        write_project_marker(target, workflow_id)
    except Exception:
        target.rmdir()
        raise

    return target


@storage.get("/project-location")
def project_location():
    """Validate a location without listing its contents."""
    try:
        return jsonify(
            path=str(parent_directory(request.args.get("path")))
        )
    except (OSError, ValueError) as exc:
        return jsonify(message=str(exc)), 400

@storage.get("/workflow/<workflow_id>/artifact")
def project_artifact(workflow_id):
    """Serve a file only from this project's registered output directory."""
    from pyspresso_app.core.workflow_models import WorkflowORM

    row = (
        db.session.query(WorkflowORM.folder_name)
        .filter_by(id=workflow_id)
        .first()
    )

    if row is None:
        abort(404)

    root = project_directory(row.folder_name)
    value = request.args.get("path", "")

    if not value:
        abort(400)

    path = Path(value)

    if not path.is_absolute():
        # Existing operations can return outputs/project/figures/image.png.
        path = APP_BASE_DIR / path

    path = path.resolve()

    if not path.is_relative_to(root):
        abort(403)

    if not path.is_file():
        abort(404)

    return send_file(path, conditional=True, max_age=0)


_dialog_lock = threading.Lock()

@storage.post("/project-dialog")
def choose_native_path():
    # The window opens on the backend computer.
    # Only the local application should request it.
    local_hosts = {"localhost", "127.0.0.1", "::1"}
    origin = request.headers.get("Origin")

    if (
        request.remote_addr not in {"127.0.0.1", "::1"}
        or urlsplit(request.host_url).hostname not in local_hosts
        or (
            origin
            and urlsplit(origin).hostname not in local_hosts
        )
    ):
        return jsonify(
            message=(
                "Native folder selection is available only "
                "on the local computer."
            )
        ), 403

    if not request.is_json:
        return jsonify(message="A JSON request is required."), 415

    options = request.get_json(silent=True) or {}
    mode = options.get("mode")

    if mode not in {"create", "browse"}:
        return jsonify(message="Invalid dialog mode."), 400

    try:
        initial = parent_directory(options.get("initial"))
    except (OSError, ValueError):
        initial = DEFAULT_ROOT

    name = str(options.get("name") or "New project")

    if (
        any(c in name for c in '<>:"/\\|?*')
        or any(ord(c) < 32 for c in name)
    ):
        return jsonify(
            message="Please use a valid project folder name."
        ), 400

    if not _dialog_lock.acquire(blocking=False):
        return jsonify(
            message="A folder-selection window is already open."
        ), 409

    try:
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--native-dialog"]
        else:
            command = [
                sys.executable,
                "-m",
                "pyspresso_app.native_dialog",
            ]

        env = os.environ.copy()
        package_root = str(Path(__file__).resolve().parent.parent)

        env["PYTHONPATH"] = (
            package_root
            + os.pathsep
            + env.get("PYTHONPATH", "")
        )

        completed = subprocess.run(
            command,
            input=json.dumps({
                "mode": mode,
                "initial": str(initial),
                "name": name,
            }),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            cwd=APP_BASE_DIR,
            timeout=600,
            creationflags=(
                subprocess.CREATE_NO_WINDOW
                if os.name == "nt"
                else 0
            ),
        )

        if completed.returncode:
            raise RuntimeError(
                completed.stderr.strip()
                or "The dialog process failed."
            )

        result = json.loads(completed.stdout)

        if result.get("error"):
            raise RuntimeError(result["error"])

        if not result.get("path"):
            return jsonify(cancelled=True)

        selected = Path(result["path"]).resolve()

        if mode == "create":
            parent = parent_directory(str(selected.parent))

            return jsonify(
                cancelled=False,
                parent=str(parent),
                name=selected.name,
                path=str(selected),
            )

        return jsonify(
            cancelled=False,
            path=str(parent_directory(str(selected))),
        )

    except subprocess.TimeoutExpired:
        return jsonify(
            message=(
                "The selection window timed out. "
                "Please open it again."
            )
        ), 408

    except Exception as exc:
        return jsonify(
            message=f"Could not open the native dialog: {exc}"
        ), 500

    finally:
        _dialog_lock.release()