"""Execute one operation without starting the web server."""

import json
from pathlib import Path
import sys
import traceback


def main():
    directory = Path(sys.argv[-1])

    try:
        # Initialize configuration and the operation registry first.
        from pyspresso_app.config import APP_BASE_DIR
        from pyspresso_app.core.workflow_models import (
            Workflow,
            WorkflowDefinition,
            WorkflowState,
        )
        from pyspresso_app.core.executor import run_step
        from pyspresso_app.core.json_utils import json_safe

        payload = json.loads(
            (directory / "input.json").read_text(
                encoding="utf-8"
            )
        )

        workflow = Workflow(
            workflow_id=payload["workflow_id"],
            name=payload["name"],
        )

        workflow.definition = WorkflowDefinition.from_dict(
            payload["definition"]
        )
        workflow.state = WorkflowState.from_dict(
            payload["state"]
        )

        step = next(
            item
            for item in workflow.steps
            if item.step_id == payload["step_id"]
        )

        step = run_step(workflow, step)

        result = json_safe({
            "state": workflow.state.to_dict(),
            "step": step.to_dict(),
        })

    except Exception as exc:
        traceback.print_exc()
        result = {"error": str(exc)}

    temporary = directory / "result.tmp"
    temporary.write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(directory / "result.json")


if __name__ == "__main__":
    main()