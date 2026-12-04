import json
import sys


def main():
    root = None

    try:
        import tkinter as tk
        from tkinter import filedialog

        options = json.load(sys.stdin)

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()

        if options["mode"] == "create":
            # Returns a path only. It does not create or open a file.
            selected = filedialog.asksaveasfilename(
                parent=root,
                title="Choose location and name for the project folder",
                initialdir=options["initial"],
                initialfile=options["name"],
                defaultextension="",
                filetypes=[
                    ("Project folder name (no file is saved)", "*")
                ],
                confirmoverwrite=False,
            )
        else:
            selected = filedialog.askdirectory(
                parent=root,
                title="Choose folder containing PySPRESSO projects",
                initialdir=options["initial"],
                mustexist=True,
            )

        result = {"path": selected or ""}

    except Exception as exc:
        result = {"error": str(exc)}

    finally:
        if root is not None:
            root.destroy()

    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()