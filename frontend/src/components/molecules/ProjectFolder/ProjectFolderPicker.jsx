import { useEffect, useRef, useState } from "react"
import { API_BASE_URL } from "../../../config"

const STORAGE_KEY = "pyspresso:lastProjectParent"

async function readJson(url, signal) {
    const response = await fetch(API_BASE_URL + url, { signal })
    const data = await response.json()

    if (!response.ok) {
        throw new Error(data.message || "Could not read folder.")
    }

    return data
}

export function useProjectFolder() {
    const [folder, setFolder] = useState("")
    const [folderError, setFolderError] = useState("")

    useEffect(() => {
        const controller = new AbortController()

        async function initialize() {
            let saved = ""

            try {
                saved = localStorage.getItem(STORAGE_KEY) || ""
            } catch {}

            try {
                let data

                try {
                    data = await readJson(
                        `/project-location?path=${encodeURIComponent(saved)}`,
                        controller.signal
                    )
                } catch (error) {
                    if (error.name === "AbortError" || !saved) throw error

                    // The remembered folder may have been removed or disconnected.
                    data = await readJson(
                        "/project-location",
                        controller.signal
                    )
                }

                setFolder(data.path)
            } catch (error) {
                if (error.name !== "AbortError") {
                    setFolderError(error.message)
                }
            }
        }

        initialize()
        return () => controller.abort()
    }, [])

    function chooseFolder(path) {
        setFolder(path)
        setFolderError("")

        try {
            localStorage.setItem(STORAGE_KEY, path)
        } catch {}
    }

    return { folder, chooseFolder, folderError }
}

export default function ProjectFolderPicker({
    value,
    onChange,
    disabled = false,
    mode = "browse",
    name = "",
    onBusyChange,
}) {
    const [busy, setBusy] = useState(false)
    const [error, setError] = useState("")
    const busyRef = useRef(false)

    const fullPath = mode === "create" && value
        ? `${value.replace(/[\\/]+$/, "")}/${name || "New project"}`
        : value

    async function openDialog() {
        if (busyRef.current || disabled || !value) return

        busyRef.current = true
        setBusy(true)
        setError("")
        onBusyChange?.(true)

        try {
            const response = await fetch(
                API_BASE_URL + "/project-dialog",
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json",
                    },
                    body: JSON.stringify({
                        mode,
                        initial: value,
                        name,
                    }),
                }
            )

            const result = await response.json()

            if (!response.ok) {
                throw new Error(
                    result.message || "Could not open folder selection."
                )
            }

            if (!result.cancelled) {
                if (mode === "create") {
                    onChange(result.parent, result.name)
                } else {
                    onChange(result.path)
                }
            }
        } catch (error) {
            setError(error.message)
        } finally {
            busyRef.current = false
            setBusy(false)
            onBusyChange?.(false)
        }
    }

    return (
        <div>
            <button
                type="button"
                disabled={disabled || busy || !value}
                onClick={openDialog}
                className="w-full break-all rounded-lg border border-crema/50 bg-light-foam px-4 py-3 text-left text-espresso hover:bg-crema/15 disabled:opacity-50"
            >
                <span className="block">
                    {fullPath || "Loading location…"}
                </span>

                <span className="mt-1 block text-sm underline">
                    {busy
                        ? "Selection window is open…"
                        : "Browse…"}
                </span>
            </button>

            {error && (
                <p
                    role="alert"
                    className="mt-2 text-sm text-red-700"
                >
                    {error}
                </p>
            )}
        </div>
    )
}