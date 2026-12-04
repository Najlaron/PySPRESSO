import { useState, useEffect } from "react"
import { useNavigate } from "react-router-dom"
import WorkflowCard from "../components/molecules/WorkflowList/WorkflowCard"
import ErrorAlert from "../components/molecules/WorkflowLayout/ErrorAlert"
import useConfirmation from "../hooks/useConfirmation"
import { formatNetworkError } from "../utils/helpers"
import { API_BASE_URL } from "../config"
import ProjectFolderPicker, {useProjectFolder,} from "../components/molecules/ProjectFolder/ProjectFolderPicker"

// zobrazení existujících workflow
function WorkflowsList() {
    const navigate = useNavigate()
    const {
        folder: parentFolder,
        chooseFolder,
        folderError,
    } = useProjectFolder()
    const { confirm, confirmationDialog } = useConfirmation()
    const [workflows, setWorkflows] = useState(null)
    const [selectedWorkflow, setSelectedWorkflow] = useState(null)
    const [isLoading, setIsLoading] = useState(false)
    const [loadingError, setLoadingError] = useState(null)

    //Delete
    const [isDeleting, setIsDeleting] = useState(false)
    const [deleteError, setDeleteError] = useState(false)
    const [deleteSucces, setDeleteSuccess] = useState(null)

    // načítá nová workflow
    useEffect(() => {
        if (!parentFolder) return

        const controller = new AbortController()

        setIsLoading(true)
        setLoadingError(null)
        setSelectedWorkflow(null)
        setWorkflows(null)

        async function loadWorkflows() {
            try {
                const response = await fetch(
                    API_BASE_URL +
                        `/workflows?summary=1&parent=${encodeURIComponent(parentFolder)}`,
                    { signal: controller.signal }
                )

                const data = await response.json()

                if (!response.ok) {
                    throw new Error(
                        data.message || "Could not load projects."
                    )
                }

                setWorkflows(data)
            } catch (error) {
                if (error.name !== "AbortError") {
                    setLoadingError(formatNetworkError(error))
                }
            } finally {
                if (!controller.signal.aborted) {
                    setIsLoading(false)
                }
            }
        }

        loadWorkflows()

        return () => controller.abort()
    }, [parentFolder])
    // kurzor točícího se kolečka v případě vykonávání nějaké akce (mazání workflow)
    useEffect(() => {
        if (isDeleting) {
            document.body.classList.add("app-busy-cursor")
        } else {
            document.body.classList.remove("app-busy-cursor")
        }

        return () => {
            document.body.classList.remove("app-busy-cursor")
        }
    }, [isDeleting])

    // auto-hide u úspěšného odstranění
    useEffect(() => {
        if (!deleteSucces) return
        const timeout = setTimeout(() => setDeleteSuccess(null), 3000)
        return () => clearTimeout(timeout)
    }, [deleteSucces])

    // auto-hide u chyby při odstranění
    useEffect(() => {
        if (!deleteError) return
        const timeout = setTimeout(() => setDeleteError(false), 3000)
        return () => clearTimeout(timeout)
    }, [deleteError])

    // odstraní workflow
    async function handleDeleteWorkflow(workflowId) {
        if (isDeleting) return

        const project = workflows?.find(
            item => item.id === workflowId
        )

        const accepted = await confirm({
            title: "Delete project?",
            projectName: project?.workflow_name || "Selected project",
            description:
                "This project, its saved analysis state, uploaded input copies and generated results will be permanently deleted, freeing the disk space they occupy.\n\nYour original source files will be kept.",
            confirmLabel: "Delete project",
            tone: "danger",
        })

        if (!accepted) return

        setIsDeleting(true)

        try {
            const response = await fetch(
                API_BASE_URL + `/workflow/${workflowId}/delete`,
                {
                    method: "DELETE",
                    headers: {
                        "Content-Type": "application/json",
                    },
                    body: JSON.stringify({ confirm: true }),
                }
            )

            const data = await response.json()

            if (!response.ok) {
                setDeleteError(
                    data?.message ?? "Failed to delete workflow."
                )
                return
            }

            setWorkflows(current =>
                current.filter(item => item.id !== workflowId)
            )

            setSelectedWorkflow(current =>
                current === workflowId ? null : current
            )

            setDeleteSuccess("Workflow was successfully deleted")
        } catch (err) {
            setDeleteError(formatNetworkError(err))
        } finally {
            setIsDeleting(false)
        }
    }
    const selectedProject = workflows?.find(
        item => item.id === selectedWorkflow
    )

    const canOpenSelectedProject = Boolean(
        selectedProject &&
        selectedProject.output_folder_status === "available"
    )
        return (
        <div className="p-8 bg-foam min-h-screen">
            {confirmationDialog}

            <h1 className="text-4xl font-bold mb-ds-lg text-center text-noir">
                Choose from existing workflows
            </h1>

            <div className="mx-auto mb-6 max-w-2xl">
                <p className="mb-2 font-medium text-noir">
                    Search location
                </p>

                <ProjectFolderPicker
                    value={parentFolder}
                    onChange={chooseFolder}
                    disabled={isDeleting}
                />

                {(folderError || loadingError) && (
                    <p role="alert" className="mt-2 text-red-700">
                        {folderError || loadingError}
                    </p>
                )}
            </div>

            {deleteSucces && (
                <div className="fixed top-ds-lg left-1/2 transform -translate-x-1/2 z-40">
                    <div className="mb-ds-md p-ds-md border border-green-200 bg-green-100 text-green-800 rounded-lg max-w-xl mx-auto text-center text-xl">
                        {deleteSucces}
                    </div>
                </div>
            )}

            {deleteError && (
                <div className="fixed top-ds-lg left-1/2 transform -translate-x-1/2 z-40">
                    <ErrorAlert
                        message={deleteError}
                        className="mb-ds-md p-ds-md rounded-lg max-w-xl mx-auto text-center"
                        onDismiss={() => setDeleteError(false)}
                    />
                </div>
            )}

            {isLoading && (
                <div className="flex justify-center flex-col items-center gap-ds-sm">
                    <div className="loader"></div>
                    <h2 className="text-noir/70 text-2xl font-semibold">Loading workflows</h2>
                </div>
            )}

            {!isLoading && workflows?.length === 0 && (
                <h2 className="text-xl text-noir/50 text-center italic">You don't have any workflows saved</h2>
            )}

            {!isLoading && workflows?.length > 0 && (
                <div className="flex flex-col gap-ds-md items-center">
                    <div className="mb-8 flex flex-col gap-ds-md">
                        {workflows?.map((workflow) => (
                            <WorkflowCard
                                key={workflow.id}
                                workflow={workflow}
                                isSelected={workflow.id === selectedWorkflow}
                                onClick={() => setSelectedWorkflow(workflow.id === selectedWorkflow ? null : workflow.id)} // možnost odkliknutí
                                onDelete={() => handleDeleteWorkflow(workflow.id)}
                                isDeleting={isDeleting}
                            />
                        ))}
                    </div>
                    <button
                        type="button"
                        disabled={!canOpenSelectedProject || isDeleting}
                        className={`bg-grounds text-foam rounded-4xl py-ds-md w-50 text-2xl font-semibold ${
                            !canOpenSelectedProject || isDeleting
                                ? "opacity-85 cursor-not-allowed"
                                : "cursor-pointer transition duration-300 hover:bg-noir/90"
                        }`}
                        onClick={() => {
                            if (!canOpenSelectedProject || isDeleting) return

                            navigate(`/workflow/${selectedWorkflow}`)
                        }}
                    >
                        Continue
                    </button>
                </div>
            )}
        </div>
    )
}

export default WorkflowsList