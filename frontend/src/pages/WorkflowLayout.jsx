import { useState, useEffect, useRef } from "react"
import { useParams, useNavigate } from "react-router-dom"
import WorkflowSidebar from "../components/organisms/Layouts/WorkflowSidebar"
import WorkflowContent from "../components/organisms/Layouts/WorkflowContent"
import WorkflowError from "../components/organisms/WorkflowLayout/WorkflowError"
import useConfirmation from "../hooks/useConfirmation"
import { formatNetworkError } from "../utils/helpers"
import { API_BASE_URL } from "../config"

function WorkflowLayout() {
    const { workflowId } = useParams()
    const navigate = useNavigate()
    const { confirm, confirmationDialog } = useConfirmation()
    const [workflow, setWorkflow] = useState(null)
    const [error, setError] = useState("")
    const [workflowLoadErrror, setWorkflowLoadError] = useState(null)
    const [operations, setOperations] = useState([])
    const [searchQuery, setSearchQuery] = useState("")
    const [selectedCategories, setSelectedCategories] = useState([])
    const [selectedStep, setSelectedStep] = useState(null)
    const [isRunning, setIsRunning] = useState(false)
    const [isAllStepsRunning, setIsAllStepsRunning] = useState(false)
    const [isWorkflowLoading, setIsWorkflowLoading] = useState(false)
    const [runningStepId, setRunningStepId] = useState(null)
    const [isStepDeleting, setIsStepDeleting] = useState(false)
    const [addedOperationId, setAddedOperationId] = useState(null)
    const [stepExecutionMessage, setStepExecutionMessage] = useState(null)
    const [executeFailed, setExecuteFailed] = useState(false)
    const reorderPromiseRef = useRef(Promise.resolve())
    const parameterSubmitPromiseRef = useRef(Promise.resolve())

    const [execution, setExecution] = useState(null)
    const [projectAction, setProjectAction] = useState(null)
    const [restartCount, setRestartCount] = useState(0)

    const runEpochRef = useRef(0)
    const runRequestRef = useRef(false)
    const projectActionRef = useRef(false)
    const refreshRequestRef = useRef(0)
    const executionRef = useRef(null)

    const executionBusy =
        isRunning ||
        isAllStepsRunning ||
        Boolean(execution)

    const allLocked =
        isAllStepsRunning ||
        execution?.mode === "all"

    const activeStepId =
        execution?.step_id ||
        runningStepId

    const editingBusy = Boolean(
        projectAction ||
        isWorkflowLoading ||
        isStepDeleting ||
        addedOperationId
    )

    const canAddOperation =
        !editingBusy &&
        !allLocked

    const isBusy = editingBusy

    function canEditStep(step) {
        if (
            !step ||
            projectAction ||
            isWorkflowLoading ||
            allLocked
        ) {
            return false
        }

        if (!executionBusy) return true

        const steps = workflow?.definition?.steps || []

        const activeIndex = steps.findIndex(
            item => item.step_id === activeStepId
        )

        const index = steps.findIndex(
            item => item.step_id === step.step_id
        )

        return (
            activeIndex >= 0 &&
            index > activeIndex &&
            step.status !== "done"
        )
    }

    function applyExecution(value) {
        executionRef.current = value
        setExecution(value)
    }

    // kurzor točícího se kolečka v případě vykonávání akce
    // (přidávání metody, spouštění metody/metod, mazání metody)
    useEffect(() => {
        if (isBusy) {
            document.body.classList.add("app-busy-cursor")
        } else {
            document.body.classList.remove("app-busy-cursor")
        }

        return () => {
            document.body.classList.remove("app-busy-cursor")
        }
    }, [isBusy])

    // při změně ID v url načte nové workflow a všechny metody
    useEffect(() => {
        // načte workflow podle ID
        async function loadWorkflow() {
            setIsWorkflowLoading(true)

            try {
                const response = await fetch(API_BASE_URL + `/workflow/id/${workflowId}`)
                const data = await response.json()

                if (!response.ok) {
                    setWorkflowLoadError("not-found")
                    return
                }

                setWorkflow(data)
                applyExecution(data.execution)
                setWorkflowLoadError(null)
            } catch (err) {
                setWorkflowLoadError("network")
            } finally {
                setIsWorkflowLoading(false)
            }
        }

        // pro vyhledávání se načtou všechny operace
        async function loadOperations() {
            try {
                const response = await fetch(API_BASE_URL + "/operations")
                const data = await response.json()

                if (!response.ok) {
                    setError(data?.message ?? "Failed to load available operations from server.")
                    return
                }

                setOperations(data)
                setError(null)
            } catch (err) {
                setError(err?.message ?? "Network error while fetching operations.")
            }
        }

        loadWorkflow()
        loadOperations()
    }, [workflowId])

    // kategorie, jejichž metody nelze zařadit do workflow
    const blockedCategories = new Set(["io", "initialization"])

    // všechny kategorie metod, použito pro filtrování mezi metodami při přidávání
    const categories = Array.from(
        new Set(
            operations
                .flatMap((op) => op?.categoryTags ?? [])
                .map((tag) => String(tag).trim())
                .filter(Boolean)
                .filter((tag) => !blockedCategories.has(tag.toLowerCase()))
        )
    ).sort((a, b) => a.localeCompare(b))

    // vrací pouze ty metody, které obsahují zadaný výraz ze search baru
    // a zároveň obsahují všechny zvolené kategorie (pokud jsou vybrané)
    const filteredOperations = operations.filter((op) => {
        const query = searchQuery.toLowerCase().trim()
        const selectedCategoriesNormalized = selectedCategories
            .map((category) => String(category).toLowerCase().trim())
            .filter(Boolean)

        const labelMatch = op.label.toLowerCase().includes(query)
        const categoryTags = (op?.categoryTags ?? []).map((tag) => String(tag).toLowerCase().trim())
        const hasBlockedCategory = categoryTags.some((tag) => blockedCategories.has(tag))
        const categoryMatch =
            selectedCategoriesNormalized.length === 0
                ? true
                : selectedCategoriesNormalized.every((category) => categoryTags.includes(category))

        return !hasBlockedCategory && labelMatch && categoryMatch
    })

    // funkce pro obnovu workflow
    async function refreshWorkflow(
        epoch = runEpochRef.current
    ) {
        const requestId = ++refreshRequestRef.current

        try {
            const response = await fetch(
                `${API_BASE_URL}/workflow/id/${workflowId}`
            )
            const data = await response.json()

            if (
                epoch !== runEpochRef.current ||
                requestId !== refreshRequestRef.current
            ) {
                return null
            }

            if (!response.ok) {
                throw new Error(
                    data.message || "Could not load project."
                )
            }

            setWorkflow(data)
            applyExecution(data.execution)

            return data
        } catch (err) {
            if (epoch === runEpochRef.current) {
                setError(formatNetworkError(err))
            }

            return null
        }
    }

    useEffect(() => {
        let stopped = false
        let checking = false

        const timer = setInterval(async () => {
            if (checking || projectActionRef.current) return

            checking = true
            const epoch = runEpochRef.current

            try {
                const response = await fetch(
                    `${API_BASE_URL}/workflow/${workflowId}/execution`
                )
                const data = await response.json()

                if (
                    stopped ||
                    epoch !== runEpochRef.current ||
                    !response.ok
                ) {
                    return
                }

                const previous = executionRef.current
                applyExecution(data.execution)

                if (
                    previous &&
                    (
                        !data.execution ||
                        previous.completed !== data.execution.completed
                    )
                ) {
                    await refreshWorkflow(epoch)
                }
            } catch {
                // Normal action requests display connection errors.
            } finally {
                checking = false
            }
        }, 1500)

        return () => {
            stopped = true
            clearInterval(timer)
        }
    }, [workflowId])

    // pokud se zrovna nastavují parametry, zavolá se, aby nedošlo k přerušení nastavování
    function registerParametersSubmitPromise(submitPromise) {
        parameterSubmitPromiseRef.current = Promise.resolve(submitPromise).catch(() => null)
    }

    // metoda pro přidání kroku do workflow
    async function handleAddStep(operation) {
        if (!canAddOperation || projectActionRef.current) return

        await parameterSubmitPromiseRef.current

        setAddedOperationId(operation.id)
        await reorderPromiseRef.current // čeká se na dokončení změny pořadí

        const stepData = {
            operationId: operation.id
        }

        try {
            const response = await fetch(API_BASE_URL + `/workflow/${workflowId}/step`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(stepData),
            })

            const data = await response.json()

            if (!response.ok) {
                setError(data?.message ?? "Failed to add step to workflow.")
                return
            }

            await refreshWorkflow()
            setSearchQuery("")
        } catch (err) {
            setError(formatNetworkError(err))
        } finally {
            setAddedOperationId(null)
        }
    }

    // metoda pro vykonání kroku
    async function handleRun(stepId = null) {
        if (
            runRequestRef.current ||
            executionBusy ||
            editingBusy ||
            projectActionRef.current
        ) {
            return
        }

        runRequestRef.current = true

        const epoch = runEpochRef.current
        const stale = () => epoch !== runEpochRef.current

        setSelectedStep(null)
        setIsRunning(true)
        setIsAllStepsRunning(stepId === null)
        setRunningStepId(stepId)
        setError("")

        try {
            await parameterSubmitPromiseRef.current
            await reorderPromiseRef.current

            if (stale()) return

            const suffix = stepId === null
                ? "run_all"
                : `step/${stepId}/run`

            const response = await fetch(
                `${API_BASE_URL}/workflow/${workflowId}/${suffix}`,
                {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json",
                    },
                    body: JSON.stringify({
                        runToken: workflow.run_token,
                    }),
                }
            )

            const data = await response.json()

            if (stale()) return

            if (!response.ok) {
                throw new Error(
                    data.message || "Execution failed."
                )
            }

            const operation = operations.find(
                item => item.id === data.stepOperationId
            )

            setStepExecutionMessage({
                operation:
                    operation?.label || data.stepOperationId,
                message: data.stepMessage,
                status: data.stepStatus,
            })
        } catch (err) {
            if (!stale()) {
                setError(formatNetworkError(err))
            }
        } finally {
            if (!stale()) {
                await refreshWorkflow(epoch)

                setIsRunning(false)
                setIsAllStepsRunning(false)
                setRunningStepId(null)

                runRequestRef.current = false
            }
        }
    }

    const handleExecuteStep = stepId => handleRun(stepId)
    const handleExecuteAllSteps = () => handleRun()

    async function handleProjectAction(action) {
        if (
            projectActionRef.current ||
            editingBusy ||
            !workflow
        ) {
            return
        }

        if (action === "delete" && executionBusy) return

        const isRestart = action === "restart"

        const accepted = await confirm({
            title: isRestart ? "Restart analysis?" : "Delete project?",
            projectName: workflow.workflow_name,
            description: isRestart
                ? "Any running operation will be stopped and all generated results will be deleted.\n\nInputs and saved workflow settings will be kept. Unsaved parameter edits will be discarded."
                : "This project, its saved analysis state, uploaded input copies and generated results will be permanently deleted, freeing the disk space they occupy.\n\nYour original source files will be kept.",
            confirmLabel: isRestart ? "Restart analysis" : "Delete project",
            tone: isRestart ? "normal" : "danger",
        })

        if (!accepted) return

        projectActionRef.current = true
        runEpochRef.current += 1

        setProjectAction(action)
        setSelectedStep(null)
        setError("")

        try {
            await parameterSubmitPromiseRef.current
            await reorderPromiseRef.current

            const response = await fetch(
                `${API_BASE_URL}/workflow/${workflowId}/${action}`,
                {
                    method:
                        action === "delete" ? "DELETE" : "POST",
                    headers: {
                        "Content-Type": "application/json",
                    },
                    body: JSON.stringify({ confirm: true }),
                }
            )

            const data = await response.json()

            if (!response.ok) {
                throw new Error(
                    data.message ||
                    `Could not ${action} project.`
                )
            }

            if (action === "delete") {
                navigate("/", { replace: true })
                return
            }

            setWorkflow(data.workflow)
            applyExecution(data.workflow.execution)

            setStepExecutionMessage(null)
            setExecuteFailed(false)
            setRestartCount(value => value + 1)
        } catch (err) {
            await refreshWorkflow()
            setError(formatNetworkError(err))
        } finally {
            setRunningStepId(null)
            setIsRunning(false)
            setIsAllStepsRunning(false)

            runRequestRef.current = false
            projectActionRef.current = false

            setProjectAction(null)
        }
    }

    // metoda pro smazání kroku z workflow
    async function handleDeleteStep(stepId) {
        const step = workflow?.definition?.steps.find(
            item => item.step_id === stepId
        )

        if (!canEditStep(step) || projectActionRef.current) return

        await parameterSubmitPromiseRef.current // čeká se až se nastaví parametry
        await reorderPromiseRef.current // čeká se na dokončení změny pořadí
        setIsStepDeleting(true)

        try {
            const response = await fetch(API_BASE_URL + `/workflow/${workflowId}/delete_step/${stepId}`, {
                method: "DELETE"
            })

            const data = await response.json()

            if (!response.ok) {
                setError(data?.message ?? "Failed to delete the step from workflow.")
                return
            }

            await refreshWorkflow()
            setSelectedStep(null)
        } catch (err) {
            setError(formatNetworkError(err))
        } finally {
            setIsStepDeleting(false)
        }
    }

    // zavře formulář s parametry (po nastavení)
    async function handleCloseParameters() {
        setSelectedStep(null)

        try {
            await refreshWorkflow()
        } catch (err) {
            setError(formatNetworkError(err))
        }
    }

    // metoda pro změnu pořadí kroků
    async function handleReorderSteps(reorderedStepIds) {
        await parameterSubmitPromiseRef.current

        const reorderPromise = (async () => {
            try {
                const response = await fetch(
                    `${API_BASE_URL}/workflow/${workflowId}/reorder`,
                    {
                        method: "PUT",
                        headers: {
                            "Content-Type": "application/json",
                        },
                        body: JSON.stringify({
                            stepIds: reorderedStepIds,
                        }),
                    }
                )

                const data = await response.json()

                if (!response.ok) {
                    setError(
                        data?.message ??
                        "Failed to reorder workflow steps."
                    )
                    await refreshWorkflow()
                    return
                }

                await refreshWorkflow()
            } catch (err) {
                setError(formatNetworkError(err))
            }
        })()

        reorderPromiseRef.current = reorderPromise
        return reorderPromise
    }

    return (
        <div
            className={`h-screen overflow-hidden flex ${
                projectAction ? "opacity-70" : ""
            }`}
            inert={projectAction ? true : undefined}
            aria-busy={Boolean(projectAction)}
        >
            {confirmationDialog}

            <WorkflowSidebar
                key={`sidebar-${workflowId}-${restartCount}`}
                searchQuery={searchQuery}
                setSearchQuery={setSearchQuery}
                selectedCategories={selectedCategories}
                setSelectedCategories={setSelectedCategories}
                categories={categories}
                filteredOperations={filteredOperations}
                workflow={workflow}
                operations={operations}
                onAddStep={handleAddStep}
                onDeleteStep={handleDeleteStep}
                onSelectStep={setSelectedStep}
                selectedStep={selectedStep}
                onExecuteStep={handleExecuteStep}
                onExecuteAll={handleExecuteAllSteps}
                isStepRunning={executionBusy}
                runningStepId={activeStepId}
                isWorkflowLoading={isWorkflowLoading}
                isStepDeleting={isStepDeleting}
                addedOperationId={addedOperationId}
                isRunningAll={allLocked}
                onReorderSteps={handleReorderSteps}
                onRestart={() => handleProjectAction("restart")}
                restartDisabled={editingBusy}
                canAddOperation={canAddOperation}
                canEditStep={canEditStep}
                runDisabled={executionBusy || editingBusy}
            />

            <WorkflowContent
                key={`content-${workflowId}-${restartCount}`}
                workflow={workflow}
                selectedStep={
                    selectedStep && canEditStep(selectedStep)
                        ? selectedStep
                        : null
                }
                operations={operations}
                workflowId={workflowId}
                onRefreshWorkflow={refreshWorkflow}
                onCloseParameters={handleCloseParameters}
                onParametersSubmitPromiseChange={
                    registerParametersSubmitPromise
                }
                onDismissError={() => setError("")}
                isLoading={isWorkflowLoading}
                apiBaseUrl={API_BASE_URL}
                error={error}
                workflowError={workflowLoadErrror}
                stepExecutionMessage={stepExecutionMessage}
                reorderPromise={reorderPromiseRef.current}
                onDeleteProject={() => handleProjectAction("delete")}
                deleteProjectDisabled={executionBusy || editingBusy}
            />
        </div>
    )
}

export default WorkflowLayout
