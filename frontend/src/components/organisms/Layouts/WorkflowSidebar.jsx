import SearchBar from "../../molecules/WorkflowLayout/SearchBar"
import SearchedMethod from "../../molecules/WorkflowLayout/SearchedMethod"
import WorkflowStepCard from "../../molecules/WorkflowLayout/WorkflowStepCard"
import TabDataButton from "../../molecules/WorkflowLayout/TabDataButton"
import { MdPlayArrow, MdRestartAlt } from "react-icons/md"
import { DndContext, closestCorners, MouseSensor, useSensor, useSensors } from "@dnd-kit/core"
import { SortableContext, arrayMove, verticalListSortingStrategy } from "@dnd-kit/sortable"
import { restrictToVerticalAxis } from "@dnd-kit/modifiers"

// levý panel na stránce editoru workflow
function WorkflowSidebar({
    searchQuery,
    setSearchQuery,
    selectedCategories,
    setSelectedCategories,
    categories,
    filteredOperations,
    workflow,
    operations,
    onAddStep,
    onDeleteStep,
    onSelectStep,
    selectedStep,
    onExecuteStep,
    onExecuteAll,
    isStepRunning,
    runningStepId,
    isWorkflowLoading,
    isStepDeleting,
    addedOperationId,
    isRunningAll,
    onReorderSteps,
    onRestart,
    restartDisabled,
    canAddOperation,
    canEditStep,
    runDisabled,
}) {
    const isAddingMethod = Boolean(addedOperationId)
    const isMethodActionsLocked = !canAddOperation
    const isSingleStepRunning = isStepRunning || Boolean(runningStepId)
    const hasActiveFilter = Boolean(searchQuery.trim()) || selectedCategories.length > 0

    const sensors = useSensors(
        useSensor(MouseSensor, {
            activationConstraint: {
                distance: 4,
            },
        })
    )

    // Drag and drop
    const handleDragEnd = (event) => {
        const { active, over } = event

        if (!over || active.id === over.id) return

        const current = workflow?.definition?.steps || []

        const oldIndex = current.findIndex(
            step => step.step_id === active.id
        )

        const newIndex = current.findIndex(
            step => step.step_id === over.id
        )

        if (oldIndex < 0 || newIndex < 0) return

        const reorderedIds = arrayMove(
            current.map(step => step.step_id),
            oldIndex,
            newIndex
        )

        // Reordering must not move any locked operation.
        if (
            current.some(
                (step, index) =>
                    !canEditStep(step) &&
                    reorderedIds[index] !== step.step_id
            )
        ) {
            return
        }

        onReorderSteps?.(reorderedIds)
    }


    return (
        <aside className="w-[30%] h-screen overflow-y-auto overflow-x-hidden bg-light-foam pt-ds-xl pb-ds-lg px-ds-lg shadow-[4px_0_12px_rgba(0,0,0,0.08)] z-10">
            <div className="flex flex-col min-h-full max-w-360">
                {/* Search bar */}
                <div className="">
                    <SearchBar
                        searchQuery={searchQuery}
                        setSearchQuery={setSearchQuery}
                        selectedCategories={selectedCategories}
                        setSelectedCategories={setSelectedCategories}
                        categories={categories}
                        isWorkflowLoading={isWorkflowLoading}
                        isDisabled={isMethodActionsLocked}
                    />
                    {/* zobrazí se metody, odpovídající zadanému výrazu */}
                    {hasActiveFilter && filteredOperations.length > 0 && workflow && (
                        <div className="mb-ds-md rounded max-h-64 overflow-y-auto shadow-md">
                            {filteredOperations.map((op) => (
                                <SearchedMethod
                                    key={op.id}
                                    onClick={() => {
                                        if (isMethodActionsLocked) return
                                        onAddStep(op)
                                    }}
                                    operation={op}
                                    addedId={addedOperationId}
                                    disabled={isMethodActionsLocked}
                                />
                            ))}
                        </div>
                    )}

                    {hasActiveFilter && filteredOperations.length === 0 && workflow && (
                        <div className="mb-4 p-ds-md rounded bg-foam shadow-sm">
                            <p className="text-espresso font-medium">No operations were found</p>
                        </div>
                    )}
                </div>

                {/* přidané metody ve workflow */}
                <div className="mt-ds-xl">
                    <div className="flex flex-col gap-ds-md">
                        <h3 className="text-xl text-espresso font-semibold">OPERATIONS IN WORKFLOW</h3>
                        <DndContext sensors={sensors} collisionDetection={closestCorners} onDragEnd={handleDragEnd} modifiers={[restrictToVerticalAxis]}>
                            <SortableContext items={workflow?.definition?.steps?.map((step) => step.step_id) ?? []} strategy={verticalListSortingStrategy}>
                                {workflow?.definition.steps?.map((step, idx) => {
                                    const op = operations.find(o => o.id === step.operation_id)
                                    return (
                                        <WorkflowStepCard
                                            key={step.step_id}
                                            id={step.step_id}
                                            step={step}
                                            operation={op}
                                            stepNumber={idx + 1}
                                            isSelected={selectedStep?.step_id === step.step_id}
                                            handlers={{
                                                onDelete: () => onDeleteStep(step.step_id),
                                                onSelectStep: () => onSelectStep(step),
                                                onExecute: () => onExecuteStep(step.step_id),
                                            }}
                                            runningStepId={runningStepId}
                                            isRunningAll={isRunningAll}
                                            isDeleting={isStepDeleting}
                                            editLocked={
                                                !canEditStep(step) ||
                                                isStepDeleting ||
                                                isAddingMethod
                                            }
                                            runLocked={runDisabled}
                                        />
                                    )
                                })}
                            </SortableContext>
                        </DndContext>
                    </div>
                </div>

                {/* tlačítko pro spuštění všech metod */}
                {/* nejde spustit, pokud už probíhá spouštění nějaké metody, nebo všech metod nebo je zrovna odstraňován nějaký krok */}
                {workflow && (
                    <div className="mt-auto pt-ds-lg flex gap-ds-sm">
                        <button
                            onClick={onExecuteAll}
                            disabled={runDisabled}
                            className={`bg-espresso text-foam rounded-xl shadow-md
                                py-ds-md text-xl font-medium
                                flex gap-ds-md items-center justify-center flex-1 min-w-0
                                hover:bg-noir/90 transition duration-300
                                ${
                                    isRunningAll || isSingleStepRunning
                                        ? "cursor-wait bg-noir/90"
                                        : "cursor-pointer"
                                }`}
                        >
                            <MdPlayArrow size="1.5rem" />

                            <span>
                                {isRunningAll ? "Running..." : "Run all operations"}
                            </span>
                        </button>

                        <button
                            type="button"
                            onClick={onRestart}
                            disabled={restartDisabled}
                            title={
                                isSingleStepRunning || isRunningAll
                                    ? "Stop and restart analysis"
                                    : "Restart analysis"
                            }
                            aria-label="Restart analysis"
                            className="shrink-0 rounded-xl border border-roast/50
                                px-ds-md text-espresso hover:bg-crema/50
                                disabled:opacity-40 disabled:cursor-not-allowed
                                cursor-pointer"
                        >
                            <MdRestartAlt size="1.6rem" />
                        </button>
                    </div>
                )}
            </div>
        </aside>
    )
}

export default WorkflowSidebar
