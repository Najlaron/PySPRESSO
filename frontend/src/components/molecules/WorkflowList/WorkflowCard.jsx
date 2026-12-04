import { HiOutlineDotsHorizontal } from "react-icons/hi"
import { RiDeleteBinLine } from "react-icons/ri"
import { useState, useRef, useEffect } from "react"

// vizualizace již existujícího workflow v seznamu
function WorkflowCard({ workflow, isSelected, onClick, onDelete, isDeleting }) {
    const [menuOpen, setMenuOpen] = useState(false)
    const [isExpanded, setIsExpanded] = useState(false)
    const containerRef = useRef(null)
    const folderUnavailable = ["missing", "unavailable"].includes(
        workflow?.output_folder_status
    )

    // po kliknutí jinam se menu zabalí
    useEffect(() => {
        const handleClickOutside = (event) => {
            if (containerRef.current && !containerRef.current.contains(event.target)) {
                setMenuOpen(false)
            }
        }

        document.addEventListener('click', handleClickOutside)
        return () => document.removeEventListener('click', handleClickOutside)
    }, [])

    // zavře menu, pokud se klikne na tři tečky v jiné kartě
    useEffect(() => {
        const onOtherOpen = (event) => {
            try {
                const otherId = event?.detail?.id
                if (!otherId) return
                if (otherId !== workflow?.id) setMenuOpen(false)
            } catch (e) {
            }
        }

        document.addEventListener('workflow-menu-open', onOtherOpen)
        return () => document.removeEventListener('workflow-menu-open', onOtherOpen)
    }, [workflow?.id])

    return (
        <div ref={containerRef} className={`relative shadow-md p-ds-lg rounded-xl w-150 transition duration-300 hover:shadow-xl hover:-translate-y-2 ${folderUnavailable ? "cursor-default" : "cursor-pointer"} ${isSelected ? "bg-espresso" : "bg-light-foam"}`} onClick={folderUnavailable ? undefined : onClick}>

            <div className="flex items-center justify-between mb-ds-md ">
                <h2 className={`font-semibold text-2xl ${isSelected ? "text-foam" : "text-noir"}`}>
                    {workflow?.workflow_name}
                </h2>

                {/* menu s akcema, jako u karty metody */}
                <button
                    onClick={(e) => {
                        e.stopPropagation();
                        setMenuOpen((s) => {
                            const next = !s
                            if (next) {
                                try {
                                    document.dispatchEvent(new CustomEvent('workflow-menu-open', { detail: { id: workflow?.id } }))
                                } catch (err) {
                                }
                            }
                            return next
                        })
                    }}
                    aria-haspopup="true"
                    aria-expanded={menuOpen}
                    className={`cursor-pointer shrink-0 ${isSelected ? "text-foam" : "text-noir"}`}
                >
                    <HiOutlineDotsHorizontal size="1.5rem" />
                </button>

                {menuOpen && (
                    <div className="absolute right-10 top-15 w-45 bg-foam border border-roast/20 rounded shadow-md z-20 p-1">
                        <button
                            onClick={async (e) => { e.stopPropagation(); await onDelete(); setMenuOpen(false); }}
                            className={`w-full p-ds-sm hover:bg-crema/65 flex gap-ds-sm items-center rounded
                                                    ${isDeleting ? "cursor-wait bg-crema/65" : "cursor-pointer"}`}
                        >
                            <RiDeleteBinLine size="1.25rem" color="341100" /> {/*musí se zarovnat */}
                            <span className="text-base text-noir">Delete project</span>
                        </button>
                    </div>
                )}
            </div>
            {folderUnavailable && (
                <div className="mb-4 rounded-lg border border-crema/50 bg-foam p-3 text-sm text-grounds">
                    <p className="font-semibold">
                        {workflow.output_folder_status === "missing"
                            ? "Output folder missing"
                            : "Output folder unavailable"}
                    </p>

                    <p className="mt-1">
                        The folder may have been moved, deleted or become
                        inaccessible. Saved analysis data and uploaded input
                        copies may still occupy disk space.
                    </p>

                    <p className="mt-2">
                        If you no longer need this project, use Delete project
                        in the ⋯ menu. Otherwise, restore access to its original
                        location and refresh this page.
                    </p>

                    <p className="mt-2 break-all text-xs">
                        {workflow.folder_name}
                    </p>
                </div>
            )}

            <p className={`mb-ds-lg ${isSelected ? "text-foam" : "text-noir"}`}>
                {workflow?.description}
            </p>

            <p className={`text-espresso ${isSelected ? "text-foam" : "text-espresso"}`}>
                <span className="font-medium">Created</span> {new Date(workflow?.created_at).toLocaleDateString("cs-CZ")}
            </p>
            <p className={`text-espresso ${isSelected ? "text-foam" : "text-espresso"}`}>
                <span className="font-medium">Last modify</span> {new Date(workflow?.updated_at).toLocaleDateString("cs-CZ")}
            </p>
        </div >
    )
}

export default WorkflowCard