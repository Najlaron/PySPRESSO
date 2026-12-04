import { useCallback, useEffect, useId, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { RiDeleteBinLine } from "react-icons/ri"
import { MdRestartAlt } from "react-icons/md"

function ConfirmationDialog({ options, onResolve }) {
    const dialogRef = useRef(null)
    const cancelRef = useRef(null)
    const titleId = useId()
    const projectId = useId()
    const descriptionId = useId()

    useEffect(() => {
        if (!options) return

        const dialog = dialogRef.current
        const previousFocus = document.activeElement

        dialog.showModal()
        cancelRef.current?.focus()

        return () => {
            dialog.close()
            if (previousFocus?.isConnected) previousFocus.focus()
        }
    }, [options])

    if (!options) return null

    const destructive = options.tone === "danger"
    const Icon = destructive ? RiDeleteBinLine : MdRestartAlt

    return createPortal(
        <dialog
            ref={dialogRef}
            role="alertdialog"
            aria-labelledby={titleId}
            aria-describedby={`${projectId} ${descriptionId}`}
            onCancel={event => {
                event.preventDefault()
                onResolve(false)
            }}
            className="fixed inset-0 m-auto max-h-[85dvh] w-[calc(100%-2rem)] max-w-lg overflow-y-auto rounded-2xl border border-crema/50 bg-light-foam p-0 text-noir shadow-2xl backdrop:bg-black/15 backdrop:backdrop-grayscale-[40%] backdrop:backdrop-blur-[2px]"
        >
            <div className="p-6 sm:p-8">
                <div className="flex items-center gap-4">
                    <div
                        className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-xl ${
                            destructive
                                ? "bg-red-100/70 text-[#9c352f]"
                                : "bg-crema/25 text-espresso"
                        }`}
                    >
                        <Icon size="1.6rem" />
                    </div>

                    <h2
                        id={titleId}
                        className="text-2xl font-semibold leading-tight"
                    >
                        {options.title}
                    </h2>
                </div>

                <p
                    id={projectId}
                    className="mt-5 break-words rounded-lg border border-crema/30 bg-foam px-4 py-3 font-medium text-espresso"
                >
                    {options.projectName || "Selected project"}
                </p>

                <p
                    id={descriptionId}
                    className="mt-4 whitespace-pre-line text-base leading-relaxed text-noir/75"
                >
                    {options.description}
                </p>

                <div className="mt-7 flex flex-wrap justify-end gap-3 border-t border-crema/30 pt-5">
                    <button
                        ref={cancelRef}
                        type="button"
                        onClick={() => onResolve(false)}
                        className="cursor-pointer rounded-lg border border-crema/60 px-5 py-2.5 font-medium text-espresso transition hover:bg-crema/20 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-espresso"
                    >
                        Cancel
                    </button>

                    <button
                        type="button"
                        onClick={() => onResolve(true)}
                        className={`cursor-pointer rounded-lg px-5 py-2.5 font-semibold text-foam shadow-sm transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-espresso ${
                            destructive
                                ? "bg-[#9c352f] hover:bg-[#7f2924]"
                                : "bg-espresso hover:bg-noir"
                        }`}
                    >
                        {options.confirmLabel}
                    </button>
                </div>
            </div>
        </dialog>,
        document.body
    )
}

export default function useConfirmation() {
    const [options, setOptions] = useState(null)
    const pendingRef = useRef(null)

    const confirm = useCallback(nextOptions => {
        // Prevent opening a second confirmation over the first.
        if (pendingRef.current) return Promise.resolve(false)

        return new Promise(resolve => {
            pendingRef.current = resolve
            setOptions(nextOptions)
        })
    }, [])

    const resolveConfirmation = useCallback(accepted => {
        const resolve = pendingRef.current
        pendingRef.current = null
        setOptions(null)
        resolve?.(accepted)
    }, [])

    useEffect(() => () => {
        pendingRef.current?.(false)
        pendingRef.current = null
    }, [])

    return {
        confirm,
        confirmationDialog: (
            <ConfirmationDialog
                options={options}
                onResolve={resolveConfirmation}
            />
        ),
    }
}