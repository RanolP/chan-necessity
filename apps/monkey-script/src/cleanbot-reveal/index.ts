import { getLogger } from "../shared/logtape.ts";

const logger = getLogger(["cleanbot-reveal"]);

// ---- 클린봇 가림 해제 ------------------------------------------------------
// A chat line 클린봇 blinded renders its label in place of the text, but
// the client still holds the original: the socket sends it in `msg` (live)
// or `content` (recent-chat history) with status CBOTBLIND, and Chzzk's
// message row keeps it as `chatMessage.originalContent` in its React props.
// The DOM carries no message time or user id to match a socket entry to a
// line, so the text is read from those props. Hovering the line swaps the
// label for the original; React's own nodes are only given attributes.
// Split columns run their own copy of the script, so they are covered too.
(() => {
    const LABEL = "클린봇이 부적절한 표현을 감지했습니다";
    const ATTR_ORIGINAL = "data-cb-original";
    const ATTR_LABEL = "data-cb-label";

    interface ChatMessage {
        status?: string;
        originalContent?: string;
    }
    interface ReactFiber {
        memoizedProps: { chatMessage?: ChatMessage } | null;
        return: ReactFiber | null;
    }

    function chatMessageOf(el: HTMLElement): ChatMessage | null {
        const fiberKey = Object.getOwnPropertyNames(el).find((k) => k.startsWith("__reactFiber$"));
        let fiber = (fiberKey ? (el as unknown as Record<string, unknown>)[fiberKey] : null) as ReactFiber | null;
        // The label span's own fiber, then its row: the props sit a few levels up.
        for (let depth = 0; fiber && depth < 8; depth++) {
            const message = fiber.memoizedProps?.chatMessage;
            if (message) return message;
            fiber = fiber.return;
        }
        return null;
    }

    let warned = false;
    function update(span: HTMLElement) {
        const line = span.parentElement;
        if (!line) return;
        if (!span.textContent.startsWith(LABEL)) {
            // React may reuse the span for other text; drop a stale original.
            if (span.hasAttribute(ATTR_LABEL)) {
                span.removeAttribute(ATTR_LABEL);
                line.removeAttribute(ATTR_ORIGINAL);
            }
            return;
        }
        if (span.hasAttribute(ATTR_LABEL)) return;
        const message = chatMessageOf(span);
        const original = message?.status !== "NORMAL" ? message?.originalContent : undefined;
        if (!original) {
            if (!warned) {
                warned = true;
                logger.warn("blinded chat line has no original text in its React props; Chzzk may have changed its chat row");
            }
            return;
        }
        span.setAttribute(ATTR_LABEL, "");
        line.setAttribute(ATTR_ORIGINAL, original);
    }

    function visit(node: Node) {
        if (node.nodeType === Node.TEXT_NODE) {
            if (node.parentElement?.localName === "span") update(node.parentElement);
        } else if (node instanceof HTMLElement) {
            if (!node.textContent.includes(LABEL)) return;
            if (node.localName === "span") update(node);
            for (const span of node.querySelectorAll("span")) update(span);
        }
    }

    const style = document.createElement("style");
    // The ::after inherits the line's color, so the revealed text reads
    // brighter than the dimmed label it replaces.
    style.textContent = `
        [${ATTR_ORIGINAL}]:hover > [${ATTR_LABEL}] { display: none; }
        [${ATTR_ORIGINAL}]:hover::after { content: attr(${ATTR_ORIGINAL}); }
    `;

    new MutationObserver((records) => {
        if (!style.isConnected && document.head) document.head.append(style);
        for (const record of records) {
            if (record.type === "characterData") visit(record.target);
            else for (const node of record.addedNodes) visit(node);
        }
    // At document-start <html> may not exist yet; the document node does.
    }).observe(document, { subtree: true, childList: true, characterData: true });
})();
