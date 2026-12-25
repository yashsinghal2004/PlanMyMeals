/** Names one user action so a retry cannot save it twice. randomUUID needs a secure context; LAN http has none. */
export function newActionId(): string {
  return globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}
