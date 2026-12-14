/**
 * Resolve the LlamaCpp for a store-like holder. Kept outside llm.ts so the
 * call to getDefaultLlamaCpp() goes through the module export binding, which
 * tests replace with vi.spyOn(llmModule, "getDefaultLlamaCpp").
 */

import { getDefaultLlamaCpp, type LlamaCpp } from "./llm.js";

/**
 * Get the LlamaCpp instance for a store — prefers the store's own instance,
 * falls back to the global singleton.
 */
/** The holder's own LlamaCpp instance, else the process default. */
export function getLlm(holder: { llm?: LlamaCpp }): LlamaCpp {
  return holder.llm ?? getDefaultLlamaCpp();
}
