/**
 * Collection processor configuration contract: the command spec shape, its
 * validator, and the ProcessorFailure error codes. Execution lives in
 * runtime/processors.ts.
 */

export interface CommandProcessorSpec {
  command: string[];
  version: string;
  timeoutMs?: number;
}

export class ProcessorFailure extends Error {
  constructor(public readonly code: string) { super(code); }
}

export function exactObject(value: unknown, keys: string[]): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value)
    && Object.keys(value).every(key => keys.includes(key));
}

export function copyCommandProcessorSpec(value: unknown): Readonly<CommandProcessorSpec> {
  if (!exactObject(value, ["command", "version", "timeoutMs"])
    || !Array.isArray(value.command) || value.command.length < 1 || value.command.length > 128
    || value.command.some(arg => typeof arg !== "string" || arg.includes("\0") || arg.length > 8192)
    || !value.command[0] || typeof value.version !== "string" || !value.version.trim() || value.version.length > 1024
    || (value.timeoutMs !== undefined && (!Number.isInteger(value.timeoutMs) || Number(value.timeoutMs) < 1 || Number(value.timeoutMs) > 60000))) {
    throw new ProcessorFailure("PROCESSOR_CONFIG_INVALID");
  }
  const command = [...value.command] as string[];
  Object.freeze(command);
  return Object.freeze({ command, version: value.version, timeoutMs: Number(value.timeoutMs ?? 10000) });
}
