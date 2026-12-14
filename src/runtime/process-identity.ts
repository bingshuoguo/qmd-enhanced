/**
 * qmd process identity: parse pidfile contents and decide whether a PID is a
 * live qmd process. Shared by the MCP daemon pidfile (cli/mcp-pid.ts) and
 * the embed lock (indexing/embed-lock.ts).
 */

import { existsSync, readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";

/** True if a process command line looks like a qmd CLI invocation. */
export function looksLikeQmdMcpCommand(cmdline: string): boolean {
  const s = cmdline.trim();
  if (!s) return false;
  // Match bare `qmd`/`qmde`, `qmd.ts`/`qmd.js`, or a path ending in /qmd(e)(.ts|.js)
  return /(?:^|[\s/\\])qmde?(?:\.(?:ts|js))?(?:[\s]|$)/i.test(s);
}

/** Read process cmdline (Linux /proc preferred; ps fallback for macOS). */
export function readProcessCmdline(pid: number): string | null {
  if (!Number.isInteger(pid) || pid <= 0) return null;

  const procPath = `/proc/${pid}/cmdline`;
  if (existsSync(procPath)) {
    try {
      const raw = readFileSync(procPath, "utf-8");
      const cmdline = raw.replace(/\0/g, " ").trim();
      if (cmdline) return cmdline;
    } catch {
      // fall through to ps
    }
  }

  try {
    let cmdline = "";
    try {
      cmdline = execFileSync("ps", ["-p", String(pid), "-o", "args="], {
        encoding: "utf-8",
        timeout: 2000,
        stdio: ["ignore", "pipe", "ignore"],
      });
    } catch {
      cmdline = execFileSync("ps", ["-p", String(pid), "-o", "command="], {
        encoding: "utf-8",
        timeout: 2000,
        stdio: ["ignore", "pipe", "ignore"],
      });
    }
    const trimmed = cmdline.trim();
    return trimmed || null;
  } catch {
    return null;
  }
}

/** Parse pidfile contents strictly: a whole positive integer, else null. */
export function parsePidfileContent(raw: string | null): number | null {
  if (raw === null) return null;
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const pid = Number(trimmed);
  return Number.isSafeInteger(pid) && pid > 0 ? pid : null;
}

/**
 * Classify a PID against the live process table.
 * `not-qmd` covers both "alive but a different program" (recycled PID) and
 * "alive but cmdline unreadable" — neither may be signalled or treated as
 * "already running".
 */
export function classifyProcessIdentity(pid: number): "running" | "exited" | "not-qmd" {
  if (!Number.isInteger(pid) || pid <= 0) return "exited";

  let alive = false;
  try {
    process.kill(pid, 0);
    alive = true;
  } catch (error) {
    // EPERM: the PID exists but belongs to someone else — alive, not ours.
    alive = (error as NodeJS.ErrnoException).code === "EPERM";
  }
  if (!alive) return "exited";

  const cmdline = readProcessCmdline(pid);
  if (!cmdline) return "not-qmd";
  return looksLikeQmdMcpCommand(cmdline) ? "running" : "not-qmd";
}

/**
 * Returns true only if `pid` is alive AND its command line looks like qmd.
 * If cmdline cannot be read or does not match, returns false (treat as stale).
 */
export function isQmdMcpPid(pid: number): boolean {
  return classifyProcessIdentity(pid) === "running";
}
