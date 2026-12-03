import { spawnSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const CONTEXT_SECTION = "add-embodied-model-context";
const PLUGIN_ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const SESSION_START_SCRIPT = join(PLUGIN_ROOT, "hooks", "session-start.py");
const GUARD_SCRIPT = join(PLUGIN_ROOT, "hooks", "guard-base-readonly.py");

export default function addEmbodiedModel(pi: ExtensionAPI): void {
  pi.on("before_agent_start", (event, ctx) => {
    const res = spawnSync("python3", [SESSION_START_SCRIPT, "pi"], {
      input: JSON.stringify({ cwd: ctx.cwd }),
      encoding: "utf8",
      timeout: 5000,
    });
    const summary = (res.stdout ?? "").trim();
    if (res.status === 0 && summary) {
      event.systemPromptOptions.sections[CONTEXT_SECTION] = summary;
    } else {
      delete event.systemPromptOptions.sections[CONTEXT_SECTION];
    }
  });

  pi.on("tool_call", (event, ctx) => {
    if (event.toolName !== "edit" && event.toolName !== "write") {
      return undefined;
    }
    const payload = JSON.stringify({
      tool_name: event.toolName,
      tool_input: event.input,
      cwd: ctx.cwd,
    });
    const res = spawnSync("python3", [GUARD_SCRIPT], {
      input: payload,
      encoding: "utf8",
      timeout: 5000,
    });
    if (res.status !== 0) {
      const reason = (res.stderr || res.stdout || "Blocked write to read-only base_paths").trim();
      return { block: true, reason };
    }
    return undefined;
  });
}
