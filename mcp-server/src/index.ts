import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
import { execFile } from "child_process";
import { readdir, readFile } from "fs/promises";
import { existsSync } from "fs";
import { promisify } from "util";
import path from "path";

const execFileAsync = promisify(execFile);

const FOOTAGE_DIR = "/Users/guestcomputer/Desktop/Rance Clip footage";
const CLIPS_DIR = `${FOOTAGE_DIR}/Test edit`;
const CLIP_AGENT_SCRIPT = "/Users/guestcomputer/clip_agent/clip_agent.py";
const PYTHON = "/usr/bin/python3";

// ─── Server setup ─────────────────────────────────────────────────────────────

const server = new Server(
  { name: "clip-agent", version: "1.0.0" },
  { capabilities: { tools: {} } }
);

// ─── Tool definitions ──────────────────────────────────────────────────────────

server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    {
      name: "clip_video",
      description:
        "Run the AI clip agent on a video file. Transcribes audio with Whisper, uses Claude to find highlight moments, detects energy peaks, cuts clips with ffmpeg, and imports them into Premiere Pro.",
      inputSchema: {
        type: "object",
        properties: {
          video_path: {
            type: "string",
            description:
              "Absolute path to the video file. Defaults to the footage in Rance Clip footage folder if omitted.",
          },
          top_n: {
            type: "number",
            description: "Number of highlight clips to generate (default: 10)",
          },
          min_clip: {
            type: "number",
            description: "Minimum clip length in seconds (default: 25)",
          },
          max_clip: {
            type: "number",
            description: "Maximum clip length in seconds (default: 90)",
          },
          no_premiere: {
            type: "boolean",
            description: "Skip Premiere Pro import (default: false)",
          },
        },
        required: [],
      },
    },
    {
      name: "list_clips",
      description: "List all clips that have been generated in the Test edit output folder.",
      inputSchema: {
        type: "object",
        properties: {},
        required: [],
      },
    },
    {
      name: "get_manifest",
      description:
        "Get the clip manifest for a processed video — shows each clip's start/end time, Claude's reason for picking it, and the suggested social media hook/caption.",
      inputSchema: {
        type: "object",
        properties: {
          video_stem: {
            type: "string",
            description:
              "The base filename (without extension) of the original video. Leave blank to get the most recent manifest.",
          },
        },
        required: [],
      },
    },
    {
      name: "add_captions",
      description:
        "Caption agent (Clip Department): burn centered captions onto an existing clip. " +
        "Accepts a clip path and caption text; overwrites the clip in-place with text burned in at center screen. " +
        "Run this on any clip that needs standalone captioning outside the normal clip_video pipeline.",
      inputSchema: {
        type: "object",
        properties: {
          clip_path: {
            type: "string",
            description: "Absolute path to the .mp4 clip to add captions to.",
          },
          caption: {
            type: "string",
            description: "Caption text to burn onto the clip.",
          },
        },
        required: ["clip_path", "caption"],
      },
    },
    {
      name: "import_clips_to_premiere",
      description: "Re-trigger import of existing clips into Adobe Premiere Pro.",
      inputSchema: {
        type: "object",
        properties: {
          clip_names: {
            type: "array",
            items: { type: "string" },
            description:
              "List of clip filenames to import. Leave empty to import all clips in the output folder.",
          },
        },
        required: [],
      },
    },
  ],
}));

// ─── Tool handlers ─────────────────────────────────────────────────────────────

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;

  try {
    switch (name) {
      case "clip_video": {
        // Find default video if none specified
        let videoPath = (args?.video_path as string) || "";
        if (!videoPath) {
          const files = await readdir(FOOTAGE_DIR);
          const videos = files.filter((f) =>
            [".mov", ".mp4", ".mkv", ".avi"].includes(
              path.extname(f).toLowerCase()
            )
          );
          if (videos.length === 0) {
            return { content: [{ type: "text", text: "No video files found in Rance Clip footage folder." }] };
          }
          videoPath = path.join(FOOTAGE_DIR, videos[0]);
        }

        if (!existsSync(videoPath)) {
          return { content: [{ type: "text", text: `Video file not found: ${videoPath}` }] };
        }

        const pyArgs = [CLIP_AGENT_SCRIPT, videoPath];
        if (args?.top_n) pyArgs.push("--top-n", String(args.top_n));
        if (args?.min_clip) pyArgs.push("--min-clip", String(args.min_clip));
        if (args?.max_clip) pyArgs.push("--max-clip", String(args.max_clip));
        if (args?.no_premiere) pyArgs.push("--no-premiere");

        const { stdout, stderr } = await execFileAsync(PYTHON, pyArgs, {
          timeout: 30 * 60 * 1000, // 30 min max
          env: { ...process.env },
        });

        return {
          content: [
            {
              type: "text",
              text: `Clip agent completed.\n\n${stdout}${stderr ? `\nWarnings:\n${stderr}` : ""}`,
            },
          ],
        };
      }

      case "list_clips": {
        if (!existsSync(CLIPS_DIR)) {
          return { content: [{ type: "text", text: "No clips directory found yet. Run clip_video first." }] };
        }
        const files = await readdir(CLIPS_DIR);
        const clips = files.filter((f) => f.endsWith(".mp4"));
        const manifests = files.filter((f) => f.endsWith("_manifest.json"));

        if (clips.length === 0) {
          return { content: [{ type: "text", text: "No clips generated yet." }] };
        }

        const list = clips.map((f) => `• ${f}`).join("\n");
        return {
          content: [
            {
              type: "text",
              text: `Found ${clips.length} clip(s) in ${CLIPS_DIR}:\n\n${list}\n\nManifests: ${manifests.join(", ") || "none"}`,
            },
          ],
        };
      }

      case "get_manifest": {
        if (!existsSync(CLIPS_DIR)) {
          return { content: [{ type: "text", text: "No clips directory found. Run clip_video first." }] };
        }

        const files = await readdir(CLIPS_DIR);
        const manifests = files.filter((f) => f.endsWith("_manifest.json"));

        if (manifests.length === 0) {
          return { content: [{ type: "text", text: "No manifests found. Run clip_video first." }] };
        }

        let manifestFile: string;
        const stem = args?.video_stem as string | undefined;
        if (stem) {
          manifestFile = manifests.find((f) => f.startsWith(stem)) || manifests[manifests.length - 1];
        } else {
          manifestFile = manifests[manifests.length - 1];
        }

        const raw = await readFile(path.join(CLIPS_DIR, manifestFile), "utf-8");
        const clips = JSON.parse(raw) as Array<{
          start: number;
          end: number;
          reason: string;
          hook: string | null;
          file: string;
        }>;

        const summary = clips
          .map(
            (c, i) =>
              `Clip ${String(i + 1).padStart(2, "0")}: ${c.start.toFixed(1)}s – ${c.end.toFixed(1)}s\n` +
              `  Hook: ${c.hook || "(none)"}\n` +
              `  Reason: ${c.reason}\n` +
              `  File: ${path.basename(c.file)}`
          )
          .join("\n\n");

        return {
          content: [{ type: "text", text: `Manifest: ${manifestFile}\n\n${summary}` }],
        };
      }

      case "import_clips_to_premiere": {
        if (!existsSync(CLIPS_DIR)) {
          return { content: [{ type: "text", text: "No clips directory found." }] };
        }

        const files = await readdir(CLIPS_DIR);
        let clips = files.filter((f) => f.endsWith(".mp4")).map((f) => path.join(CLIPS_DIR, f));

        const names = args?.clip_names as string[] | undefined;
        if (names && names.length > 0) {
          clips = names.map((n) => path.join(CLIPS_DIR, n));
        }

        if (clips.length === 0) {
          return { content: [{ type: "text", text: "No clips to import." }] };
        }

        const projectPath = `${CLIPS_DIR}/Rance Clips.prproj`;
        const pathsJson = JSON.stringify(clips);

        const jsx = `
var filePaths = ${pathsJson};
var projectPath = "${projectPath}";
var projFile = new File(projectPath);
var proj = app.project;
if (!proj || proj.path !== projectPath) {
  if (projFile.exists) { app.openDocument(projectPath); }
  else { app.newProject(projectPath); }
  proj = app.project;
}
var bin = proj.rootItem.createBin("AI Clips");
for (var i = 0; i < filePaths.length; i++) {
  if (new File(filePaths[i]).exists) {
    proj.importFiles([filePaths[i]], false, bin, false);
  }
}
proj.save();
"Imported " + filePaths.length + " clips into Premiere.";
`;

        const tmpJsx = `/tmp/import_clips_${Date.now()}.jsx`;
        await import("fs").then((fs) => fs.promises.writeFile(tmpJsx, jsx));

        const { stdout } = await execFileAsync("osascript", [
          "-e",
          `tell application "Adobe Premiere Pro" to do script "${tmpJsx}" language javascript`,
        ]);

        await import("fs").then((fs) => fs.promises.unlink(tmpJsx).catch(() => {}));

        return {
          content: [{ type: "text", text: `Premiere import triggered for ${clips.length} clips.\n${stdout}` }],
        };
      }

      case "add_captions": {
        const clipPath = args?.clip_path as string;
        const caption = args?.caption as string;
        if (!clipPath || !caption) {
          return { content: [{ type: "text", text: "clip_path and caption are required." }] };
        }
        if (!existsSync(clipPath)) {
          return { content: [{ type: "text", text: `Clip not found: ${clipPath}` }] };
        }
        const { stdout, stderr } = await execFileAsync(
          PYTHON,
          [CLIP_AGENT_SCRIPT, "--caption", clipPath, "--text", caption],
          { timeout: 5 * 60 * 1000, env: { ...process.env } }
        );
        return {
          content: [
            {
              type: "text",
              text: `Captions burned onto: ${path.basename(clipPath)}\n${stdout}${stderr ? `\nWarnings:\n${stderr}` : ""}`,
            },
          ],
        };
      }

      default:
        return { content: [{ type: "text", text: `Unknown tool: ${name}` }] };
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { content: [{ type: "text", text: `Error: ${message}` }], isError: true };
  }
});

// ─── Start ─────────────────────────────────────────────────────────────────────

const transport = new StdioServerTransport();
await server.connect(transport);
