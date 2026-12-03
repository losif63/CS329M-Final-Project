// VS Code client for the slop comment detector: starts ../server.py and shows its diagnostics in Python files.
// The server does all the work (comment extraction, sentence splitting, scoring); this file only launches it.

const fs = require("fs");
const os = require("os");
const path = require("path");
const vscode = require("vscode");
const { LanguageClient } = require("vscode-languageclient/node");

let client;

function expandHome(p) {
  return p.startsWith("~") ? path.join(os.homedir(), p.slice(1)) : p;
}

// Run from a clone of the repository, the server sits next to this folder; an installed copy needs serverPath.
function findServer(configured) {
  if (configured) {
    return expandHome(configured);
  }
  const besideExtension = path.join(__dirname, "..", "server.py");
  return fs.existsSync(besideExtension) ? besideExtension : undefined;
}

// The configured interpreter, else the one selected in the Python extension, else python3 (python on Windows).
function findPython(configured) {
  if (configured) {
    return expandHome(configured);
  }
  const selected = vscode.workspace.getConfiguration("python").get("defaultInterpreterPath");
  if (selected && selected !== "python") {
    return expandHome(selected);
  }
  return process.platform === "win32" ? "python" : "python3";
}

function createClient() {
  const config = vscode.workspace.getConfiguration("slopDetector");
  const python = findPython(config.get("pythonPath"));
  const server = findServer(config.get("serverPath"));
  if (!server || !fs.existsSync(server)) {
    vscode.window
      .showErrorMessage(
        "Slop Detector: server.py not found. Set Slop Detector › Server Path to scripts/swechat/lsp/server.py " +
          "in your clone of the project repository.",
        "Open Settings",
      )
      .then((choice) => {
        if (choice) {
          vscode.commands.executeCommand("workbench.action.openSettings", "slopDetector");
        }
      });
    return undefined;
  }
  const serverOptions = { command: python, args: [server] };
  const clientOptions = {
    documentSelector: [{ scheme: "file", language: "python" }],
    initializationOptions: {
      threshold: config.get("threshold"),
      hintThreshold: config.get("hintThreshold"),
    },
  };
  return new LanguageClient("slopDetector", "Slop Comment Detector", serverOptions, clientOptions);
}

async function restart() {
  if (client) {
    await client.stop();
  }
  client = createClient();
  if (client) {
    await client.start();
  }
}

function activate(context) {
  context.subscriptions.push(
    vscode.commands.registerCommand("slopDetector.restart", restart),
    // Thresholds and paths are read when the server starts, so restart it when they change.
    vscode.workspace.onDidChangeConfiguration((event) => {
      if (event.affectsConfiguration("slopDetector")) {
        restart();
      }
    }),
  );
  client = createClient();
  return client ? client.start() : undefined;
}

function deactivate() {
  return client ? client.stop() : undefined;
}

module.exports = { activate, deactivate };
