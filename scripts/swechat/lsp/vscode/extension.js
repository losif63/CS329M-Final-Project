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

// When run from the repository the server sits next to this folder; an installed copy uses the repository path.
const SERVER_CANDIDATES = [
  path.join(__dirname, "..", "server.py"),
  path.join(os.homedir(), "Desktop", "CS329N", "scripts", "swechat", "lsp", "server.py"),
];

function findServer(configured) {
  if (configured) {
    return expandHome(configured);
  }
  return SERVER_CANDIDATES.find((p) => fs.existsSync(p));
}

function createClient() {
  const config = vscode.workspace.getConfiguration("slopDetector");
  const python = expandHome(config.get("pythonPath"));
  const server = findServer(config.get("serverPath"));
  if (!server || !fs.existsSync(server)) {
    vscode.window.showErrorMessage("Slop Detector: server.py not found. Set slopDetector.serverPath in Settings.");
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
