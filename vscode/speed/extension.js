'use strict';

const vscode = require('vscode');
const path = require('node:path');
const os = require('node:os');
const { view, history, readServers } = require('./meter');

function activate(context) {
    const dir = process.env.BADGER_HOME || path.join(os.homedir(), '.config', 'badger-inference');
    const item = vscode.window.createStatusBarItem('badgerSpeed', vscode.StatusBarAlignment.Left, 90);
    item.name = 'Badger Token Speed';
    item.command = 'badgerSpeed.history';
    let busy = false, disposed = false;
    const refresh = async () => {
        if (busy || disposed) return;
        busy = true;
        try {
            const [server] = await readServers(dir);
            if (disposed) return;
            if (!server) return item.hide();
            const { text, tip } = view(server);
            if (text !== item.text) item.text = text;
            if (tip !== item.tooltip) item.tooltip = tip;
            item.show();
        } catch {
            item.hide();
        } finally {
            busy = false;
        }
    };
    const command = vscode.commands.registerCommand(item.command, async () => {
        const rows = history(await readServers(dir));
        if (!rows.length) return vscode.window.showInformationMessage('No Badger generations yet.');
        return vscode.window.showQuickPick(rows, {
            title: 'Badger · Token speed',
            placeHolder: 'Newest first · Each model call has its own speed',
            matchOnDetail: true,
        });
    });
    const timer = setInterval(refresh, 750);
    context.subscriptions.push(item, command, { dispose() { disposed = true; clearInterval(timer); } });
    refresh();
}

module.exports = { activate };

