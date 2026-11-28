# Running IMSupport locally

This guide is for the standalone IMSupport project in this folder. Its development server and dependencies are separate from the forecasting notebooks in the parent folder.

## Requirements

- Node.js compatible with Vite 8 (Node.js 20.19+ or 22.12+; Node.js 24 is also supported).
- pnpm. The project was verified with pnpm 11.

## First-time setup

Open PowerShell and change to this project folder:

```powershell
Set-Location -LiteralPath 'C:\Users\cuadr\jupyter\notebooks\IMSupport'
```

Install the exact dependency versions recorded in `pnpm-lock.yaml`:

```powershell
pnpm install --frozen-lockfile
```

If the project folder has been copied or moved from another location, do not copy its `node_modules` folder. Remove or rename that folder and run the install command above from this location so pnpm can recreate path links correctly.

## Start the local development server

From the project folder, run:

```powershell
pnpm dev -- --host 127.0.0.1 --port 5174
```

Open <http://127.0.0.1:5174/> in a browser. This binds the server to the local machine and uses port 5174, separate from the default Vite port and the forecasting experiment.

Keep the terminal open while using the app. Stop the server with **Ctrl+C**.

If port 5174 is already occupied, choose another port, for example:

```powershell
pnpm dev -- --host 127.0.0.1 --port 5175
```

## Verify the production build

In another terminal, from the project folder:

```powershell
pnpm build
```

The generated static site is written to `dist/`. To serve that build locally:

```powershell
pnpm preview -- --host 127.0.0.1 --port 4174
```

Open <http://127.0.0.1:4174/> while the preview command is running.

## Common issues

- **`vite` or a module cannot be found:** the dependency folder may have been copied with stale absolute paths. Rename or remove `node_modules`, then run `pnpm install --frozen-lockfile` from this project directory.
- **Port is already in use:** choose a different `--port`.
- **Lockfile error:** keep `pnpm-lock.yaml` and `package.json` together and avoid changing dependencies unless needed.

## Verified locally

- `pnpm install --frozen-lockfile`
- `pnpm build`
- Local development server at `http://127.0.0.1:5174/`
