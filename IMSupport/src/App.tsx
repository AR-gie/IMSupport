import { FormEvent, useEffect, useRef, useState } from "react";
import type { CSSProperties, PointerEvent as ReactPointerEvent } from "react";

type Area = "dashboard" | "operations" | "administration";
type View =
  | "dashboard"
  | "prediction"
  | "inventory"
  | "product"
  | "sales"
  | "projection"
  | "users"
  | "settings";

const assets = {
  administration: "/assets/administration.svg",
  dark: "/assets/dark-mode.svg",
  dashboard: "/assets/dashboard.svg",
  inventory: "/assets/inventory.svg",
  light: "/assets/light-mode.svg",
  logoCompact: "/assets/im-support-logo-compact.svg",
  logoDark: "/assets/im-support-logo-dark.svg",
  logoFull: "/assets/im-support-logo-full.svg",
  operations: "/assets/operations.svg",
  prediction: "/assets/prediction.svg",
  product: "/assets/product.svg",
  projection: "/assets/projection.svg",
  sales: "/assets/sales.svg",
  settings: "/assets/users.svg",
  users: "/assets/users.svg",
} as const;

const areaViews: Record<Area, View[]> = {
  dashboard: ["dashboard", "prediction"],
  operations: ["inventory", "product", "sales"],
  administration: ["projection", "users", "settings"],
};

const labels: Record<View, string> = {
  dashboard: "Dashboard",
  inventory: "Inventory",
  prediction: "Prediction",
  product: "Products",
  sales: "Sales",
  projection: "Projection",
  settings: "Settings",
  users: "User Management",
};

const areaLabels: Record<Area, string> = {
  dashboard: "Overview",
  operations: "Operations",
  administration: "Administration",
};

const areaAssets: Record<Area, string> = {
  dashboard: assets.dashboard,
  operations: assets.operations,
  administration: assets.administration,
};

function AssetIcon({
  src,
  alt = "",
  className = "",
}: {
  src: string;
  alt?: string;
  className?: string;
}) {
  return <img className={`asset-icon ${className}`} src={src} alt={alt} />;
}

function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <div className={`brand ${compact ? "brand-compact" : ""}`}>
      <img
        className="brand-logo"
        src={compact ? assets.logoCompact : assets.logoDark}
        alt="IM Support — Inventory Management and Decision Support System"
      />
    </div>
  );
}

function LoginScreen({ onLogin }: { onLogin: (name: string) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [showHelp, setShowHelp] = useState(false);

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!username.trim() || !password) {
      setError("Please enter both your username and password.");
      return;
    }
    onLogin(username.trim());
  }

  return (
    <main className="login-page">
      <div className="login-shell">
        <section className="login-intro">
          <Brand />
          <div>
            <span className="eyebrow light">Inventory Management &amp; Decision Support</span>
            <h1>Clarity in inventory decision</h1>
            <p>
              Monitor stock, understand sales, and plan with confidence from one connected
              workspace.
            </p>
          </div>
          <div className="intro-stats" aria-label="System highlights">
            <span>
              <strong>Real-time</strong>
              <small>stock visibility</small>
            </span>
            <span>
              <strong>Smarter</strong>
              <small>demand planning</small>
            </span>
          </div>
        </section>

        <form className="login-panel" onSubmit={submit}>
          <div className="mobile-brand">
            <Brand />
          </div>
          <span className="eyebrow">Welcome back</span>
          <h2>Sign in to your workspace</h2>
          <p className="form-intro">Enter your account details to continue.</p>

          <label>
            Username
            <input
              autoComplete="username"
              placeholder="Enter your username"
              value={username}
              onChange={(event) => {
                setUsername(event.target.value);
                setError("");
              }}
            />
          </label>
          <label>
            Password
            <input
              autoComplete="current-password"
              placeholder="Enter your password"
              type="password"
              value={password}
              onChange={(event) => {
                setPassword(event.target.value);
                setError("");
              }}
            />
          </label>
          <div className="form-meta">
            <label className="remember">
              <input type="checkbox" />
              Remember me
            </label>
            <button type="button" onClick={() => setShowHelp(true)}>
              Need help?
            </button>
          </div>
          <p className="form-error" aria-live="polite">
            {error}
          </p>
          <button className="primary-button" type="submit">
            Sign in
            <span aria-hidden="true">→</span>
          </button>
          <p className="secure-note">
            <span aria-hidden="true">●</span> Secure access to your organization
          </p>
        </form>
      </div>

      {showHelp && (
        <div className="modal-backdrop" role="presentation" onMouseDown={() => setShowHelp(false)}>
          <section
            className="help-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="help-title"
            onMouseDown={(event) => event.stopPropagation()}
          >
            <span className="modal-icon">?</span>
            <span className="eyebrow">Support</span>
            <h2 id="help-title">Need help signing in?</h2>
            <p>
              This prototype accepts any non-empty username and password. Enter your details to
              explore the workspace.
            </p>
            <button className="primary-button" type="button" onClick={() => setShowHelp(false)}>
              Got it
            </button>
          </section>
        </div>
      )}
    </main>
  );
}

function SummaryCard({
  icon,
  label,
  value,
  trend,
}: {
  icon: string;
  label: string;
  value: string;
  trend: string;
}) {
  return (
    <article className="summary-card">
      <span className="card-icon">
        <AssetIcon src={icon} />
      </span>
      <div>
        <p>{label}</p>
        <strong>{value}</strong>
        <small>{trend}</small>
      </div>
    </article>
  );
}

const inventoryRows = [
  ["PRD-1008", "Wireless barcode scanner", "Electronics", "148", "In stock"],
  ["PRD-1007", "Thermal label rolls", "Supplies", "42", "Low stock"],
  ["PRD-1006", "Mobile receipt printer", "Electronics", "86", "In stock"],
  ["PRD-1005", "Shipping cartons — M", "Packaging", "320", "In stock"],
  ["PRD-1004", "Inventory tags", "Supplies", "18", "Reorder"],
];

function InventoryTable({ compact = false }: { compact?: boolean }) {
  const rows = compact ? inventoryRows.slice(1, 4) : inventoryRows;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>SKU</th>
            <th>Product</th>
            <th>Category</th>
            <th>Quantity</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row[0]}>
              {row.map((cell, index) => (
                <td key={cell}>
                  {index === 4 ? (
                    <span
                      className={`status ${cell === "In stock" ? "positive" : cell === "Low stock" ? "warning" : "danger"}`}
                    >
                      {cell}
                    </span>
                  ) : (
                    cell
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Chart({ projection = false }: { projection?: boolean }) {
  const values = projection ? [42, 48, 54, 51, 62, 70, 76, 83] : [36, 48, 42, 63, 58, 72, 68, 86];
  return (
    <div
      className="bar-chart"
      aria-label={projection ? "Demand forecast chart" : "Sales performance chart"}
    >
      {values.map((value, index) => (
        <span key={index} style={{ height: `${value}%` }}>
          <i>{["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"][index]}</i>
        </span>
      ))}
    </div>
  );
}

function ProjectionManager() {
  const [models, setModels] = useState([
    { name: "Demand Forecast v3", type: "Time-series ensemble", accuracy: "94.8%", active: true },
    { name: "Seasonal Reorder", type: "Seasonal regression", accuracy: "91.2%", active: true },
    { name: "New Product Baseline", type: "Category similarity", accuracy: "87.6%", active: false },
  ]);
  const [horizon, setHorizon] = useState("90 days");

  function toggleModel(index: number) {
    setModels((current) =>
      current.map((model, modelIndex) =>
        modelIndex === index ? { ...model, active: !model.active } : model,
      ),
    );
  }

  return (
    <section className="model-layout">
      <article className="panel model-settings">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">Prediction engine</span>
            <h3>Model configuration</h3>
          </div>
          <span className="status positive">System healthy</span>
        </div>
        <div className="model-controls">
          <label>
            Forecast horizon
            <select value={horizon} onChange={(event) => setHorizon(event.target.value)}>
              <option>30 days</option>
              <option>60 days</option>
              <option>90 days</option>
              <option>180 days</option>
            </select>
          </label>
          <label>
            Retraining schedule
            <select defaultValue="Weekly">
              <option>Daily</option>
              <option>Weekly</option>
              <option>Monthly</option>
            </select>
          </label>
          <label>
            Confidence threshold
            <select defaultValue="85%">
              <option>80%</option>
              <option>85%</option>
              <option>90%</option>
            </select>
          </label>
        </div>
        <p className="model-note">
          Active models currently generate inventory predictions for the next{" "}
          {horizon.toLowerCase()}.
        </p>
      </article>

      <article className="panel model-list-panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">Model registry</span>
            <h3>Prediction models</h3>
          </div>
          <button className="primary-button small-button" type="button">
            + Add model
          </button>
        </div>
        <div className="model-list">
          {models.map((model, index) => (
            <div className="model-row" key={model.name}>
              <span className="model-icon">
                <AssetIcon src={assets.prediction} />
              </span>
              <div>
                <strong>{model.name}</strong>
                <small>{model.type}</small>
              </div>
              <span className="model-accuracy">
                <small>Accuracy</small>
                <strong>{model.accuracy}</strong>
              </span>
              <button
                aria-pressed={model.active}
                className={`model-toggle ${model.active ? "is-on" : ""}`}
                type="button"
                onClick={() => toggleModel(index)}
              >
                <i />
                {model.active ? "Active" : "Paused"}
              </button>
            </div>
          ))}
        </div>
      </article>
    </section>
  );
}

function DashboardContent() {
  return (
    <>
      <section className="summary-grid">
        <SummaryCard
          icon={assets.inventory}
          label="Inventory value"
          value="$248.6k"
          trend="↑ 8.2% this month"
        />
        <SummaryCard
          icon={assets.product}
          label="Active products"
          value="1,284"
          trend="32 new this month"
        />
        <SummaryCard
          icon={assets.sales}
          label="Monthly sales"
          value="$74.2k"
          trend="↑ 12.4% vs last month"
        />
        <SummaryCard
          icon={assets.projection}
          label="Forecast accuracy"
          value="94.8%"
          trend="↑ 2.1% this quarter"
        />
      </section>
      <section className="content-grid">
        <article className="panel chart-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">Performance</span>
              <h3>Sales overview</h3>
            </div>
            <span className="period">Last 8 months</span>
          </div>
          <Chart />
        </article>
        <article className="panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">Attention</span>
              <h3>Stock health</h3>
            </div>
          </div>
          <div className="health-score">
            <span>
              87<small>%</small>
            </span>
            <div>
              <strong>Healthy inventory</strong>
              <p>18 items require attention</p>
            </div>
          </div>
          <ul className="health-list">
            <li>
              <i className="dot green" /> In stock <strong>1,182</strong>
            </li>
            <li>
              <i className="dot amber" /> Low stock <strong>84</strong>
            </li>
            <li>
              <i className="dot red" /> Out of stock <strong>18</strong>
            </li>
          </ul>
        </article>
      </section>
      <article className="panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">Live inventory</span>
            <h3>Items requiring attention</h3>
          </div>
          <button className="text-button" type="button">
            View all →
          </button>
        </div>
        <InventoryTable compact />
      </article>
    </>
  );
}

function ViewContent({
  view,
  name,
  dark,
  onToggleDark,
  onLogout,
}: {
  view: View;
  name: string;
  dark: boolean;
  onToggleDark: () => void;
  onLogout: () => void;
}) {
  if (view === "dashboard") return <DashboardContent />;
  if (view === "inventory")
    return (
      <article className="panel full-panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">Stock control</span>
            <h3>Inventory overview</h3>
          </div>
          <button className="primary-button small-button" type="button">
            + Add item
          </button>
        </div>
        <InventoryTable />
      </article>
    );
  if (view === "product")
    return (
      <section className="product-grid">
        {inventoryRows.slice(0, 4).map((row, index) => (
          <article className="product-card" key={row[0]}>
            <span className="product-image">
              <AssetIcon src={assets.product} />
            </span>
            <span className="status positive">Active</span>
            <h3>{row[1]}</h3>
            <p>
              {row[0]} · {row[2]}
            </p>
            <strong>${[129, 24, 189, 38][index]}.00</strong>
          </article>
        ))}
      </section>
    );
  if (view === "sales")
    return (
      <section className="content-grid single-feature">
        <article className="panel chart-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">Revenue</span>
              <h3>Sales performance</h3>
            </div>
            <strong className="metric">$74,240</strong>
          </div>
          <Chart />
        </article>
      </section>
    );
  if (view === "prediction")
    return (
      <section className="content-grid single-feature">
        <article className="panel chart-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">Forecast results</span>
              <h3>Demand prediction</h3>
            </div>
            <span className="period">94.8% confidence</span>
          </div>
          <Chart projection />
        </article>
      </section>
    );
  if (view === "projection") return <ProjectionManager />;
  if (view === "settings")
    return (
      <section className="settings-grid">
        <article className="panel settings-profile">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">Current user</span>
              <h3>Account settings</h3>
            </div>
          </div>
          <div className="settings-user">
            <span>{name.slice(0, 2).toUpperCase()}</span>
            <div>
              <strong>{name}</strong>
              <small>Administrator</small>
            </div>
          </div>
          <dl className="account-details">
            <div>
              <dt>Access level</dt>
              <dd>Full administrator</dd>
            </div>
            <div>
              <dt>Workspace</dt>
              <dd>IM Support</dd>
            </div>
            <div>
              <dt>Session</dt>
              <dd>Active now</dd>
            </div>
          </dl>
          <div className="theme-setting">
            <span className="theme-setting-icon">
              <AssetIcon src={dark ? assets.light : assets.dark} />
            </span>
            <div>
              <strong>Dark mode</strong>
              <small>
                {dark ? "Dark appearance is active" : "Use a darker interface appearance"}
              </small>
            </div>
            <button
              aria-checked={dark}
              aria-label="Toggle dark mode"
              className={`settings-switch ${dark ? "is-on" : ""}`}
              role="switch"
              type="button"
              onClick={onToggleDark}
            >
              <i />
            </button>
          </div>
        </article>
        <article className="panel session-panel">
          <span className="eyebrow">Session</span>
          <h3>Sign out of IM Support</h3>
          <p>
            End your current session on this device. You will need to enter your credentials to
            access the workspace again.
          </p>
          <button className="logout-button" type="button" onClick={onLogout}>
            Log out
            <span aria-hidden="true">→</span>
          </button>
        </article>
      </section>
    );
  return (
    <article className="panel full-panel">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">Administration</span>
          <h3>Team members</h3>
        </div>
        <button className="primary-button small-button" type="button">
          + Invite user
        </button>
      </div>
      <div className="people-list">
        {[
          ["Alex Morgan", "Administrator", "AM"],
          ["Jordan Lee", "Inventory manager", "JL"],
          ["Sam Rivera", "Sales analyst", "SR"],
          ["Taylor Kim", "Operations", "TK"],
        ].map(([name, role, initials]) => (
          <div className="person" key={name}>
            <span>{initials}</span>
            <div>
              <strong>{name}</strong>
              <small>{role}</small>
            </div>
            <i>Active</i>
            <button type="button" aria-label={`More options for ${name}`}>
              •••
            </button>
          </div>
        ))}
      </div>
    </article>
  );
}

function Workspace({ name, onLogout }: { name: string; onLogout: () => void }) {
  const [area, setArea] = useState<Area>("dashboard");
  const [view, setView] = useState<View>("dashboard");
  const [dark, setDark] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [dockSide, setDockSide] = useState<"left" | "right">("left");
  const [logoPosition, setLogoPosition] = useState<{ x: number; y: number } | null>(null);
  const [isDraggingLogo, setIsDraggingLogo] = useState(false);
  const logoRef = useRef<HTMLButtonElement>(null);
  const dragState = useRef({
    pointerId: -1,
    offsetX: 0,
    offsetY: 0,
    startX: 0,
    startY: 0,
    moved: false,
  });
  const suppressLogoClick = useRef(false);

  useEffect(() => {
    const updatePosition = () => {
      const size = logoRef.current?.offsetWidth ?? 70;
      const margin = 12;
      setLogoPosition((current) => ({
        x: dockSide === "left" ? margin : window.innerWidth - size - margin,
        y: current
          ? Math.min(Math.max(current.y, margin), window.innerHeight - size - margin)
          : window.innerHeight - size - 18,
      }));
    };

    updatePosition();
    window.addEventListener("resize", updatePosition);
    return () => {
      window.removeEventListener("resize", updatePosition);
    };
  }, [dockSide]);

  function selectArea(nextArea: Area) {
    setArea(nextArea);
    setView(areaViews[nextArea][0]);
    setMenuOpen(false);
  }

  function handleLogoAction() {
    if (suppressLogoClick.current) {
      suppressLogoClick.current = false;
      return;
    }
    setMenuOpen((current) => !current);
  }

  function handleLogoPointerDown(event: ReactPointerEvent<HTMLButtonElement>) {
    if (menuOpen) return;
    const rect = event.currentTarget.getBoundingClientRect();
    dragState.current = {
      pointerId: event.pointerId,
      offsetX: event.clientX - rect.left,
      offsetY: event.clientY - rect.top,
      startX: event.clientX,
      startY: event.clientY,
      moved: false,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
    setLogoPosition({ x: rect.left, y: rect.top });
    setIsDraggingLogo(true);
  }

  function handleLogoPointerMove(event: ReactPointerEvent<HTMLButtonElement>) {
    if (!isDraggingLogo || dragState.current.pointerId !== event.pointerId) return;
    const size = event.currentTarget.offsetWidth;
    const margin = 8;
    const x = Math.min(
      Math.max(event.clientX - dragState.current.offsetX, margin),
      window.innerWidth - size - margin,
    );
    const y = Math.min(
      Math.max(event.clientY - dragState.current.offsetY, margin),
      window.innerHeight - size - margin,
    );
    if (
      Math.abs(event.clientX - dragState.current.startX) > 4 ||
      Math.abs(event.clientY - dragState.current.startY) > 4
    ) {
      dragState.current.moved = true;
    }
    setLogoPosition({ x, y });
  }

  function finishLogoDrag(event: ReactPointerEvent<HTMLButtonElement>) {
    if (!isDraggingLogo || dragState.current.pointerId !== event.pointerId) return;
    const size = event.currentTarget.offsetWidth;
    const margin = 12;
    const rect = event.currentTarget.getBoundingClientRect();
    const nextSide = rect.left + size / 2 < window.innerWidth / 2 ? "left" : "right";
    const y = Math.min(Math.max(rect.top, margin), window.innerHeight - size - margin);
    setDockSide(nextSide);
    setLogoPosition({
      x: nextSide === "left" ? margin : window.innerWidth - size - margin,
      y,
    });
    suppressLogoClick.current = dragState.current.moved;
    setIsDraggingLogo(false);
    dragState.current.pointerId = -1;
  }

  const sidebarStyle = logoPosition
    ? ({
        "--floating-x": `${logoPosition.x}px`,
        "--floating-y": `${logoPosition.y}px`,
      } as CSSProperties)
    : undefined;

  return (
    <main className={`workspace ${dark ? "dark-theme" : ""}`}>
      <aside
        className={`sidebar dock-${dockSide} ${menuOpen ? "is-open" : "is-collapsed"} ${isDraggingLogo ? "is-dragging" : ""}`}
        style={sidebarStyle}
      >
        <button
          aria-controls="primary-navigation"
          aria-expanded={menuOpen}
          aria-label={menuOpen ? "Hide navigation menu" : "Open navigation menu"}
          className="sidebar-brand has-tooltip"
          data-tooltip={menuOpen ? "Hide menu" : "Drag to move · Press to open"}
          type="button"
          onClick={handleLogoAction}
          onPointerCancel={finishLogoDrag}
          onPointerDown={handleLogoPointerDown}
          onPointerMove={handleLogoPointerMove}
          onPointerUp={finishLogoDrag}
          ref={logoRef}
        >
          <Brand compact />
        </button>
        <nav aria-hidden={!menuOpen} aria-label="Primary navigation" id="primary-navigation">
          {(["dashboard", "operations", "administration"] as Area[]).map((item) => (
            <button
              className={area === item ? "is-active" : ""}
              data-tooltip={areaLabels[item]}
              key={item}
              type="button"
              aria-label={areaLabels[item]}
              tabIndex={!menuOpen ? -1 : 0}
              onClick={() => selectArea(item)}
            >
              <span className="nav-icon">
                <AssetIcon src={areaAssets[item]} />
              </span>
              <span>{areaLabels[item]}</span>
            </button>
          ))}
        </nav>
      </aside>

      <section className="app-shell">
        <header className="topbar">
          <nav aria-label={`${areaLabels[area]} views`}>
            {areaViews[area].map((item) => (
              <button
                className={view === item ? "is-active" : ""}
                key={item}
                type="button"
                onClick={() => setView(item)}
              >
                <AssetIcon src={assets[item]} />
                {labels[item]}
              </button>
            ))}
          </nav>
        </header>

        <div className="page-content">
          <div className="view-stage" key={`${area}-${view}`}>
            <div className="page-heading">
              <div>
                <span className="eyebrow">{areaLabels[area]}</span>
                <h1>{labels[view]}</h1>
                <p>
                  {view === "dashboard"
                    ? `Good morning, ${name}. Here’s what’s happening today.`
                    : view === "prediction"
                      ? "Review demand forecasts generated by your active prediction models."
                      : view === "projection"
                        ? "Configure prediction models, schedules, and forecasting behavior."
                        : `Manage and review your ${labels[view].toLowerCase()} data.`}
                </p>
              </div>
              <button className="date-control" type="button">
                Today <span>⌄</span>
              </button>
            </div>
            <ViewContent
              view={view}
              name={name}
              dark={dark}
              onToggleDark={() => setDark((current) => !current)}
              onLogout={onLogout}
            />
          </div>
        </div>
      </section>
    </main>
  );
}

export default function App() {
  const [user, setUser] = useState("");
  return user ? (
    <Workspace name={user} onLogout={() => setUser("")} />
  ) : (
    <LoginScreen onLogin={setUser} />
  );
}
