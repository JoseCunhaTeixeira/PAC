import { useEffect, useMemo, useState, useSyncExternalStore, type ReactNode } from "react";
import { Routes, Route, NavLink, Link, useLocation, useNavigate } from "react-router-dom";
import HomePage from "./HomePage";
import ActiveComputingPage from "./processing/ActiveComputingPage";
import PassiveComputingPage from "./processing/PassiveComputingPage";
import PassiveActiveComputingPage from "./processing/PassiveActiveComputingPage";
import DispersionPickingPage from "./processing/DispersionPickingPage";
import InversionPage from "./processing/InversionPage";
import PetroInversionPage from "./processing/PetroInversionPage";
import VisualizationPage from "./processing/VisualizationPage";
import ChatPage from "./ChatPage";
import ModelingComputingPage from "./modeling/ComputingPage";
import ModelingVisualizationPage from "./modeling/VisualizationPage";
import AgentSettingsPopup from "./AgentSettingsPopup";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { appOf, type AppName, pageToOpen, tabAppOf } from "./components/apps";
import { useStayPut } from "./components/stayPut";
import { TabAppContext } from "./kit/pageTitle";
import { useStoredState } from "./kit/stored";
import { TipLayer } from "./components/TipLayer";
import { runsAt, useRunning } from "./components/running";
import { useAgentNews } from "./components/agentNews";
import { SettingsPopupContext } from "./components/agentSettings";
import { applyTheme, getInitialTheme, ThemeContext, type Theme } from "./theme";
import {
  ActiveIcon,
  CrosshairIcon,
  DepthIcon,
  EyeIcon,
  HomeIcon,
  MoonIcon,
  OutcropIcon,
  PassiveActiveIcon,
  PassiveIcon,
  PulseIcon,
  SidebarIcon,
  SparklesIcon,
  StrataIcon,
  SunIcon,
} from "./kit/icons";
import { Empty, Page } from "./kit/kit";
// PAC's version in the sidebar: the frontend's own, kept in step with pyproject.toml.
import packageJson from "../package.json";
import logoDeepWaveLight from "./assets/logo_DeepWave_lightmode.png";
import logoDeepWaveDark from "./assets/logo_DeepWave_darkmode.png";

interface NavItem {
  to: string;
  label: string;
  icon: ReactNode;
}

interface NavGroup {
  label: string | null;
  items: NavItem[];
}

// Each app's sidebar (components/apps.ts). Processing's: home, the AI agent who can do it all
// (its settings in a popup, from its page), then the workflow's order: records to images, images
// to curves and models, what came out. Modeling's: a synthetic line drawn and made, then what was
// made.
const NAV: Record<AppName, NavGroup[]> = {
  processing: [
    { label: null, items: [{ to: "/", label: "Home", icon: <HomeIcon /> }] },
    {
      label: "Automate",
      items: [{ to: "/agent", label: "AI agent", icon: <SparklesIcon /> }],
    },
    {
      label: "Compute",
      items: [
        { to: "/active", label: "Active", icon: <ActiveIcon /> },
        { to: "/passive", label: "Passive", icon: <PassiveIcon /> },
        { to: "/passive-active", label: "Passive-active", icon: <PassiveActiveIcon /> },
      ],
    },
    {
      label: "Analyse",
      items: [
        { to: "/dispersion-picking", label: "Dispersion picking", icon: <CrosshairIcon /> },
        { to: "/seismic-inversion", label: "Seismic inversion", icon: <DepthIcon /> },
        { to: "/petro-inversion", label: "Petrophysical inversion", icon: <OutcropIcon /> },
      ],
    },
    {
      label: "Review",
      items: [{ to: "/visualization", label: "Visualization", icon: <EyeIcon /> }],
    },
  ],
  modeling: [
    {
      label: null,
      items: [
        { to: "/modeling", label: "Computing", icon: <StrataIcon /> },
        { to: "/modeling/visualization", label: "Visualization", icon: <EyeIcon /> },
      ],
    },
  ],
};

// The switch's two apps, as the theme's switch shows its two looks; its hover says what each does.
const APPS: { app: AppName; label: string; tip: string; icon: ReactNode }[] = [
  {
    app: "processing",
    label: "Processing",
    tip: "Processing\nRecords to shear-wave velocity, a field profile's or a synthetic one's",
    icon: <PulseIcon size={15} />,
  },
  {
    app: "modeling",
    label: "Modeling",
    tip: "Modeling\nA synthetic line drawn, its records made by SPECFEM2D; its model, meshes and waves seen",
    icon: <StrataIcon size={15} />,
  },
];

// Each app's last page, which the switch opens.
const LAST_PAGES_KEY = "pac.apps.last_pages";
// Whether the sidebar shows its icons alone, kept for every visit.
const SIDEBAR_COLLAPSED_KEY = "pac.sidebar.collapsed";
// A window too narrow for the sidebar's names: its icons alone, whatever was chosen.
const NARROW_WINDOW = window.matchMedia("(max-width: 900px)");

/** Whether the window is too narrow for the sidebar's names, followed as it resizes. */
function useNarrowWindow(): boolean {
  return useSyncExternalStore(
    (changed) => {
      NARROW_WINDOW.addEventListener("change", changed);
      return () => NARROW_WINDOW.removeEventListener("change", changed);
    },
    () => NARROW_WINDOW.matches,
  );
}

// An address no page answers: said, and the way home.
function NoPage() {
  return (
    <Page title="No page">
      <Empty title="No page at this address.">
        <Link to="/">Open the home page</Link>
      </Empty>
    </Page>
  );
}

// The agent's news on its menu row: a new answer.
function NewsMark() {
  return <i className="sidebar-news" aria-label="New answer" data-tip="New answer" />;
}

export default function App() {
  const location = useLocation();
  const navigate = useNavigate();
  // The app the route belongs to, its page kept as its last for the switch to open again.
  const app = appOf(location.pathname);
  // The app the page's browser tab names, none on the pages that speak for PAC as a whole.
  const tabApp = APPS.find((one) => one.app === tabAppOf(location.pathname))?.label ?? null;
  const page = location.pathname + location.search;
  const [lastPages, setLastPages] = useStoredState<Partial<Record<AppName, string>>>(LAST_PAGES_KEY, {});
  if (lastPages[app] !== page) setLastPages({ ...lastPages, [app]: page });
  const [collapsed, setCollapsed] = useStoredState(SIDEBAR_COLLAPSED_KEY, false, "local");
  const narrow = useNarrowWindow();
  // The sidebar's icons alone, each page named on its hover: as chosen, or in a narrow window.
  const iconsOnly = collapsed || narrow;
  const [theme, setTheme] = useState<Theme>(() => getInitialTheme());
  // What runs, beside each page in the menu.
  const running = useRunning();
  const onAgentPage = location.pathname === "/agent";
  // Whether the agent answered while its page was not open: its menu row says so.
  const news = useAgentNews(running.conversations, onAgentPage);
  // The agent's settings popup, on its page only (opened there, or by itself while the
  // settings are incomplete), and its saves, for the chat to read them again.
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [saves, setSaves] = useState(0);
  const popup = useMemo(() => ({ open: () => setSettingsOpen(true), saved: saves }), [saves]);
  // What a page's menu row says beside it: work running there, or the agent's new answer.
  function marksOf(to: string) {
    const runs = runsAt(to, running);
    return { runs, told: to === "/agent" && !runs && news };
  }

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);
  // What a click presses stays where it is on screen while the page changes around it.
  useStayPut();

  return (
    <ThemeContext.Provider value={theme}>
      <SettingsPopupContext.Provider value={popup}>
      <div className="app">
        <aside className={iconsOnly ? "sidebar collapsed" : "sidebar"}>
          <Link to="/" className="sidebar-brand">
            <img src={theme === "dark" ? logoDeepWaveDark : logoDeepWaveLight} alt="DeepWave logo" />
            <div>
              <strong>PAC</strong>
              <small>Surface-wave imaging</small>
            </div>
          </Link>

          <div className="app-switch" role="group" aria-label="App">
            {APPS.map((one) => {
              // The other app's rows, hidden: their marks on its segment.
              const hidden = one.app === app ? [] : NAV[one.app].flatMap((group) => group.items.map((item) => marksOf(item.to)));
              const runs = hidden.some((marks) => marks.runs);
              const told = !runs && hidden.some((marks) => marks.told);
              return (
                <button
                  key={one.app}
                  type="button"
                  aria-label={one.label}
                  data-tip={one.tip}
                  aria-pressed={app === one.app}
                  className={app === one.app ? "active" : ""}
                  onClick={() => {
                    if (one.app !== app) navigate(pageToOpen(one.app, lastPages[one.app]));
                  }}
                >
                  {one.icon}
                  <span>{one.label}</span>
                  {runs && <i className="sidebar-running" aria-label="Running" data-tip="Running" />}
                  {told && <NewsMark />}
                </button>
              );
            })}
          </div>

          <nav className="sidebar-nav">
            {NAV[app].map((group) => {
              return (
                <div key={group.label ?? "top"} className="sidebar-group">
                  {group.label && <div className="sidebar-group-label">{group.label}</div>}
                  {group.items.map((item) => {
                    const { runs, told } = marksOf(item.to);
                    return (
                      <NavLink
                        key={item.to}
                        to={item.to}
                        end={item.to === "/" || item.to === "/agent" || item.to === "/modeling"}
                        className={({ isActive }) =>
                          "sidebar-link" + (isActive ? " active" : "") + (told ? " news" : "")
                        }
                        aria-label={iconsOnly ? item.label : undefined}
                        data-tip={iconsOnly ? item.label : undefined}
                      >
                        {item.icon}
                        <span>{item.label}</span>
                        {runs && (
                          <i
                            className="sidebar-running"
                            aria-label="Running"
                            data-tip={item.to === "/agent" ? "Answering" : "Running"}
                          />
                        )}
                        {told && <NewsMark />}
                      </NavLink>
                    );
                  })}
                </div>
              );
            })}
          </nav>

          <div className="sidebar-footer">
            {!narrow && (
              <button
                type="button"
                className="sidebar-toggle"
                aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                data-tip={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                onClick={() => setCollapsed(!collapsed)}
              >
                <SidebarIcon size={16} />
              </button>
            )}
            <span>v{packageJson.version}</span>
            <div className="theme-switch" role="group" aria-label="Theme">
              <button
                type="button"
                aria-label="Light mode"
                data-tip="Light mode"
                aria-pressed={theme === "light"}
                className={theme === "light" ? "active" : ""}
                onClick={() => setTheme("light")}
              >
                <SunIcon size={15} />
              </button>
              <button
                type="button"
                aria-label="Dark mode"
                data-tip="Dark mode"
                aria-pressed={theme === "dark"}
                className={theme === "dark" ? "active" : ""}
                onClick={() => setTheme("dark")}
              >
                <MoonIcon size={15} />
              </button>
            </div>
          </div>
        </aside>

        <TipLayer />
        <main className="app-main">
          <ErrorBoundary resetKey={location.pathname}>
          <TabAppContext.Provider value={tabApp}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/active" element={<ActiveComputingPage />} />
            <Route path="/passive" element={<PassiveComputingPage />} />
            <Route path="/passive-active" element={<PassiveActiveComputingPage />} />
            <Route path="/dispersion-picking" element={<DispersionPickingPage />} />
            <Route path="/seismic-inversion" element={<InversionPage />} />
            <Route path="/petro-inversion" element={<PetroInversionPage />} />
            <Route path="/visualization" element={<VisualizationPage />} />
            <Route path="/agent" element={<ChatPage />} />
            <Route path="/modeling" element={<ModelingComputingPage />} />
            <Route path="/modeling/visualization" element={<ModelingVisualizationPage />} />
            <Route path="*" element={<NoPage />} />
          </Routes>
          </TabAppContext.Provider>
          </ErrorBoundary>
        </main>
        <AgentSettingsPopup
          open={settingsOpen && onAgentPage}
          answering={running.agent}
          onClose={() => setSettingsOpen(false)}
          onSaved={() => setSaves((count) => count + 1)}
        />
      </div>
      </SettingsPopupContext.Provider>
    </ThemeContext.Provider>
  );
}
