import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Routes, Route, NavLink, Link, Navigate, useLocation, useNavigate, useNavigationType } from "react-router-dom";
import HomePage from "./HomePage";
import ActiveComputingPage from "./processing/ActiveComputingPage";
import PassiveComputingPage from "./processing/PassiveComputingPage";
import PassiveActiveComputingPage from "./processing/PassiveActiveComputingPage";
import DispersionPickingPage from "./processing/DispersionPickingPage";
import InversionPage from "./processing/InversionPage";
import PetroInversionPage from "./processing/PetroInversionPage";
import VisualizationPage from "./processing/VisualizationPage";
import ChatPage from "./ChatPage";
import ModelingDrawingPage from "./modeling/DrawingPage";
import ModelingVisualizationPage from "./modeling/VisualizationPage";
import AgentSettingsPopup from "./AgentSettingsPopup";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { appOf, type AppName, FIRST_PAGES, pageToOpen, tabAppOf } from "./components/apps";
import { useStayPut } from "./components/stayPut";
import { useMediaQuery, usePhone } from "./kit/media";
import { useModal } from "./kit/modal";
import { TabAppContext } from "./kit/pageTitle";
import { useStoredState } from "./kit/stored";
import { TipLayer } from "./components/TipLayer";
import { runsAt, useRunning } from "./components/running";
import { useAgentNews } from "./components/agentNews";
import { SettingsPopupContext } from "./components/agentSettings";
import { applyTheme, getInitialTheme, ThemeContext, type Theme } from "./theme";
import {
  ActiveIcon,
  CrossIcon,
  CrosshairIcon,
  DepthIcon,
  EyeIcon,
  MenuIcon,
  MoonIcon,
  OutcropIcon,
  PassiveActiveIcon,
  PassiveIcon,
  PencilIcon,
  PulseIcon,
  SidebarIcon,
  SparklesIcon,
  StrataIcon,
  SunIcon,
} from "./kit/icons";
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
  label: string;
  items: NavItem[];
}

// Each app's pages, under the switch (components/apps.ts). Processing's: the AI agent who can do
// it all (its settings in a popup, from its page), then the workflow's order: records to images,
// images to curves and models, what came out. Modeling's: a synthetic profile drawn and modeled,
// then what was modeled.
const NAV: Record<AppName, NavGroup[]> = {
  processing: [
    {
      label: "Automate",
      items: [{ to: "/processing/agent", label: "AI agent", icon: <SparklesIcon /> }],
    },
    {
      label: "Compute",
      items: [
        { to: "/processing/active", label: "Active", icon: <ActiveIcon /> },
        { to: "/processing/passive", label: "Passive", icon: <PassiveIcon /> },
        { to: "/processing/passive-active", label: "Passive-active", icon: <PassiveActiveIcon /> },
      ],
    },
    {
      label: "Analyze",
      items: [
        { to: "/processing/dispersion-picking", label: "Dispersion picking", icon: <CrosshairIcon /> },
        { to: "/processing/seismic-inversion", label: "Seismic inversion", icon: <DepthIcon /> },
        { to: "/processing/petro-inversion", label: "Petrophysical inversion", icon: <OutcropIcon /> },
      ],
    },
    {
      label: "Review",
      items: [{ to: "/processing/visualization", label: "Visualization", icon: <EyeIcon /> }],
    },
  ],
  modeling: [
    {
      label: "Compute",
      items: [{ to: "/modeling/drawing", label: "Drawing", icon: <PencilIcon /> }],
    },
    {
      label: "Review",
      items: [{ to: "/modeling/visualization", label: "Visualization", icon: <EyeIcon /> }],
    },
  ],
};

// The switch's two apps, as the theme's switch shows its two looks; neither chosen on the home
// page, no app's (the logo leads to it).
const APPS: { app: AppName; label: string; icon: ReactNode }[] = [
  { app: "processing", label: "Processing", icon: <PulseIcon size={15} /> },
  { app: "modeling", label: "Modeling", icon: <StrataIcon size={15} /> },
];

// Each app's last page, which the switch opens.
const LAST_PAGES_KEY = "pac.apps.last_pages";
// Whether the sidebar shows its icons alone, kept for every visit.
const SIDEBAR_COLLAPSED_KEY = "pac.sidebar.collapsed";
// A window too narrow for the sidebar's names: its icons alone, whatever was chosen.
const NARROW_WINDOW = "(max-width: 900px)";

// The agent's news on its menu row: a new answer.
function NewsMark() {
  return <i className="sidebar-news" aria-label="New answer" data-tip="New answer" />;
}

/** A phone's menu: the sidebar's content, named, over the page from its left, closed by ✕, Escape,
 * a tap beside it, or a page chosen in it. */
function MenuPanel({ open, onClose, children }: { open: boolean; onClose: () => void; children: ReactNode }) {
  const modal = useModal(open, onClose);
  return (
    <dialog
      {...modal}
      className="menu-panel"
      aria-label="Menu"
      onClick={(event) => {
        if (event.target === event.currentTarget || (event.target as Element).closest("a")) onClose();
      }}
    >
      <button type="button" className="ghost menu-close" aria-label="Close" onClick={onClose}>
        <CrossIcon size={18} />
      </button>
      {children}
    </dialog>
  );
}

export default function App() {
  const location = useLocation();
  const navigate = useNavigate();
  // The app the route belongs to (none on the home page), its page kept as its last for the
  // switch to open again.
  const app = appOf(location.pathname);
  // The app the page's browser tab names, none on the pages that speak for PAC as a whole.
  const tabApp = APPS.find((one) => one.app === tabAppOf(location.pathname))?.label ?? null;
  const page = location.pathname + location.search;
  const [lastPages, setLastPages] = useStoredState<Partial<Record<AppName, string>>>(LAST_PAGES_KEY, {});
  if (app !== null && lastPages[app] !== page) setLastPages({ ...lastPages, [app]: page });
  const [collapsed, setCollapsed] = useStoredState(SIDEBAR_COLLAPSED_KEY, false, "local");
  const narrow = useMediaQuery(NARROW_WINDOW);
  // A phone: a bar on top in place of the sidebar, its ☰ opening the menu over the page.
  const phone = usePhone();
  const [menuOpen, setMenuOpen] = useState(false);
  const [menuPath, setMenuPath] = useState(location.pathname);
  // Closed once a page is opened, and where the screen is no longer a phone's.
  if (menuPath !== location.pathname) {
    setMenuPath(location.pathname);
    setMenuOpen(false);
  }
  if (menuOpen && !phone) setMenuOpen(false);
  // The sidebar's icons alone, each page named on its hover: as chosen, or in a narrow window.
  const iconsOnly = collapsed || narrow;
  const [theme, setTheme] = useState<Theme>(() => getInitialTheme());
  // What runs, beside each page in the menu.
  const running = useRunning();
  const onAgentPage = location.pathname === "/processing/agent";
  // Whether the agent answered while its page was not open: its menu row says so.
  const news = useAgentNews(running.conversations, onAgentPage);
  // The agent's settings popup, on its page only (opened there, or by itself while the
  // settings are incomplete), and its saves, for the chat to read them again.
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [saves, setSaves] = useState({ count: 0, cleared: false });
  const popup = useMemo(() => ({ open: () => setSettingsOpen(true), saved: saves.count, cleared: saves.cleared }), [saves]);
  // What a page's menu row says beside it: work running there, or the agent's new answer.
  function marksOf(to: string) {
    const runs = runsAt(to, running);
    return { runs, told: to === "/processing/agent" && !runs && news };
  }

  // The sidebar's content: in the sidebar, or named in a phone's menu (no toggle there).
  const sidebarContent = (namesHidden: boolean, toggle: boolean) => (
    <>
      <Link to="/" className="sidebar-brand">
        <img src={theme === "dark" ? logoDeepWaveDark : logoDeepWaveLight} alt="DeepWave logo" />
        <div>
          <strong>PAC</strong>
          <small>Surface-wave imaging</small>
        </div>
      </Link>

      <div className="app-switch" role="group" aria-label="App">
        {APPS.map((one) => {
          // An app's rows, hidden while it is not shown: their marks on its segment.
          const hidden = one.app === app ? [] : NAV[one.app].flatMap((group) => group.items.map((item) => marksOf(item.to)));
          const runs = hidden.some((marks) => marks.runs);
          const told = !runs && hidden.some((marks) => marks.told);
          return (
            <button
              key={one.app}
              type="button"
              aria-label={one.label}
              data-tip={namesHidden ? one.label : undefined}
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
        {(app === null ? [] : NAV[app]).map((group) => {
          return (
            <div key={group.label} className="sidebar-group">
              <div className="sidebar-group-label">{group.label}</div>
              {group.items.map((item) => {
                const { runs, told } = marksOf(item.to);
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    className={({ isActive }) =>
                      "sidebar-link" + (isActive ? " active" : "") + (told ? " news" : "")
                    }
                    aria-label={namesHidden ? item.label : undefined}
                    data-tip={namesHidden ? item.label : undefined}
                  >
                    {item.icon}
                    <span>{item.label}</span>
                    {runs && (
                      <i
                        className="sidebar-running"
                        aria-label="Running"
                        data-tip={item.to === "/processing/agent" ? "Answering" : "Running"}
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

      {/* Its foot's buttons say what they do by their icons alone: no hover. */}
      <div className="sidebar-footer">
        {toggle && (
          <button
            type="button"
            className="sidebar-toggle"
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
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
            aria-pressed={theme === "light"}
            className={theme === "light" ? "active" : ""}
            onClick={() => setTheme("light")}
          >
            <SunIcon size={15} />
          </button>
          <button
            type="button"
            aria-label="Dark mode"
            aria-pressed={theme === "dark"}
            className={theme === "dark" ? "active" : ""}
            onClick={() => setTheme("dark")}
          >
            <MoonIcon size={15} />
          </button>
        </div>
      </div>
    </>
  );
  const pageName = app === null ? "PAC" : (NAV[app].flatMap((group) => group.items).find((item) => item.to === location.pathname)?.label ?? "PAC");

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);
  // What a click presses stays where it is on screen while the page changes around it.
  useStayPut();
  // A page opened shows its top, not the place the page before was scrolled to; going back or
  // forward, the browser's.
  const navigationType = useNavigationType();
  const shownPath = useRef(location.pathname);
  useLayoutEffect(() => {
    if (location.pathname === shownPath.current) return;
    shownPath.current = location.pathname;
    if (navigationType !== "POP") window.scrollTo(0, 0);
  }, [location.pathname, navigationType]);

  return (
    <ThemeContext.Provider value={theme}>
      <SettingsPopupContext.Provider value={popup}>
      <div className="app">
        {phone ? (
          <>
            <header className="top-bar">
              <Link to="/" className="top-bar-brand">
                <img src={theme === "dark" ? logoDeepWaveDark : logoDeepWaveLight} alt="DeepWave logo" />
              </Link>
              <span className="top-bar-page">{pageName}</span>
              <button type="button" className="ghost top-bar-menu" aria-label="Menu" aria-expanded={menuOpen} onClick={() => setMenuOpen(true)}>
                <MenuIcon size={22} />
              </button>
            </header>
            <MenuPanel open={menuOpen} onClose={() => setMenuOpen(false)}>
              <div className="sidebar">{sidebarContent(false, false)}</div>
            </MenuPanel>
          </>
        ) : (
          // Every hover in it opens beside its element, the icons' too where they show alone.
          <aside className={iconsOnly ? "sidebar collapsed" : "sidebar"} data-tip-place="right">
            {sidebarContent(iconsOnly, !narrow)}
          </aside>
        )}

        <TipLayer />
        <main className="app-main">
          <ErrorBoundary resetKey={location.pathname}>
          <TabAppContext.Provider value={tabApp}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/processing/active" element={<ActiveComputingPage />} />
            <Route path="/processing/passive" element={<PassiveComputingPage />} />
            <Route path="/processing/passive-active" element={<PassiveActiveComputingPage />} />
            <Route path="/processing/dispersion-picking" element={<DispersionPickingPage />} />
            <Route path="/processing/seismic-inversion" element={<InversionPage />} />
            <Route path="/processing/petro-inversion" element={<PetroInversionPage />} />
            <Route path="/processing/visualization" element={<VisualizationPage />} />
            <Route path="/processing/agent" element={<ChatPage />} />
            <Route path="/modeling/drawing" element={<ModelingDrawingPage />} />
            <Route path="/modeling/visualization" element={<ModelingVisualizationPage />} />
            {/* An address no page answers: its app's first page, else the home page. */}
            <Route path="/processing/*" element={<Navigate to={FIRST_PAGES.processing} replace />} />
            <Route path="/modeling/*" element={<Navigate to={FIRST_PAGES.modeling} replace />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
          </TabAppContext.Provider>
          </ErrorBoundary>
        </main>
        <AgentSettingsPopup
          open={settingsOpen && onAgentPage}
          answering={running.agent}
          onClose={() => setSettingsOpen(false)}
          onSaved={(cleared) => setSaves((previous) => ({ count: previous.count + 1, cleared }))}
        />
      </div>
      </SettingsPopupContext.Provider>
    </ThemeContext.Provider>
  );
}
