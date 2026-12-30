import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  Link,
  NavLink,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from "react-router-dom";
import {
  Mic,
  House,
  LayoutDashboard,
  History,
  Bot,
  FlaskConical,
  Heart,
  UserRound,
  Menu,
  X,
  ArrowRight,
  AudioLines,
  FileText,
  ShieldCheck,
  Headphones,
} from "lucide-react";
import { api, post, setToken } from "./api";
import RecordPage from "./Record";
import { Detail, Sessions } from "./History";
import { Research, Chat } from "./Extras";
import "./style.css";

function Home() {
  return (
    <>
      <div className="hero">
        <div>
          <div className="eyebrow">
            <AudioLines />
            Heart sound studio
          </div>
          <h1>
            Listen to your
            <br />
            <em>heart sounds.</em>
          </h1>
          <p>
            Record a 30-second clip, check its quality and explore your heart
            sound waveform.
          </p>
          <div className="actions">
            <Link to="/record" className="primary">
              <Mic />
              Record sounds
            </Link>
            <Link to="/research" className="plain">
              Research demo <ArrowRight />
            </Link>
          </div>
        </div>
        <div className="art" aria-hidden>
          <div className="orbit">
            <div className="phone">
              <div className="speaker" />
              <div className="phoneMic">
                <Mic strokeWidth={1.7} size={60} />
              </div>
              <div className="dots">
                <i />
                <i />
                <i />
              </div>
            </div>
            <div className="sticker">
              <Heart fill="#eb796e" color="#eb796e" size={36} />
            </div>
          </div>
        </div>
      </div>
      <h2 className="intro">How it works</h2>
      <div className="steps">
        {[
          [
            Mic,
            "Record or upload",
            "Use a phone microphone in a quiet room or select a saved audio file.",
          ],
          [
            Headphones,
            "Review your clip",
            "Listen back, retry if needed and choose what to save.",
          ],
          [
            FileText,
            "Explore results",
            "Check sound quality, see supported BPM estimates and export a report.",
          ],
        ].map(([Icon, title, copy]: any, i) => (
          <div className="panel" key={i}>
            <div className="between">
              <span className="tile">
                <Icon size={24} />
              </span>
              <span className="num">0{i + 1}</span>
            </div>
            <h3>{title}</h3>
            <p>{copy}</p>
          </div>
        ))}
      </div>
    </>
  );
}
type Session = { email: string; csrf: string };
function Account({
  user,
  change,
}: {
  user: Session | null;
  change: (v: Session | null) => void;
}) {
  const [register, toggle] = useState(false),
    [error, fail] = useState(""),
    [busy, wait] = useState(false),
    nav = useNavigate(),
    location = useLocation();
  async function action(fn: () => Promise<Session | null>) {
    wait(true);
    fail("");
    try {
      const next = await fn();
      change(next);
      nav(
        next
          ? location.pathname === "/profile"
            ? "/dashboard"
            : location.pathname
          : "/",
      );
    } catch (e: any) {
      fail(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <section className="panel account">
      {user ? (
        <>
          <h1>Profile</h1>
          <p>{user.email}</p>
          <p>
            Saved sessions include graph data, results and any notes. Original
            audio is optional. Deleting your account removes all sessions and
            associated data.
          </p>
          <button
            disabled={busy}
            onClick={() =>
              action(async () => {
                await post("/auth/logout");
                return null;
              })
            }
          >
            Sign out
          </button>
          <button
            className="danger"
            disabled={busy}
            onClick={() => {
              if (
                confirm(
                  "Delete your account and all saved sessions permanently?",
                )
              )
                action(async () => {
                  await api("/profile", { method: "DELETE" });
                  return null;
                });
            }}
          >
            Delete account
          </button>
        </>
      ) : (
        <>
          <h1>{register ? "Create account" : "Sign in"}</h1>
          <p>
            Access your private history, reports and CardioBot across devices.
          </p>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const body = Object.fromEntries(new FormData(e.currentTarget));
              action(() =>
                post(register ? "/auth/register" : "/auth/login", body),
              );
            }}
          >
            <label>
              Email
              <input name="email" required type="email" autoComplete="email" />
            </label>
            <label>
              Password
              <input
                name="password"
                type="password"
                required
                minLength={10}
                maxLength={128}
                autoComplete={register ? "new-password" : "current-password"}
              />
            </label>
            <small>Use at least 10 characters.</small>
            <button disabled={busy}>
              {busy ? "Please wait…" : register ? "Create account" : "Sign in"}
            </button>
          </form>
          <button
            className="plain"
            onClick={() => {
              toggle(!register);
              fail("");
            }}
          >
            {register ? "Already registered? Sign in" : "Create an account"}
          </button>
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}

const navItems = [
  ["/", "Home", House],
  ["/record", "Record", Mic],
  ["/dashboard", "Dashboard", LayoutDashboard],
  ["/history", "History", History],
  ["/chat", "CardioBot", Bot],
  ["/research", "Research", FlaskConical],
] as const;
function App() {
  const [user, set] = useState<Session | null>(),
    [open, menu] = useState(false);
  const location = useLocation();
  function change(u: Session | null) {
    setToken(u?.csrf || "");
    set(u);
  }
  useEffect(() => {
    api("/profile").then(change, () => change(null));
  }, []);
  useEffect(() => {
    menu(false);
    window.scrollTo(0, 0);
  }, [location]);
  const account = <Account user={user || null} change={change} />;
  return (
    <div className="shell">
      <aside className="side">
        <Link to="/" className="brand">
          <span>
            <Heart fill="currentColor" size={21} />
          </span>
          CardioSense
        </Link>
        <button
          className="plain menu"
          aria-label="Navigation"
          aria-expanded={open}
          onClick={() => menu(!open)}
        >
          {open ? <X /> : <Menu />}
        </button>
        <nav className={open ? "open" : ""}>
          {navItems.map(([to, label, Icon]) => (
            <NavLink key={to} to={to}>
              <Icon />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="private">
          <ShieldCheck />
          You choose what to save
        </div>
      </aside>
      <main>
        <header>
          <span className="tag">
            <FlaskConical size={15} />
            Research prototype
          </span>
          <Link to="/profile" className="plain">
            <UserRound />
            {user ? "Profile" : "Sign in"}
          </Link>
        </header>
        <article>
          {import.meta.env.VITE_HOSTED_DEMO === "1" && (
            <p className="warn">
              <b>Public demo.</b> Use synthetic audio and test accounts only.
              The server processes uploads. Accounts and saved sessions disappear
              when the service sleeps, restarts or redeploys.
            </p>
          )}
          {user === undefined ? (
            <p>Opening CardioSense…</p>
          ) : (
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/profile" element={account} />
              <Route path="/record" element={<RecordPage signed={!!user} />} />
              <Route
                path="/dashboard"
                element={
                  user ? <Sessions key="dashboard" dashboard /> : account
                }
              />
              <Route
                path="/history"
                element={user ? <Sessions key="history" /> : account}
              />
              <Route
                path="/history/:id"
                element={user ? <Detail /> : account}
              />
              <Route path="/chat" element={user ? <Chat /> : account} />
              <Route path="/research" element={<Research />} />
              <Route
                path="*"
                element={<Link to="/">Page not found · Return home</Link>}
              />
            </Routes>
          )}
          <footer>
            <b>For research only.</b> CardioSense cannot diagnose or rule out
            heart problems. Discuss symptoms or concerns with a healthcare
            professional. For current severe chest pain, severe breathing
            difficulty or fainting, call local emergency services now. Don’t
            wait for a recording or reply.
          </footer>
        </article>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
);
