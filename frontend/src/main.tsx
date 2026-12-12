import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "./index.css";
import "./kit/kit.css";
import App from "./App.tsx";

// PAC's fonts, shipped with it so that its pages lay out the same on every computer, loaded
// before anything is drawn: a canvas writes its words once, in the font it has then.
const FONTS = ['1em "Inter Variable"', '1em "JetBrains Mono Variable"'];

void Promise.allSettled(FONTS.map((font) => document.fonts.load(font))).then(() =>
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </StrictMode>,
  ),
);
