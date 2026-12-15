import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import { APP_BASE } from "./lib/config";
import { consumeSpaRedirect } from "./spa-redirect";
import "./index.css";

consumeSpaRedirect();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter basename={APP_BASE.replace(/\/$/, "") || undefined}>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
