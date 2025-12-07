import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes, Link } from "react-router-dom";
import SparkApp from "./App";
import OrpheusApp from "./OrpheusApp";
import "./styles.css";

function Layout({ children }: { children: React.ReactNode }) {
  return (
    <div className="layout">
      <nav className="top-nav">
        <h1>Speech Assistant Playground</h1>
        <div className="nav-links">
          <Link to="/spark">SparkTTS (Speech↔Speech)</Link>
          <Link to="/orpheus">Orpheus Streaming (Text→Speech)</Link>
        </div>
      </nav>
      <main>{children}</main>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <Routes>
        <Route
          path="/spark"
          element={
            <Layout>
              <SparkApp />
            </Layout>
          }
        />
        <Route
          path="/orpheus"
          element={
            <Layout>
              <OrpheusApp />
            </Layout>
          }
        />
        <Route path="/" element={<Navigate to="/spark" replace />} />
        <Route path="*" element={<Navigate to="/spark" replace />} />
      </Routes>
    </BrowserRouter>
  </React.StrictMode>,
);

