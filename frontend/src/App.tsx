import { Suspense, lazy } from "react";
import { Route, Routes } from "react-router-dom";
import { Layout } from "@/components/Layout";
import { EmptyState, Skeleton } from "@/components/ui/primitives";

// Route-level code splitting: charts (Recharts), the viewer and PDF.js are only fetched when needed.
const Dashboard = lazy(() => import("@/pages/Dashboard"));
const History = lazy(() => import("@/pages/History"));
const Lab = lazy(() => import("@/pages/Lab"));
const UploadPage = lazy(() => import("@/pages/Upload"));
const Viewer = lazy(() => import("@/pages/Viewer"));

const Loading = () => (
  <div role="status" aria-label="Loading page" className="grid gap-3">
    <Skeleton className="h-10 w-64" />
    <Skeleton className="h-64" />
  </div>
);

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        {[
          ["index", <Dashboard key="d" />],
          ["upload", <UploadPage key="u" />],
          ["history", <History key="h" />],
          ["documents/:docId", <Viewer key="v" />],
          ["lab", <Lab key="l" />],
        ].map(([path, el]) => (
          <Route
            key={path as string}
            {...(path === "index" ? { index: true } : { path: path as string })}
            element={<Suspense fallback={<Loading />}>{el}</Suspense>}
          />
        ))}
        <Route
          path="*"
          element={<EmptyState title="Page not found">Use the navigation to continue.</EmptyState>}
        />
      </Route>
    </Routes>
  );
}
