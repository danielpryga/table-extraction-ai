import { Route, Routes } from "react-router-dom";
import { Layout } from "@/components/Layout";
import { EmptyState } from "@/components/ui/primitives";
import Dashboard from "@/pages/Dashboard";
import History from "@/pages/History";
import Lab from "@/pages/Lab";
import UploadPage from "@/pages/Upload";
import Viewer from "@/pages/Viewer";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="upload" element={<UploadPage />} />
        <Route path="history" element={<History />} />
        <Route path="documents/:docId" element={<Viewer />} />
        <Route path="lab" element={<Lab />} />
        <Route
          path="*"
          element={<EmptyState title="Page not found">Use the navigation to continue.</EmptyState>}
        />
      </Route>
    </Routes>
  );
}
