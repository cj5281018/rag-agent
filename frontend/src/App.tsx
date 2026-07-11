import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import FrontLayout from "./pages/front/Layout";
import ChatPage from "./pages/front/ChatPage";
import AdminLayout from "./pages/admin/AdminLayout";
import KnowledgePage from "./pages/admin/KnowledgePage";
import KbDetailPage from "./pages/admin/KbDetailPage";
import TraceListPage from "./pages/admin/TraceListPage";
import TraceDetailPage from "./pages/admin/TraceDetailPage";
import { ChatProvider } from "./context/chat";

export default function App() {
  return (
    <BrowserRouter>
      <ChatProvider>
        <Routes>
          {/* Front-stage */}
          <Route element={<FrontLayout />}>
            <Route path="/" element={<ChatPage />} />
          </Route>
          {/* Admin */}
          <Route path="/admin" element={<AdminLayout />}>
            <Route index element={<Navigate to="/admin/knowledge" replace />} />
            <Route path="knowledge" element={<KnowledgePage />} />
            <Route path="knowledge/:kbName" element={<KbDetailPage />} />
            <Route path="traces" element={<TraceListPage />} />
            <Route path="traces/:runId" element={<TraceDetailPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </ChatProvider>
    </BrowserRouter>
  );
}
