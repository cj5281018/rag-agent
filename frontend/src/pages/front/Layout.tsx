import { Outlet, useNavigate } from "react-router-dom";
import Sidebar from "../../components/layout/Sidebar";
import { useChat } from "../../context/chat";
import { useEffect, useRef } from "react";

export default function Layout() {
  const navigate = useNavigate();
  const { sessions, loadingSessions, createSession } = useChat();
  const autoCreated = useRef(false);

  const handleNewChat = async () => {
    const id = await createSession();
    if (id) navigate("/");
  };

  // Auto-create first session after sessions are loaded
  useEffect(() => {
    if (autoCreated.current) return;
    if (loadingSessions) return; // wait for loading to finish
    if (sessions.length === 0) {
      autoCreated.current = true;
      createSession();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadingSessions, sessions.length]);

  return (
    <div className="flex h-screen bg-white">
      <Sidebar onNewChat={handleNewChat} />
      <div className="flex-1 flex flex-col min-w-0">
        <Outlet />
      </div>
    </div>
  );
}
