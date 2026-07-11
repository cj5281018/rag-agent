import { NavLink, Outlet, Link } from "react-router-dom";
import { Database, Workflow, ArrowLeft, Shield } from "lucide-react";

export default function AdminLayout() {
  return (
    <div className="flex h-screen bg-white">
      {/* Admin Sidebar */}
      <div className="w-56 bg-gray-50 border-r border-gray-200 flex flex-col h-full">
        <div className="p-4 border-b border-gray-200">
          <div className="flex items-center gap-2">
            <Shield size={20} className="text-blue-600" />
            <h1 className="text-lg font-bold text-gray-800">管理后台</h1>
          </div>
          <p className="text-xs text-gray-500 mt-0.5">知识库与链路追踪</p>
        </div>

        <nav className="p-2 space-y-1 flex-1">
          <span className="text-xs font-medium text-gray-400 uppercase px-1">导航</span>
          <NavLink
            to="/admin/knowledge"
            className={({ isActive }) =>
              `flex items-center gap-2 px-3 py-2 rounded-md text-sm ${
                isActive ? "bg-blue-50 text-blue-700 font-medium" : "text-gray-700 hover:bg-gray-100"
              }`
            }
          >
            <Database size={18} />
            知识库管理
          </NavLink>
          <NavLink
            to="/admin/traces"
            className={({ isActive }) =>
              `flex items-center gap-2 px-3 py-2 rounded-md text-sm ${
                isActive ? "bg-blue-50 text-blue-700 font-medium" : "text-gray-700 hover:bg-gray-100"
              }`
            }
          >
            <Workflow size={18} />
            链路追踪
          </NavLink>
        </nav>

        <div className="p-2 border-t border-gray-200">
          <Link
            to="/"
            className="flex items-center gap-2 px-3 py-2 rounded-md text-sm text-gray-500 hover:bg-gray-100 transition-colors"
          >
            <ArrowLeft size={18} />
            回到前台
          </Link>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <Outlet />
      </div>
    </div>
  );
}
