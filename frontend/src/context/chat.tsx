import React, { createContext, useContext, useReducer, useCallback, useRef, useEffect } from "react";
import {
  listConversations,
  createConversation,
  deleteConversation,
  renameConversation,
  Conversation,
} from "../api/conversations";

// Types
export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
};

export type Source = {
  doc_name?: string;
  score?: number;
  content?: string;
};

export type Session = {
  id: string;
  title: string;
  created_at?: string;
  updated_at?: string;
  message_count?: number;
};

type ChatState = {
  sessions: Session[];
  currentSessionId: string | null;
  messages: Message[];
  isStreaming: boolean;
  selectedKb: string | null;
  loadingSessions: boolean;
};

type Action =
  | { type: "SET_SESSIONS"; sessions: Session[] }
  | { type: "ADD_SESSION"; session: Session }
  | { type: "SELECT_SESSION"; id: string }
  | { type: "DELETE_SESSION"; id: string }
  | { type: "UPDATE_SESSION_TITLE"; id: string; title: string }
  | { type: "ADD_MESSAGE"; message: Message }
  | { type: "APPEND_TO_MESSAGE"; id: string; text: string }
  | { type: "SET_SOURCES"; id: string; sources: Source[] }
  | { type: "SET_STREAMING"; isStreaming: boolean }
  | { type: "SELECT_KB"; kbName: string | null }
  | { type: "SET_LOADING_SESSIONS"; loading: boolean }
  | { type: "SET_MESSAGES"; messages: Message[] }; // 从后端加载消息

let msgCounter = 0;
function nextMsgId() {
  msgCounter++;
  return `msg_${Date.now()}_${msgCounter}`;
}

function chatReducer(state: ChatState, action: Action): ChatState {
  switch (action.type) {
    case "SET_SESSIONS":
      return { ...state, sessions: action.sessions, loadingSessions: false };
    case "ADD_SESSION":
      return {
        ...state,
        sessions: [action.session, ...state.sessions],
        currentSessionId: action.session.id,
        messages: [],
        isStreaming: false,
      };
    case "SELECT_SESSION":
      return {
        ...state,
        currentSessionId: action.id,
        messages: [], // 清空，selectSession 会异步加载
        isStreaming: false,
      };
    case "DELETE_SESSION": {
      const sessions = state.sessions.filter((s) => s.id !== action.id);
      const currentSessionId =
        state.currentSessionId === action.id
          ? sessions.length > 0
            ? sessions[0].id
            : null
          : state.currentSessionId;
      return {
        ...state,
        sessions,
        currentSessionId,
        messages: currentSessionId !== state.currentSessionId ? [] : state.messages,
        isStreaming: false,
      };
    }
    case "UPDATE_SESSION_TITLE":
      return {
        ...state,
        sessions: state.sessions.map((s) =>
          s.id === action.id ? { ...s, title: action.title } : s
        ),
      };
    case "ADD_MESSAGE": {
      // 每次添加消息时自增当前会话的消息数
      const sessions = state.currentSessionId
        ? state.sessions.map((s) =>
            s.id === state.currentSessionId
              ? { ...s, message_count: (s.message_count || 0) + 1 }
              : s
          )
        : state.sessions;
      return { ...state, messages: [...state.messages, action.message], sessions };
    }
    case "APPEND_TO_MESSAGE":
      return {
        ...state,
        messages: state.messages.map((m) =>
          m.id === action.id ? { ...m, content: m.content + action.text } : m
        ),
      };
    case "SET_SOURCES":
      return {
        ...state,
        messages: state.messages.map((m) =>
          m.id === action.id ? { ...m, sources: action.sources } : m
        ),
      };
    case "SET_STREAMING":
      return { ...state, isStreaming: action.isStreaming };
    case "SET_MESSAGES":
      return { ...state, messages: action.messages, isStreaming: false };
    case "SELECT_KB":
      return { ...state, selectedKb: action.kbName };
    case "SET_LOADING_SESSIONS":
      return { ...state, loadingSessions: action.loading };
    default:
      return state;
  }
}

const initialState: ChatState = {
  sessions: [],
  currentSessionId: null,
  messages: [],
  isStreaming: false,
  selectedKb: null,
  loadingSessions: true,
};

type ChatContextValue = {
  state: ChatState;
  dispatch: React.Dispatch<Action>;
  createSession: () => Promise<string | null>;
  selectSession: (id: string) => void;
  deleteSession: (id: string) => Promise<void>;
  renameSession: (id: string, title: string) => Promise<void>;
  sendMessage: (question: string) => void;
  cancelStream: () => void;
  selectKb: (kbName: string | null) => void;
};

const ChatContext = createContext<ChatContextValue | null>(null);

export function ChatProvider({ children }: { children: React.ReactNode }) {
  const [state, dispatch] = useReducer(chatReducer, initialState);
  const abortRef = useRef<AbortController | null>(null);

  // Load sessions from backend on mount
  useEffect(() => {
    (async () => {
      try {
        const convs = await listConversations();
        const sessions: Session[] = convs.map((c: Conversation) => ({
          id: c.id,
          title: c.title || "新对话",
          created_at: c.created_at,
          updated_at: c.updated_at,
          message_count: c.message_count,
        }));
        dispatch({ type: "SET_SESSIONS", sessions });
      } catch (e) {
        console.warn("Failed to load sessions:", e);
        dispatch({ type: "SET_SESSIONS", sessions: [] });
      }
    })();
  }, []);

  const createSession = useCallback(async () => {
    try {
      const conv = await createConversation();
      const session: Session = {
        id: conv.id,
        title: conv.title || "新对话",
        created_at: conv.created_at,
        updated_at: conv.updated_at,
        message_count: conv.message_count,
      };
      dispatch({ type: "ADD_SESSION", session });
      return conv.id;
    } catch (e) {
      console.warn("Failed to create session:", e);
      return null;
    }
  }, []);

  const selectSession = useCallback(async (id: string) => {
    dispatch({ type: "SELECT_SESSION", id });
    // 从后端加载消息历史
    try {
      const { getConversationMessages } = await import("../api/conversations");
      const msgs = await getConversationMessages(id);
      const messages = msgs.map((m, i) => ({
        id: `hist_${i}`,
        role: m.role === "assistant" ? "assistant" as const : "user" as const,
        content: m.content,
      }));
      dispatch({ type: "SET_MESSAGES", messages });
    } catch (e) {
      console.warn("Failed to load messages:", e);
    }
  }, []);

  const deleteSession = useCallback(async (id: string) => {
    try {
      await deleteConversation(id);
    } catch (e) {
      console.warn("Failed to delete session:", e);
    }
    dispatch({ type: "DELETE_SESSION", id });
  }, []);

  const renameSession = useCallback(async (id: string, title: string) => {
    try {
      await renameConversation(id, title);
      dispatch({ type: "UPDATE_SESSION_TITLE", id, title });
    } catch (e) {
      console.warn("Failed to rename session:", e);
    }
  }, []);

  const cancelStream = useCallback(() => {
    abortRef.current?.abort();
    dispatch({ type: "SET_STREAMING", isStreaming: false });
  }, []);

  const sendMessage = useCallback(
    async (question: string) => {
      let sessionId = state.currentSessionId;

      // If no current session, create one
      if (!sessionId) {
        try {
          const conv = await createConversation();
          sessionId = conv.id;
          const session: Session = {
            id: conv.id,
            title: conv.title || "新对话",
          };
          dispatch({ type: "ADD_SESSION", session });
        } catch (e) {
          console.error("Failed to create session:", e);
          return;
        }
      }

      const userMsg = { id: nextMsgId(), role: "user" as const, content: question };
      dispatch({ type: "ADD_MESSAGE", message: userMsg });

      const assistantId = nextMsgId();
      dispatch({
        type: "ADD_MESSAGE",
        message: { id: assistantId, role: "assistant", content: "" },
      });
      dispatch({ type: "SET_STREAMING", isStreaming: true });

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question,
            conversation_id: sessionId,
            kb_names: state.selectedKb ? [state.selectedKb] : null,
            stream: true,
          }),
          signal: controller.signal,
        });

        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const reader = response.body?.getReader();
        if (!reader) throw new Error("No response body");

        const decoder = new TextDecoder();
        let buffer = "";

        // Parse SSE events
        const processLine = (line: string) => {
          if (!line.startsWith("data: ")) return;
          try {
            const data = JSON.parse(line.slice(6));
            switch (data.type) {
              case "text":
                dispatch({ type: "APPEND_TO_MESSAGE", id: assistantId, text: data.content });
                break;
              case "sources":
                dispatch({ type: "SET_SOURCES", id: assistantId, sources: data.sources || [] });
                break;
              case "title":
                if (data.title && data.conversation_id) {
                  dispatch({ type: "UPDATE_SESSION_TITLE", id: data.conversation_id, title: data.title });
                }
                break;
              case "done":
                // Update session title if provided
                if (data.title && data.conversation_id) {
                  dispatch({ type: "UPDATE_SESSION_TITLE", id: data.conversation_id, title: data.title });
                }
                dispatch({ type: "SET_STREAMING", isStreaming: false });
                break;
              case "error":
                dispatch({
                  type: "APPEND_TO_MESSAGE",
                  id: assistantId,
                  text: `\n\n> 错误: ${data.content || "未知错误"}`,
                });
                dispatch({ type: "SET_STREAMING", isStreaming: false });
                break;
            }
          } catch {
            // skip parse errors
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            processLine(line);
          }
        }
        // Process remaining buffer
        if (buffer.trim()) {
          processLine(buffer);
        }
      } catch (err: any) {
        if (err.name === "AbortError") return;
        dispatch({
          type: "APPEND_TO_MESSAGE",
          id: assistantId,
          text: `\n\n> 请求失败: ${err.message}`,
        });
      } finally {
        dispatch({ type: "SET_STREAMING", isStreaming: false });
      }
    },
    [state.currentSessionId, state.selectedKb]
  );

  const selectKb = useCallback((kbName: string | null) => {
    dispatch({ type: "SELECT_KB", kbName });
  }, []);

  return (
    <ChatContext.Provider
      value={{
        state,
        dispatch,
        createSession,
        selectSession,
        deleteSession,
        renameSession,
        sendMessage,
        cancelStream,
        selectKb,
      }}
    >
      {children}
    </ChatContext.Provider>
  );
}

export function useChat() {
  const ctx = useContext(ChatContext);
  if (!ctx) throw new Error("useChat must be used within ChatProvider");
  return {
    ...ctx.state,
    createSession: ctx.createSession,
    selectSession: ctx.selectSession,
    deleteSession: ctx.deleteSession,
    renameSession: ctx.renameSession,
    sendMessage: ctx.sendMessage,
    cancelStream: ctx.cancelStream,
    selectKb: ctx.selectKb,
  };
}

export function getChatState() {
  const ctx = useContext(ChatContext);
  return ctx?.state || null;
}
